"""Inducing-point GP regression through small dense systems."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular


@dataclass
class SparseGP:
    inducing: np.ndarray
    inducing_factor: np.ndarray
    precision_factor: np.ndarray
    white_mean: np.ndarray
    noise_var: float
    kernel: Callable[[np.ndarray, np.ndarray], np.ndarray]
    log_objective: float
    residual_trace: float

    def predict(self, query):
        features = solve_triangular(self.inducing_factor, self.kernel(self.inducing, query),
                                    lower=True)
        whitened = solve_triangular(self.precision_factor, features, lower=True)
        variance = kernel_diagonal(self.kernel, query) - np.sum(features**2, axis=0)
        variance += np.sum(whitened**2, axis=0)
        return features.T @ self.white_mean, variance, variance + self.noise_var


def kernel_diagonal(kernel, x):
    if hasattr(kernel, "diagonal"):
        return np.asarray(kernel.diagonal(x))
    return np.diag(kernel(x, x))


def fit_sparse(x, y, inducing, kernel, noise_var, method="vfe", jitter=1e-9):
    """Learn q(u) at fixed kernel, independent Gaussian noise, and inducing points."""
    if method not in {"dtc", "fitc", "vfe"} or noise_var <= 0 or jitter < 0:
        raise ValueError("require dtc, fitc or vfe and positive observation noise")
    prior_uu = kernel(inducing, inducing) + jitter * np.eye(len(inducing))
    lower = cholesky(prior_uu, lower=True)
    features = solve_triangular(lower, kernel(inducing, x), lower=True)
    # Stationary examples can supply their constant diagonal without a dense Gram matrix.
    diagonal = kernel_diagonal(kernel, x)
    residual = diagonal - np.sum(features**2, axis=0)
    tolerance = 1e-9 * max(1.0, np.max(np.abs(diagonal)))
    if residual.min() < -tolerance:
        raise ValueError("K - Q has a negative diagonal outside numerical tolerance")
    residual = np.maximum(residual, 0.)
    observation = noise_var + residual if method == "fitc" else np.full(len(x), noise_var)
    scaled_features = features / np.sqrt(observation)
    scaled_y = y / np.sqrt(observation)
    cap = np.eye(len(inducing)) + scaled_features @ scaled_features.T
    cap_factor = cholesky(cap, lower=True)
    right = scaled_features @ scaled_y
    mean = cho_solve((cap_factor, True), right)
    log_density = -.5 * (
        len(x) * np.log(2 * np.pi) + np.log(observation).sum()
        + 2. * np.log(cap_factor.diagonal()).sum() + scaled_y @ scaled_y - right @ mean
    )
    if method == "vfe":
        log_density -= .5 * residual.sum() / noise_var
    return SparseGP(inducing, lower, cap_factor, mean, noise_var, kernel,
                    float(log_density), float(residual.sum()))
