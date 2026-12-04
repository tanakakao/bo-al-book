"""Dense, single-output Gaussian process calculations for chapters 1–6."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass
class Prediction:
    mean: np.ndarray
    latent_cov: np.ndarray
    observation_cov: np.ndarray


def squared_distance(x, z):
    """Inputs are matrices of shape (n, d) and (r, d)."""
    difference = x[:, None, :] - z[None, :, :]
    return np.sum(difference**2, axis=-1)


def rbf(x, z, lengthscale, signal_sd):
    """RBF covariance, using a signal standard deviation in output units."""
    return signal_sd**2 * np.exp(-0.5 * squared_distance(x / lengthscale, z / lengthscale))


def condition_normal(mean_a, mean_b, cov_aa, cov_ab, cov_bb, observed_a):
    """Condition b on a for a symmetric PSD joint covariance with SPD cov_aa."""
    lower = cholesky(cov_aa, lower=True)
    whitened_values = solve_triangular(lower, observed_a - mean_a, lower=True)
    whitened_cross = solve_triangular(lower, cov_ab, lower=True)
    mean = mean_b + whitened_cross.T @ whitened_values
    cov = cov_bb - whitened_cross.T @ whitened_cross
    return mean, (cov + cov.T) / 2


def predict_gp(
    x, y, query, kernel, mean_fn, train_noise_var, query_noise_var=0.0, jitter=0.0
):
    """Posterior for fixed hyperparameters, with independent Gaussian noise."""
    x, y, query = np.asarray(x), np.asarray(y), np.asarray(query)
    if x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1]:
        raise ValueError("x and query must have shapes (n, d) and (r, d)")
    if y.shape != (len(x),):
        raise ValueError("y must have shape (n,)")
    train_var = np.broadcast_to(train_noise_var, (len(x),))
    query_var = np.broadcast_to(query_noise_var, (len(query),))
    if np.any(train_var < 0) or np.any(query_var < 0) or jitter < 0:
        raise ValueError("variances and jitter must be non-negative")
    cov_train = kernel(x, x) + np.diag(train_var + jitter)
    mean, latent_cov = condition_normal(
        mean_fn(x), mean_fn(query), cov_train, kernel(x, query), kernel(query, query), y
    )
    return Prediction(mean, latent_cov, latent_cov + np.diag(query_var))


def normal_mean_update(prior_mean, prior_var, observations, noise_var):
    """Conjugate model with independent measurements of a common mean."""
    precision = 1 / prior_var + len(observations) / noise_var
    mean = (prior_mean / prior_var + np.sum(observations) / noise_var) / precision
    return float(mean), float(1 / precision)


def threshold_action(mean, sd, threshold, false_accept_cost, false_reject_cost):
    """Returns pass probability, risk of each action, and the Bayes action."""
    if sd <= 0:
        raise ValueError("the normal model requires a positive standard deviation")
    probability = float(norm.sf(threshold, loc=mean, scale=sd))
    accept_risk = false_accept_cost * (1 - probability)
    reject_risk = false_reject_cost * probability
    return probability, accept_risk, reject_risk, "accept" if accept_risk <= reject_risk else "reject"


def log_marginal_and_grad(parameters, x, y):
    """Log marginal likelihood and gradient in (log ell, log sf, log tau, mean)."""
    lengthscale, signal_sd, noise_sd = np.exp(parameters[:3])
    mean = parameters[3]
    scaled_distance = squared_distance(x, x) / lengthscale**2
    signal = signal_sd**2 * np.exp(-0.5 * scaled_distance)
    noise = noise_sd**2 * np.eye(len(x))
    lower = cholesky(signal + noise, lower=True)
    residual = y - mean
    whitened = solve_triangular(lower, residual, lower=True)
    alpha = solve_triangular(lower.T, whitened, lower=False)
    log_density = -0.5 * whitened @ whitened - np.log(np.diag(lower)).sum()
    log_density -= 0.5 * len(x) * np.log(2 * np.pi)

    # Solve against the identity only for this small dense gradient example.
    inverse_action = cho_solve((lower, True), np.eye(len(x)))
    score = np.outer(alpha, alpha) - inverse_action
    gradient = np.array([
        0.5 * np.sum(score * signal * scaled_distance),
        np.sum(score * signal),
        np.sum(score * noise),
        alpha.sum(),
    ])
    return float(log_density), gradient


def fit_multistart(x, y, starts, bounds, prior=None):
    """Maximize MLL or log posterior with an optional normal prior on coordinates."""
    def objective(parameters):
        value, gradient = log_marginal_and_grad(parameters, x, y)
        if prior is not None:
            location, scale = prior
            standardized = (parameters - location) / scale
            value -= 0.5 * standardized @ standardized
            gradient -= standardized / scale
        return -value, -gradient

    return [
        minimize(
            objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 350},
        )
        for start in starts
    ]
