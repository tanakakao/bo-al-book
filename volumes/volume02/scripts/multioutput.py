"""Small exact GP models on (input, output) and irregular output grids."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.sparse.linalg import LinearOperator, cg

from gp_basics import condition_normal, rbf


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    latent_cov: np.ndarray
    observation_cov: np.ndarray


def lmc_covariance(x, tasks, z, targets, components):
    """Rows describe observed pairs. Each term is (PSD task matrix, RBF length)."""
    result = np.zeros((len(x), len(z)))
    for matrix, length in components:
        result += matrix[tasks[:, None], targets[None, :]] * rbf(x, z, length, 1.0)
    return result


def lmc_posterior(x, tasks, y, z, targets, components, train_noise, test_noise=0.):
    train_noise = np.broadcast_to(train_noise, (len(x),))
    test_noise = np.broadcast_to(test_noise, (len(z),))
    aa = lmc_covariance(x, tasks, x, tasks, components) + np.diag(train_noise)
    ab = lmc_covariance(x, tasks, z, targets, components)
    bb = lmc_covariance(z, targets, z, targets, components)
    mean, covariance = condition_normal(np.zeros(len(x)), np.zeros(len(z)), aa, ab, bb, y)
    return Posterior(mean, covariance, covariance + np.diag(test_noise))


def ar_components(rho, low_length, discrepancy_length, discrepancy_sd, high_scale=None):
    """Co-kriging plus optional independent long-scale high component.

    If high_scale is fixed, rho varies the cross-covariance while the
    high-fidelity marginal stays fixed on |rho| <= high_scale.
    """
    long_variance = rho**2 if high_scale is None else high_scale**2
    if rho**2 > long_variance or discrepancy_sd < 0:
        raise ValueError("invalid high marginal variance or discrepancy")
    return (
        (np.array([[1., rho], [rho, long_variance]]), low_length),
        (np.diag([0., discrepancy_sd**2]), discrepancy_length),
    )


def independent(components):
    return tuple((np.diag(matrix.diagonal()), length) for matrix, length in components)


def kron_full_solve(k_x, k_s, noise, y):
    """Known diagonal output noise D, replicated for every input. C-order."""
    noise = np.broadcast_to(noise, len(k_s))
    if np.any(noise <= 0) or y.shape != (len(k_x), len(k_s)):
        raise ValueError("positive output variances and a rectangular response required")
    inverse_root = 1 / np.sqrt(noise)
    scaled = inverse_root[:, None] * k_s * inverse_root[None, :]
    lam, u = np.linalg.eigh(k_x)
    gamma, v = np.linalg.eigh(scaled)
    denominator = 1. + lam[:, None] * gamma[None, :]
    if np.any(denominator <= 0):
        raise ValueError("non-positive whitened spectrum")
    coeff = u.T @ (y * inverse_root) @ v
    solution = ((u @ (coeff / denominator)) @ v.T) * inverse_root
    logdet = np.log(denominator).sum() + len(k_x)*np.log(noise).sum()
    return solution, float(logdet)


def masked_kron_operator(k_x, k_s, mask, noise):
    """S(Kx ⊗ Ks)S.T plus the diagonal noise of observed cells."""
    if mask.ndim != 2 or mask.shape != (len(k_x), len(k_s)) or mask.dtype.kind != "b" or not mask.any():
        raise ValueError("mask must be a nonempty Boolean matrix on the product grid")
    noise = np.broadcast_to(noise, mask.shape)[mask]
    if np.any(noise <= 0):
        raise ValueError("positive observation variances required")

    def matvec(observed):
        full = np.zeros(mask.shape)
        full[mask] = observed
        return (k_x @ full @ k_s.T)[mask] + noise * observed

    return LinearOperator((len(noise), len(noise)), matvec=matvec, dtype=np.float64)


def mask_solve(operator, rhs, tolerance=1e-10):
    iterations = 0

    def callback(_):
        nonlocal iterations
        iterations += 1

    coef, info = cg(operator, rhs, rtol=tolerance, atol=0., maxiter=12*len(rhs), callback=callback)
    norm = np.linalg.norm(rhs)
    relative = np.linalg.norm(operator @ coef - rhs)/norm if norm else 0.
    return coef, {"iterations": iterations, "info": int(info), "relative_residual": float(relative)}


def spectral_posterior(k_x, k_s, mask, noise, y, test_cross, test_var, test_noise=0.):
    """Dense reference for selected observations and one test spectrum.

    test_cross is k(X*, X) as a vector. test_var is k(X*, X*).
    """
    m = mask.shape[1]
    select = np.flatnonzero(mask.ravel())
    covariance = np.kron(k_x, k_s)[np.ix_(select, select)]
    obs_var = np.broadcast_to(noise, mask.shape)[mask]
    covariance += np.diag(obs_var)
    cross = np.kron(test_cross[None, :], k_s)[:, select]
    mean, cov = condition_normal(np.zeros(len(select)), np.zeros(m), covariance, cross.T, test_var*k_s, y[mask])
    return Posterior(mean, cov, cov + np.diag(np.broadcast_to(test_noise, m)))


def pathwise_spectra(k_x, k_s, mask, noise, y, test_cross, var_at_test, draws, seed):
    """Matheron posterior draws using a product prior and independent noise."""
    stacked = np.block([[k_x, test_cross[:, None]], [test_cross[None, :], np.array([[var_at_test]])]])
    left, right = cholesky(stacked, lower=True), cholesky(k_s, lower=True)
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((draws, len(stacked), len(k_s)))
    prior = left @ raw @ right.T
    idx = np.flatnonzero(mask.ravel())
    noise_obs = np.broadcast_to(noise, mask.shape)[mask]
    observed_prior = prior[:, :-1, :][:, mask] + rng.normal(size=(draws,len(idx)))*np.sqrt(noise_obs)
    covariance = np.kron(k_x,k_s)[np.ix_(idx,idx)] + np.diag(noise_obs)
    cross = np.kron(test_cross[None, :], k_s)[:, idx]
    gain = cho_solve((cholesky(covariance, lower=True), True), cross.T).T
    return prior[:, -1, :] + (y[mask] - observed_prior) @ gain.T
