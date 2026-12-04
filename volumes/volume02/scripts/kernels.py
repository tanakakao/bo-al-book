"""Kernel definitions for the second part of the book."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import expit

from gp_basics import rbf


def _distance(x, z, lengthscale):
    delta = (x[:, None, :] - z[None, :, :]) / np.asarray(lengthscale)
    return np.sqrt(np.sum(delta**2, axis=-1))


def matern(x, z, lengthscale=1., signal_sd=1., nu=1.5):
    radius = _distance(x, z, lengthscale)
    if nu == .5:
        corr = np.exp(-radius)
    elif nu == 1.5:
        scaled = np.sqrt(3) * radius
        corr = (1 + scaled) * np.exp(-scaled)
    elif nu == 2.5:
        scaled = np.sqrt(5) * radius
        corr = (1 + scaled + scaled**2 / 3) * np.exp(-scaled)
    else:
        raise ValueError("nu must be 0.5, 1.5 or 2.5")
    return signal_sd**2 * corr


def rational_quadratic(x, z, lengthscale=1., signal_sd=1., alpha=1.):
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    radius_squared = _distance(x, z, lengthscale)**2
    return signal_sd**2 * np.exp(-alpha * np.log1p(radius_squared / (2 * alpha)))


def linear(x, z, signal_sd=1., center=0.):
    return signal_sd**2 * ((x - center) @ (z - center).T)


def polynomial(x, z, degree=2, offset=1.):
    if not isinstance(degree, (int, np.integer)) or degree < 1 or offset < 0:
        raise ValueError("require an integer degree >= 1 and offset >= 0")
    return (offset + x @ z.T)**degree


def brownian(x, z, diffusion=1.):
    if x.shape[1] != 1 or z.shape[1] != 1 or min(x.min(), z.min()) < 0 or diffusion < 0:
        raise ValueError("Brownian input is scalar non-negative time and diffusion is non-negative")
    return diffusion * np.minimum(x[:, 0, None], z[None, :, 0])


def periodic(x, z, period=1., lengthscale=1., signal_sd=1.):
    if np.any(np.asarray(period) <= 0) or np.any(np.asarray(lengthscale) <= 0):
        raise ValueError("periods and lengthscales must be positive")
    phase = np.pi * (x[:, None, :] - z[None, :, :]) / period
    return signal_sd**2 * np.exp(-2 * np.sum((np.sin(phase) / lengthscale)**2, axis=-1))


def spectral_mixture(x, z, weights, frequencies, frequency_sds):
    """One-dimensional two-sided Gaussian-mixture spectrum in cycles per input unit."""
    if x.shape[1] != 1 or z.shape[1] != 1:
        raise ValueError("this example is univariate")
    weights, frequencies, frequency_sds = map(np.asarray, (weights, frequencies, frequency_sds))
    if weights.ndim != 1 or weights.shape != frequencies.shape or weights.shape != frequency_sds.shape:
        raise ValueError("spectral components must be vectors of equal length")
    if np.any(weights < 0) or np.any(frequency_sds <= 0):
        raise ValueError("weights must be non-negative and frequency SDs positive")
    lag = x[:, None, 0] - z[None, :, 0]
    gaussian = np.exp(-2 * np.pi**2 * (lag[..., None] * frequency_sds)**2)
    oscillation = np.cos(2 * np.pi * lag[..., None] * frequencies)
    return (gaussian * oscillation) @ weights


def rff_features(x, frequencies, signal_sd=1.):
    """Paired cosine and sine features from a matrix of sampled frequencies."""
    phase = 2 * np.pi * (x @ frequencies.T)
    return (signal_sd / np.sqrt(len(frequencies))) * np.column_stack((np.cos(phase), np.sin(phase)))


def soft_partition(x, z, first, second, gate, normalize=False):
    """Independent latent components multiplied by deterministic gates."""
    gx, gz = np.asarray(gate(x)), np.asarray(gate(z))
    ax = np.column_stack((1 - gx, gx))
    az = np.column_stack((1 - gz, gz))
    if normalize:
        ax /= np.linalg.norm(ax, axis=1, keepdims=True)
        az /= np.linalg.norm(az, axis=1, keepdims=True)
    return np.outer(ax[:, 0], az[:, 0]) * first(x, z) + np.outer(ax[:, 1], az[:, 1]) * second(x, z)


def change_gate(x, center, width):
    if width <= 0:
        raise ValueError("width must be positive")
    return expit((x[:, 0] - center) / width)


def window_gate(x, left, right, width):
    if width <= 0 or left >= right:
        raise ValueError("require left < right and positive width")
    return change_gate(x, left, width) * (1 - change_gate(x, right, width))


def warp_coordinate(x, center, width, amplitude):
    if width <= 0 or amplitude < 0:
        raise ValueError("require positive width and non-negative amplitude")
    return x + amplitude * (1 + np.tanh((x - center) / width)) / 2


def gibbs(x, z, local_lengthscale, signal_sd=1.):
    """One-dimensional Gibbs covariance with a positive local lengthscale."""
    if x.shape[1] != 1 or z.shape[1] != 1:
        raise ValueError("this example is univariate")
    ell_x, ell_z = np.asarray(local_lengthscale(x)), np.asarray(local_lengthscale(z))
    if np.any(ell_x <= 0) or np.any(ell_z <= 0):
        raise ValueError("local lengthscales must be positive")
    denominator = ell_x[:, None]**2 + ell_z[None, :]**2
    lag = x[:, None, 0] - z[None, :, 0]
    prefactor = np.sqrt(2 * ell_x[:, None] * ell_z[None, :] / denominator)
    return signal_sd**2 * prefactor * np.exp(-lag**2 / denominator)


def additive_posterior(x, y, query, kernels, noise_var):
    """Posterior of zero-mean independent prior components given their noisy sum."""
    total = sum(kernel(x, x) for kernel in kernels) + noise_var * np.eye(len(x))
    lower = cholesky(total, lower=True)
    residual = solve_triangular(lower, y, lower=True)
    cross = [solve_triangular(lower, kernel(x, query), lower=True) for kernel in kernels]
    means = np.array([block.T @ residual for block in cross])
    blocks = np.empty((len(kernels), len(kernels), len(query), len(query)))
    for i, first in enumerate(cross):
        for j, second in enumerate(cross):
            prior = kernels[i](query, query) if i == j else 0.
            blocks[i, j] = prior - first.T @ second
    return means, blocks
