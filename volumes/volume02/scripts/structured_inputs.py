"""Part V kernel, compositional coordinates, projections, and GP inference."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve, helmert, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

from gp_basics import predict_gp, rbf


def categorical_covariance(x, z, penalty=1.):
    x, z = np.asarray(x), np.asarray(z)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or penalty < 0:
        raise ValueError("use compatible code matrices and a nonnegative penalty")
    return np.exp(-penalty * (x[:, None, :] != z[None, :, :]).sum(axis=-1))


def mixed_covariance(x, z):
    numeric = rbf(x[:, :2], z[:, :2], .30, 1.)
    categorical = categorical_covariance(x[:, 2:], z[:, 2:], 1.7)
    return .60 * numeric + .25 * categorical + .65 * numeric * categorical


def ilr(fractions):
    fractions = np.asarray(fractions, dtype=float)
    if fractions.ndim != 2 or fractions.shape[1] < 2:
        raise ValueError("fractions must have shape (samples, parts >= 2)")
    if np.any(fractions <= 0) or not np.isfinite(fractions).all():
        raise ValueError("ILR requires finite strictly positive components")
    return np.log(fractions) @ helmert(fractions.shape[1], full=False).T


def inverse_ilr(coordinates):
    coordinates = np.asarray(coordinates, dtype=float)
    logs = coordinates @ helmert(coordinates.shape[1] + 1, full=False)
    return np.exp(logs - logsumexp(logs, axis=1, keepdims=True))


def active_directions(gradients, rank):
    _, vectors = np.linalg.eigh(gradients.T @ gradients / len(gradients))
    return vectors[:, ::-1][:, :rank]


@dataclass
class Projection:
    center: np.ndarray
    axes: np.ndarray

    def transform(self, x):
        return (x - self.center) @ self.axes


def reduction(name, x, y, rank, seed=0, gradients=None):
    center = x.mean(axis=0)
    if name == "pca":
        _, _, right = np.linalg.svd(x - center, full_matrices=False)
        return Projection(center, right[:rank].T)
    if name == "pls":
        from sklearn.cross_decomposition import PLSRegression

        return PLSRegression(n_components=rank, scale=False).fit(x, y)
    if name == "random":
        rng = np.random.default_rng(seed)
        return Projection(center, rng.normal(0., 1 / np.sqrt(rank), (x.shape[1], rank)))
    if name == "active":
        if gradients is None or gradients.shape != x.shape:
            raise ValueError("supply gradients of the training points")
        return Projection(center, active_directions(gradients, rank))
    if name == "full":
        return Projection(center, np.eye(x.shape[1]))
    raise ValueError(f"unknown reduction {name!r}")


def distance_components(x, z):
    return (x[:, None, :] - z[None, :, :])**2


def axis_kernel(rho, additive=False):
    def kernel(x, z):
        weighted = distance_components(x, z) * rho
        if additive:
            return np.exp(-.5 * weighted).mean(axis=2)
        return np.exp(-.5 * weighted.sum(axis=2))

    return kernel


def log_evidence(log_rho, distance, y, noise_var, mode="ard"):
    weighted = distance * np.exp(log_rho)
    if mode == "additive":
        separated = np.exp(-.5 * weighted)
        covariance = separated.mean(axis=2)
        derivative = -.5 * separated * weighted / distance.shape[2]
    else:
        covariance = np.exp(-.5 * weighted.sum(axis=2))
        derivative = -.5 * covariance[:, :, None] * weighted
    factor = cholesky(covariance + noise_var * np.eye(len(y)), lower=True)
    white = solve_triangular(factor, y, lower=True)
    alpha = solve_triangular(factor.T, white, lower=False)
    value = -.5 * (white @ white + len(y) * np.log(2 * np.pi)) - np.log(factor.diagonal()).sum()
    score = .5 * (np.outer(alpha, alpha) - cho_solve((factor, True), np.eye(len(y))))
    per_axis = np.einsum("ij,ijd->d", score, derivative)
    return float(value), np.array([per_axis.sum()]) if len(log_rho) == 1 else per_axis


def fit_inverse_scales(x, y, noise_var, mode="ard", tau=.2):
    """Point estimate in rho, searched in log-rho coordinates."""
    if mode not in {"isotropic", "ard", "additive", "saas-map"} or tau <= 0:
        raise ValueError("unknown mode or nonpositive global scale")
    count = 1 if mode in {"isotropic", "additive"} else x.shape[1]
    distance = distance_components(x, x)

    def loss(log_rho):
        value, gradient = log_evidence(log_rho, distance, y, noise_var, mode)
        if mode == "saas-map":
            ratio2 = np.exp(2 * (log_rho - np.log(tau)))
            value -= np.log1p(ratio2).sum()
            gradient -= 2 * ratio2 / (1 + ratio2)
        return -value, -gradient

    fits = [minimize(loss, np.full(count, start), jac=True, method="L-BFGS-B",
                     bounds=[(-11.5, 6.)] * count,
                     options={"maxiter": 130, "ftol": 1e-10, "gtol": 1e-6})
            for start in (-1.5, .35)]
    best = min((fit for fit in fits if np.isfinite(fit.fun)), key=lambda fit: fit.fun)
    rho = np.broadcast_to(np.exp(best.x), (x.shape[1],)).copy()
    return rho, {"success": bool(best.success), "message": str(best.message),
                 "evaluations": int(sum(fit.nfev for fit in fits)), "objective": float(best.fun)}


def standardized_gp(x, y, query, noise_sd, mode):
    shift, scale = y.mean(), y.std()
    if scale <= 0:
        raise ValueError("positive training response scale required")
    centered, noise = (y - shift) / scale, (noise_sd / scale)**2
    rho, details = fit_inverse_scales(x, centered, noise, mode=mode)
    prediction = predict_gp(x, centered, query, axis_kernel(rho, additive=mode == "additive"),
                            lambda v: np.zeros(len(v)), noise, noise)
    return shift + scale * prediction.mean, scale**2 * prediction.observation_cov.diagonal(), rho, details


def gaussian_scores(mean, variance, latent, observed):
    sd = np.sqrt(variance)
    z = (observed - mean) / sd
    return {"rmse": float(np.sqrt(np.mean((mean - latent)**2))),
            "nlpd": float(-np.mean(norm.logpdf(observed, mean, sd))),
            "crps": float(np.mean(sd * (z * (2*norm.cdf(z)-1) + 2*norm.pdf(z) - 1/np.sqrt(np.pi)))),
            "coverage": float(np.mean(abs(z) <= norm.ppf(.975))),
            "width": float(np.mean(2 * norm.ppf(.975) * sd))}


def saas_grid(x, y, query, noise_var, axis_count=29):
    """Finite quadrature in two log-rhos and log-tau, including Jacobians."""
    if x.shape[1] != 2:
        raise ValueError("use two axes")
    log_rho = np.linspace(-12., 5., axis_count)
    log_tau = np.linspace(-9., 4., 2 * axis_count - 1)
    log_w_rho = log_rho.copy()
    log_w_tau = log_tau - np.log1p((np.exp(log_tau) / .1)**2) - np.log(.1)
    log_w_rho[[0, -1]] += np.log(.5)
    log_w_tau[[0, -1]] += np.log(.5)
    rho = np.exp(log_rho)
    half_cauchy = -log_tau[None, :] - np.log1p((rho[:, None] / np.exp(log_tau)[None, :])**2)
    integrated_prior = logsumexp(half_cauchy[:, None, :] + half_cauchy[None, :, :] + log_w_tau, axis=2)
    distance = distance_components(x, x)
    evidence = np.empty((axis_count, axis_count))
    means = np.empty((*evidence.shape, len(query)))
    variances = np.empty_like(means)
    for i, j in np.ndindex(evidence.shape):
        current = rho[[i, j]]
        evidence[i, j] = log_evidence(np.log(current), distance, y, noise_var)[0]
        model = predict_gp(x, y, query, axis_kernel(current), lambda v: np.zeros(len(v)), noise_var, noise_var)
        means[i, j], variances[i, j] = model.mean, model.observation_cov.diagonal()
    weights = integrated_prior + evidence + log_w_rho[:, None] + log_w_rho[None, :]
    weights = np.exp(weights - logsumexp(weights))
    mean = np.einsum("ij,ijk->k", weights, means)
    return {"rho": rho, "weights": weights, "mean": mean,
            "within": np.einsum("ij,ijk->k", weights, variances),
            "between": np.einsum("ij,ijk->k", weights, (means - mean)**2)}
