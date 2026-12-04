"""CPU reference calculations for observations and uncertainty (E04)."""
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, roots_hermitenorm
from scipy.stats import norm, t

from evaluation_scores import regression_summary
from gp_basics import predict_gp, rbf

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "experiments/e04-settings.json").read_text(encoding="utf-8"))
KERNEL = partial(rbf, lengthscale=SETTINGS["lengthscale"], signal_sd=SETTINGS["signal_sd"])


def target(x):
    return np.sin(2 * np.pi * x) + .28 * np.cos(4 * np.pi * x)


def noise_sd(x):
    return .06 + .42 * x**2


def zero(x):
    return np.zeros(len(x))


def gp(x, y, query, train_var, future_var=0.):
    x, query = (np.asarray(a).reshape(-1, 1) for a in (x, query))
    return predict_gp(x, y, query, KERNEL, zero, train_var, future_var)


def shrunk_variances(values, prior_weight=4.):
    repeats = values.shape[1]
    local = values.var(axis=1, ddof=1)
    pooled = local.mean()
    return pooled, pooled + (repeats - 1) / (repeats - 1 + prior_weight) * (local - pooled)


def heteroscedastic(seed, repeats):
    x = np.linspace(.025, .975, 18)
    rng = np.random.default_rng(seed)
    values = target(x)[:, None] + noise_sd(x)[:, None] * rng.normal(size=(len(x), repeats))
    query = np.linspace(0., 1., SETTINGS["test_n"])
    observed = target(query) + noise_sd(query) * rng.normal(size=len(query))
    pooled, shrunk = shrunk_variances(values)
    variants = {
        "pooled": (pooled / repeats, pooled),
        "replicate-shrink": (shrunk / repeats, np.interp(query, x, shrunk)),
        "known-variance": (noise_sd(x)**2 / repeats, noise_sd(query)**2),
    }
    predictions = {name: gp(x, values.mean(axis=1), query, train_var, future_var)
                   for name, (train_var, future_var) in variants.items()}
    return x, values, query, observed, predictions


@dataclass
class StudentFit:
    mode: np.ndarray
    covariance: np.ndarray
    updates: int
    stationarity: float
    objective: np.ndarray


def student_laplace(gram, observed, scale, df):
    """EM ascent to a local mode, followed by a Laplace approximation there."""
    factor = cho_factor(gram, lower=True)
    latent = np.zeros_like(observed)
    objective = []
    for step in range(1, 301):
        precision = (df + 1) / (df * scale**2 + (observed - latent)**2)
        latent = gram @ cho_solve(cho_factor(gram + np.diag(1 / precision)), observed)
        prior_grad = cho_solve(factor, latent)
        residual = observed - latent
        objective.append(float(t.logpdf(residual, df, scale=scale).sum() - .5 * latent @ prior_grad))
        gradient = (df + 1) * residual / (df * scale**2 + residual**2) - prior_grad
        stationarity = float(np.linalg.norm(gradient, ord=np.inf))
        if stationarity < 2e-6:
            break
    else:
        raise RuntimeError("Student-t mode search did not converge")
    curvature = (df + 1) * (df * scale**2 - residual**2) / (df * scale**2 + residual**2)**2
    identity = np.eye(len(observed))
    hessian = cho_solve(factor, identity) + np.diag(curvature)
    covariance = cho_solve(cho_factor(hessian, lower=True), identity)
    return StudentFit(latent, covariance, step, stationarity, np.asarray(objective))


def robust(seed, rate):
    rng = np.random.default_rng(seed)
    x = np.linspace(.015, .985, 24)
    query = np.linspace(0., 1., SETTINGS["test_n"])
    df, scale = SETTINGS["student_df"], SETTINGS["student_scale"]
    dirty = rng.random(len(x)) < rate
    observed = target(x) + scale * rng.normal(size=len(x)) + dirty * rng.normal(0, 1.8, len(x))
    gram = KERNEL(x[:, None], x[:, None]) + 1e-8 * np.eye(len(x))
    cross = KERNEL(x[:, None], query[:, None])
    fit = student_laplace(gram, observed, scale, df)
    assert (np.diff(fit.objective) >= -1e-8).all()
    projection = cho_solve(cho_factor(gram), cross)
    mean = projection.T @ fit.mode
    variance = (SETTINGS["signal_sd"]**2 - np.sum(cross * projection, axis=0)
                + np.sum(projection * (fit.covariance @ projection), axis=0))
    assert (variance > 0.).all()
    normal = gp(x, observed, query, scale**2, scale**2)
    clean = target(query) + scale * rng.normal(size=len(query))
    nodes, weights = roots_hermitenorm(24)
    latent = mean[:, None] + np.sqrt(variance)[:, None] * nodes
    density = logsumexp(t.logpdf(clean[:, None] - latent, df, scale=scale)
                        + np.log(weights / np.sqrt(2 * np.pi)), axis=1)
    normal_logpdf = norm.logpdf(clean, normal.mean, np.sqrt(normal.observation_cov.diagonal()))
    return x, observed, dirty, query, normal, mean, variance, fit, [
        ("Gaussian", normal.mean, -normal_logpdf.mean()),
        ("Student-t", mean, -density.mean()),
    ]


def expected_rbf(mu, centers, cov, length, signal_sd):
    """Analytic E[k(X,z)] for Gaussian X and diagonal RBF lengthscales."""
    length = np.broadcast_to(length, mu.shape)
    factor = cho_factor(np.diag(length**2) + cov, lower=True)
    log_ratio = np.log(length).sum() - np.log(factor[0].diagonal()).sum()
    offset = centers - mu
    scaled = cho_solve(factor, offset.T).T
    return signal_sd**2 * np.exp(log_ratio - .5 * np.sum(offset * scaled, axis=1))


def total_variance(means, variances, axis=0):
    return means.mean(axis=axis), variances.mean(axis=axis) + means.var(axis=axis)


def input_cases(seed, correlation):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, 5)
    anchors = np.column_stack((np.tile(x, len(x)), np.repeat(x, len(x))))
    difference = np.array([1., -1.])
    sd, scale = .28, SETTINGS["signal_sd"]
    length = np.array([.53, .48])
    cov = sd**2 * np.array([[1., correlation], [correlation, 1.]])
    mu = np.array([.45, .42])
    samples = rng.multivariate_normal(mu, cov, size=SETTINGS["input_mc"])
    kernel = partial(rbf, lengthscale=length, signal_sd=scale)
    x1, x2 = anchors.T
    observed = np.sin(x1) * np.cos(x2) + .7 * np.sin(3 * x2) + .075 * rng.normal(size=len(anchors))
    factor = cho_factor(kernel(anchors, anchors) + .075**2 * np.eye(len(anchors)))
    alpha = cho_solve(factor, observed)
    cross = kernel(anchors, samples)
    means = cross.T @ alpha
    variances = scale**2 - np.sum(cross * cho_solve(factor, cross), axis=0)
    point = predict_gp(anchors, observed, mu[None, :], kernel, zero, .075**2)
    _, integrated = total_variance(means, variances)
    return dict(
        linear_exact_var=difference @ cov @ difference, linear_mc_var=(samples @ difference).var(),
        plugin_mean=point.mean[0], plugin_latent_var=point.latent_cov[0, 0],
        exact_marginal_mean=expected_rbf(mu, anchors, cov, length, scale) @ alpha,
        mc_marginal_mean=means.mean(), conditional_latent_var=variances.mean(), input_var=means.var(),
        latent_var=integrated, observation_var=integrated + .075**2,
        mc_mean_se=means.std(ddof=1) / np.sqrt(len(means)),
    )


def conformal_radius(residual, level=.90):
    """Corrected order statistic for exchangeable split residual scores."""
    score = np.asarray(residual, dtype=float)
    if score.ndim != 1 or not len(score) or np.any(score < 0) or np.any(~np.isfinite(score)):
        raise ValueError("nonempty finite nonnegative scores are required")
    if not 0. < level < 1.:
        raise ValueError("level must be in (0, 1)")
    rank = int(np.ceil((len(score) + 1) * level))
    return float(np.partition(score, rank - 1)[rank - 1]) if rank <= len(score) else np.inf


def calibration(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0., .82, 26)
    y = target(x) + noise_sd(x) * rng.normal(size=len(x))
    n_cal, n_test = SETTINGS["calibration_n"], SETTINGS["test_n"]
    cal = rng.uniform(0., .82, n_cal)
    iid = rng.uniform(0., .82, n_test)
    shifted = rng.uniform(1.12, 1.52, n_test)
    query = np.r_[cal, iid, shifted]
    obs = target(query) + noise_sd(query) * rng.normal(size=len(query))
    prediction = gp(x, y, query, .12**2, .12**2)
    sd = np.sqrt(prediction.observation_cov.diagonal())
    err = abs(obs - prediction.mean)
    level = SETTINGS["coverage_level"]
    absolute = conformal_radius(err[:n_cal], level)
    normalized = conformal_radius((err / sd)[:n_cal], level)
    rows = []
    for name, sl in (("same-domain", slice(n_cal, n_cal + n_test)),
                     ("shifted", slice(n_cal + n_test, None))):
        for method, radius in (("Gaussian", norm.ppf((1+level)/2) * sd),
                               ("split-absolute", np.full_like(sd, absolute)),
                               ("split-scaled", normalized * sd)):
            rows.append(dict(domain=name, method=method, coverage=np.mean(err[sl] <= radius[sl]),
                             width=2 * radius[sl].mean()))
        scores = regression_summary(obs[sl], prediction.mean[sl], sd[sl])
        rows.append(dict(domain=name, method="Gaussian-scores",
                         nlpd=scores["nlpd"], crps=scores["crps"]))
    return rows


def extrapolation_example():
    x = np.linspace(.08, .68, 13)
    query = np.linspace(0., 1.6, 160)
    y = target(x)
    short = gp(x, y, query, .08**2, .08**2)
    linear = predict_gp(x[:, None], y, query[:, None],
                        lambda a, b: .25 + a @ b.T, zero, .08**2, .08**2)
    return x, y, query, short, linear
