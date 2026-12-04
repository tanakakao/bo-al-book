"""Small references for variance learning, Student-t modes, and input errors."""
from itertools import product

import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.special import digamma, logsumexp, polygamma
from scipy.stats import multivariate_normal, norm, t

from gp_basics import predict_gp, rbf
from observation_uncertainty import heteroscedastic


def group_log_variances(values):
    """Unbiased targets for log variance under independent normal replicates."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("provide finite values of shape (groups, repeats>=2)")
    variance = values.var(axis=1, ddof=1)
    if not (variance > 0).all():
        raise ValueError("zero replicate variance requires an explicit measurement model")
    half_df = (values.shape[1] - 1) / 2
    bias = digamma(half_df) - np.log(half_df)
    sampling_variance = float(polygamma(1, half_df))
    return np.log(variance) - bias, sampling_variance


def log_variance_example():
    x, values, grid, _, _ = heteroscedastic(501, 5)
    corrected, sampling_var = group_log_variances(values)
    location = float(corrected.mean())
    p = predict_gp(
        x[:, None], corrected, grid[:, None],
        lambda a, b: rbf(a, b, lengthscale=.35, signal_sd=1.4),
        lambda a: np.full(len(a), location), sampling_var,
    )
    latent_var = p.latent_cov.diagonal()
    median_v = np.exp(p.mean)
    mean_v = np.exp(p.mean + latent_var / 2)
    return x, corrected, grid, median_v, mean_v, sampling_var


def student_modes():
    """Compare two local Laplace approximations to a one-dimensional integral."""
    y = np.array([-3., 3.])
    scale, df, prior_var = .35, 4., 4.

    def log_joint(f):
        return norm.logpdf(f, scale=np.sqrt(prior_var)) + t.logpdf(y-f, df, scale=scale).sum()

    positive = minimize_scalar(lambda f: -log_joint(f), method="bounded", bounds=(1.5, 3.5))
    assert positive.success and log_joint(positive.x) > log_joint(0.)
    mode = float(positive.x)
    residual = y-mode
    curvature = (df+1)*(df*scale**2-residual**2)/(df*scale**2+residual**2)**2
    local_var = float(1/(1/prior_var+curvature.sum()))
    assert local_var > 0.
    peak = log_joint(mode)
    scaled = lambda f: np.exp(log_joint(f)-peak)
    half_mass = quad(scaled, 0., np.inf, epsabs=1e-10)[0]
    second = quad(lambda f: f*f*scaled(f), 0., np.inf, epsabs=1e-10)[0]
    left_local = float(norm.cdf(0., loc=mode, scale=np.sqrt(local_var)))
    return dict(positive_mode=mode, negative_mode=-mode, exact_mean=0.,
                exact_variance=second/half_mass, local_variance=local_var,
                exact_negative_mass=.5, positive_laplace_negative_mass=left_local)


def uncertain_training_example():
    """Enumerate four latent training designs under a finite measurement model."""
    design = np.array(list(product((.05, .43), (.53, .92))))
    y, target = np.array([.9, .85]), np.array([[.48]])
    noise_var = .12**2
    kernel = lambda a, b: rbf(a, b, lengthscale=.22, signal_sd=1.)
    log_prior = np.full(len(design), -np.log(len(design)))
    zeros = lambda a: np.zeros(len(a))
    covariances, crosses, means, variances, evidence = [], [], [], [], []
    for pair in design:
        x = pair[:, None]
        cov = kernel(x, x) + noise_var*np.eye(len(x))
        cross = kernel(x, target)
        p = predict_gp(x, y, target, kernel, zeros, noise_var)
        covariances.append(cov)
        crosses.append(cross)
        means.append(p.mean.item())
        variances.append(p.latent_cov.item())
        evidence.append(multivariate_normal.logpdf(y, mean=zeros(x), cov=cov))
    combined = log_prior+evidence
    post = np.exp(combined-logsumexp(combined))
    mean = post @ means
    variance = post @ variances + post @ (np.asarray(means)-mean)**2
    avg_cov, avg_cross = np.mean(covariances, axis=0), np.mean(crosses, axis=0)
    alpha = cho_solve(cho_factor(avg_cov, lower=True), avg_cross)
    approx_mean = (alpha.T @ y).item()
    approx_var = 1.-(avg_cross.T @ alpha).item()
    return dict(designs=design.tolist(), input_weights=np.exp(log_prior).tolist(),
                updated_weights=post.tolist(), exact_mean=float(mean), exact_variance=float(variance),
                gaussian_mean=approx_mean, gaussian_variance=approx_var)


def replicate_design(mean_var, batch_var, noise_var, r, batches):
    """Variance of a balanced average across independent batches and repeats."""
    return mean_var + batch_var/batches + noise_var/(r*batches)


def proof_results():
    _, _, _, median, mean, sampling_var = log_variance_example()
    np.testing.assert_allclose(sampling_var, np.pi**2/6-1, atol=1e-12)
    assert np.all(mean >= median)
    modes = student_modes()
    assert 2.8 < modes["positive_mode"] < 3.
    assert modes["exact_variance"] > 8*modes["local_variance"]
    inputs = uncertain_training_example()
    np.testing.assert_allclose(sum(inputs["updated_weights"]), 1., atol=1e-12)
    assert inputs["updated_weights"][2] > inputs["input_weights"][2]
    assert abs(inputs["exact_mean"]-inputs["gaussian_mean"]) > .02
    variance = {
        "eight_same_batch": replicate_design(.1, .3, .6, 8, 1),
        "four_batches_two_repeats": replicate_design(.1, .3, .6, 2, 4),
    }
    np.testing.assert_allclose(list(variance.values()), [.475, .25])
    return dict(log_variance_sampling_var=sampling_var,
                student_t_modes=modes, latent_training_input=inputs,
                balanced_repeat_variance=variance)
