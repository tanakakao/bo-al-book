"""Check formulas independently of the E02 comparisons."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import norm

from gp_basics import rbf
from kernel_experiments import SETTINGS, component_example, rff_experiment, local_length, series_models
from kernels import brownian, gibbs, linear, matern, periodic, polynomial, rational_quadratic, spectral_mixture


def gpytorch_reference():
    import gpytorch
    import torch

    x = np.array([[.0], [.08], [.28], [.39], [.67], [.91]])
    query = np.array([[.10], [.22], [.51], [.85], [1.11]])
    tx, tq = (torch.as_tensor(a, dtype=torch.float64) for a in (x, query))
    kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=1.5)).double()
    kernel.base_kernel.lengthscale = tx.new_tensor(.25)
    kernel.outputscale = tx.new_tensor(.72**2)
    with torch.no_grad():
        library = kernel(tx, tq).to_dense().numpy()
    reference = matern(x, query, lengthscale=.25, signal_sd=.72)
    assert_allclose(library, reference, atol=1e-10, rtol=0)
    return float(np.max(np.abs(library - reference)))


def checks():
    rng = np.random.default_rng(2026)
    x = np.sort(rng.uniform(0, 1, 38))[:, None]
    x = np.vstack((x, x[0]))
    models = {
        **series_models(),
        "mat12": lambda a,b: matern(a,b, .3, nu=.5),
        "mat52": lambda a,b: matern(a,b, .3, nu=2.5),
        "rq": rational_quadratic, "linear": linear, "poly": polynomial, "brownian": brownian,
    }
    minimum_eigenvalues = {}
    for name, kernel in models.items():
        gram = kernel(x, x)
        assert_allclose(gram, gram.T, atol=1e-11, rtol=0)
        np.linalg.cholesky(gram + 1e-9 * np.eye(len(gram)))
        minimum_eigenvalues[name] = float(np.linalg.eigvalsh(gram)[0])
        assert minimum_eigenvalues[name] >= -1e-10
    invalid_x = np.linspace(0., 1., 5)
    invalid = np.exp(-(invalid_x[:, None] - invalid_x[None, :])**4)
    invalid_min = float(np.linalg.eigvalsh(invalid)[0])
    assert invalid_min < -.01

    weights = np.array([.72, .28])
    frequencies = np.array([2.4, 5.])
    sds = np.array([.33, .55])
    lags = np.array([0., .09, .24, .66, 1.2])

    def density(freq):
        return .5 * np.sum(weights * (norm.pdf(freq, frequencies, sds)
                                      + norm.pdf(freq, -frequencies, sds)))

    quadrature = np.array([quad(lambda f: np.cos(2*np.pi*f*lag) * density(f), -12, 12,
                                epsabs=1e-12)[0] for lag in lags])
    closed = spectral_mixture(lags[:, None], np.array([[0.]]), weights, frequencies, sds)[:, 0]
    assert_allclose(quadrature, closed, atol=1e-10, rtol=0)

    x1, x2 = .28, .42
    ell = local_length(np.array([[x1], [x2]]))

    def bump(t, center, scale):
        return (2/(np.pi*scale**2))**.25 * np.exp(-((t-center)/scale)**2)

    integral = quad(lambda t: bump(t, x1, ell[0]) * bump(t, x2, ell[1]),
                    -4, 4, epsabs=1e-12)[0]
    gibbs_value = gibbs(np.array([[x1]]), np.array([[x2]]), local_length)[0, 0]
    assert_allclose(gibbs_value, integral, atol=1e-10, rtol=0)
    assert_allclose(gibbs(x, x, lambda v: np.full(len(v), .2)), rbf(x, x, .2, 1.),
                    atol=1e-12, rtol=0)
    assert_allclose(periodic(x, x+1.), periodic(x,x), atol=1e-12, rtol=0)

    _, _, _, means, blocks, total = component_example()
    assert_allclose(means.sum(0), total.mean, atol=1e-10, rtol=0)
    assert_allclose(blocks.sum((0, 1)), total.latent_cov, atol=1e-10, rtol=0)
    assert_allclose(blocks[0, 1], blocks[1, 0].T, atol=1e-10, rtol=0)
    index = 32
    component_cov = float(blocks[0, 1, index, index])

    sample_grid = np.arange(9) * SETTINGS["alias_interval"]
    fs = 1 / SETTINGS["alias_interval"]
    alias = float(np.max(np.abs(np.cos(2*np.pi*sample_grid*(fs-1))
                                - np.cos(2*np.pi*sample_grid))))
    assert alias < 1e-12
    rows = rff_experiment()
    means_rff = {
        str(count): float(np.mean([r["relative_frobenius_error"]
                                   for r in rows if r["frequencies"] == count]))
        for count in SETTINGS["rff_features_pairs"]
    }
    return {"kernel_gram_min_eigenvalues": minimum_eigenvalues,
            "invalid_min_eigenvalue": invalid_min,
            "gpytorch_matern_max_abs": gpytorch_reference(),
            "spectral_quadrature_max_abs": float(np.max(abs(quadrature-closed))),
            "gibbs_quadrature_abs": abs(gibbs_value-integral),
            "additive_reconstruction_mean_max_abs": float(np.max(abs(means.sum(0)-total.mean))),
            "additive_reconstruction_cov_max_abs": float(np.max(abs(blocks.sum((0,1))-total.latent_cov))),
            "component_cross_covariance": component_cov,
            "alias_sample_max_abs": alias, "rff_mean_relative_error": means_rff}
