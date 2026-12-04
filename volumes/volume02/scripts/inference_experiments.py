"""E03: approximation accuracy, computational cost and numerical checks."""
from dataclasses import dataclass
from pathlib import Path
import json
import time

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import cholesky, cho_solve, solve_triangular, toeplitz
from scipy.stats import multivariate_normal, norm

from gp_basics import rbf, predict_gp
from inference import (
    gaussian_kl, leapfrog, mean_field_for_gaussian, mcmc_example,
    optimization_example,
)
from kernels import matern
from sparse_gp import fit_sparse
from structured_gp import (
    interpolation_matrix, kron_product, kron_solve, lanczos_log_quadratic,
    low_rank_preconditioner, ski_product, solve_cg, toeplitz_product,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "experiments/e03-settings.json").read_text())


@dataclass(frozen=True)
class RbfCovariance:
    lengthscale: float
    signal_sd: float

    def __call__(self, x, z):
        return rbf(x, z, self.lengthscale, self.signal_sd)

    def diagonal(self, x):
        return np.full(len(x), self.signal_sd**2)


def sparse_design(size, seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, size))[:, None]
    query = np.linspace(.004, .996, SETTINGS["test_count"])[:, None]

    def truth(values):
        position = values[:, 0]
        return (.65 * np.sin(2 * np.pi * position * 2.0)
                + .30 * np.cos(2 * np.pi * position * 8.0)
                + .20 * np.sin(2 * np.pi * position * 15.0))

    noise_sd = SETTINGS["noise_sd"]
    return (x, truth(x) + rng.normal(0., noise_sd, size), query, truth(query),
            truth(query) + rng.normal(0., noise_sd, len(query)))


def solve_dense(x, y, query, kernel, noise):
    gram = kernel(x, x)
    gram.flat[::len(x) + 1] += noise
    lower = cholesky(gram, lower=True, overwrite_a=True, check_finite=False)
    del gram
    cross = kernel(x, query)
    projected = solve_triangular(lower, cross, lower=True, check_finite=False)
    whitened = solve_triangular(lower, y, lower=True, check_finite=False)
    variance = kernel.diagonal(query) - np.sum(projected**2, axis=0)
    return projected.T @ whitened, variance, variance + noise


def run_predictor(data, model, inducing_count=0):
    x, y, query = data[:3]
    kernel = RbfCovariance(SETTINGS["lengthscale"], SETTINGS["signal_sd"])
    noise = SETTINGS["noise_sd"]**2
    if model == "exact":
        return solve_dense(x, y, query, kernel, noise)
    inducing = np.linspace(0., 1., inducing_count)[:, None]
    approximation = fit_sparse(x, y, inducing, kernel, noise, model, SETTINGS["inducing_jitter"])
    return approximation.predict(query)


def metrics(prediction, truth, observed, dense_prediction):
    mean, latent_var, variance = prediction
    if np.any(latent_var < -1e-9) or np.any(variance <= 0) or not np.isfinite(mean).all():
        raise ValueError("invalid predictive moments")
    sd = np.sqrt(variance)
    standard_error = (observed - mean) / sd
    quantile = norm.ppf(.975)
    return {
        "rmse_latent": float(np.sqrt(np.mean((truth - mean)**2))),
        "rmse_mean_vs_exact": float(np.sqrt(np.mean((dense_prediction[0] - mean)**2))),
        "mean_abs_var_vs_exact": float(np.mean(np.abs(dense_prediction[1] - latent_var))),
        "nlpd_obs": float(-np.mean(norm.logpdf(observed, mean, sd))),
        "crps_obs": float(np.mean(sd * (standard_error * (2 * norm.cdf(standard_error) - 1)
                                        + 2 * norm.pdf(standard_error) - 1 / np.sqrt(np.pi)))),
        "coverage_95": float(np.mean(np.abs(standard_error) <= quantile)),
        "interval_width": float(np.mean(2 * quantile * sd)),
    }


def benchmark_sparse():
    rows = []
    tests = [("exact", 0)] + [(method, count) for method in ("dtc", "fitc", "vfe")
                              for count in SETTINGS["inducing_counts"]]
    for size in SETTINGS["train_sizes"]:
        for seed in SETTINGS["seeds"]:
            data = sparse_design(size, seed)
            reference = run_predictor(data, "exact")
            for method, count in tests:
                row = {"n": size, "seed": seed, "method": method, "m": count}
                timings = []
                try:
                    for _ in range(SETTINGS["timing_repeats"]):
                        start = time.perf_counter()
                        prediction = run_predictor(data, method, count)
                        timings.append(time.perf_counter() - start)
                    row.update(metrics(prediction, *data[3:], reference),
                               wall_ms=float(1000 * np.median(timings)), status="ok")
                except (ValueError, np.linalg.LinAlgError) as error:
                    row.update(status="failed", message=str(error))
                rows.append(row)
    return rows


def summarize_sparse(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["n"], row["method"], row["m"]), []).append(row)
    fields = ("rmse_latent", "rmse_mean_vs_exact", "mean_abs_var_vs_exact", "nlpd_obs",
              "crps_obs", "coverage_95", "interval_width", "wall_ms")
    summary = []
    for (size, method, count), cases in sorted(groups.items()):
        valid = [r for r in cases if r["status"] == "ok"]
        scores = {
            f"{field}_{stat}": float(np.quantile([r[field] for r in valid], q))
            for field in fields for stat, q in (("q1", .25), ("median", .5), ("q3", .75))
        } if valid else {}
        summary.append({"n": size, "method": method, "m": count,
                        "planned": len(cases), "success": len(valid), **scores})
    return summary


def structured_example():
    rng = np.random.default_rng(406)
    axis_a, axis_b = np.linspace(0, 1, 12)[:, None], np.linspace(0, 1, 15)[:, None]
    first = rbf(axis_a, axis_a, .22, 1.)
    second = matern(axis_b, axis_b, .14)
    flat = rng.normal(size=len(first) * len(second))
    noise = .02
    separable = np.kron(first, second)
    dense_kron = separable + noise * np.eye(len(flat))
    solution, logdet = kron_solve(first, second, noise, flat)
    assert_allclose(kron_product(first, second, flat), separable @ flat, atol=2e-12)
    assert_allclose(solution, np.linalg.solve(dense_kron, flat), atol=2e-10)
    assert_allclose(logdet, np.linalg.slogdet(dense_kron)[1], atol=2e-10)

    positions = np.linspace(0, 1, SETTINGS["structured_n"])[:, None]
    kernel = RbfCovariance(.065, 1.)
    noise = .0004
    first_column = kernel(positions, positions[:1]).ravel()
    column = first_column.copy()
    column[0] += noise
    dense = toeplitz(column)
    right = rng.normal(size=len(positions))
    operator = lambda vector: toeplitz_product(column, vector)
    fft_error = np.max(np.abs(operator(right) - dense @ right))
    assert fft_error < 1e-12
    inducing = np.linspace(0, 1, 20)[:, None]
    factor = cholesky(kernel(inducing, inducing) + 1e-9 * np.eye(len(inducing)), lower=True)
    root = solve_triangular(factor, kernel(inducing, positions), lower=True).T
    preconditioner = low_rank_preconditioner(root, noise)
    cg_rows = []
    ref = cho_solve((cholesky(dense, lower=True), True), right)
    for name, selected in (("CG", None), ("PCG", preconditioner)):
        start = time.perf_counter()
        estimate, result = solve_cg(operator, right, selected)
        elapsed = time.perf_counter() - start
        assert result["status"] == 0
        result["solution_relative_error"] = float(np.linalg.norm(estimate - ref) / np.linalg.norm(ref))
        result.update(method=name, solve_ms=1000 * elapsed)
        cg_rows.append(result)

    irregular = np.sort(rng.uniform(0, 1, 120))
    covariance = kernel(irregular[:, None], irregular[:, None])
    ski_rows = []
    for nodes in (32, 64, 128, 256):
        grid = np.linspace(0., 1., nodes)
        weights = interpolation_matrix(irregular, grid)
        column_u = kernel(grid[:, None], grid[:1, None]).ravel()
        dense_approximation = weights @ toeplitz(column_u) @ weights.T
        vector = rng.normal(size=len(irregular))
        reference_product = dense_approximation @ vector
        estimate = ski_product(weights, column_u, vector)
        assert_allclose(reference_product, estimate, atol=2e-12)
        ski_rows.append({"grid": nodes,
                         "relative_gram_error": float(np.linalg.norm(covariance - dense_approximation)
                                                      / np.linalg.norm(covariance)),
                         "matvec_max_abs": float(np.max(np.abs(reference_product - estimate)))})

    eigenvalues, eigenvectors = np.linalg.eigh(dense)
    probes = rng.choice([-1., 1.], size=(SETTINGS["slq_probes"], len(dense)))
    exact_logdet = float(np.log(eigenvalues).sum())
    dense_probe_values = (probes @ eigenvectors)**2 @ np.log(eigenvalues)
    exact_probe_average = float(dense_probe_values.mean())
    slq_rows = []
    for steps in SETTINGS["slq_steps"]:
        approximations = [lanczos_log_quadratic(operator, probe, steps) for probe in probes]
        estimate = float(np.mean(approximations))
        slq_rows.append({"steps": steps, "estimate": estimate,
                         "abs_quadrature_error": abs(estimate - exact_probe_average),
                         "abs_total_error": abs(estimate - exact_logdet)})
    return {
        "kronecker_max_abs_solve": float(np.max(np.abs(solution - np.linalg.solve(dense_kron, flat)))),
        "kronecker_logdet_abs": abs(logdet - np.linalg.slogdet(dense_kron)[1]),
        "toeplitz_matvec_max_abs": float(fft_error), "cg": cg_rows, "ski": ski_rows,
        "slq": slq_rows, "exact_logdet": exact_logdet, "same_probes_logdet": exact_probe_average,
    }


def check_sparse():
    x = np.linspace(0., 1., 29)[:, None]
    y = np.sin(4 * np.pi * x[:, 0])
    kernel = RbfCovariance(.14, 1.)
    inducing = x[::5]
    noise = .04
    result = fit_sparse(x, y, inducing, kernel, noise)
    features = solve_triangular(result.inducing_factor, kernel(inducing, x), lower=True)
    q = features.T @ features
    approximation = multivariate_normal.logpdf(y, cov=q + noise * np.eye(len(x)))
    reference_bound = approximation - np.trace(kernel(x, x) - q) / (2 * noise)
    assert_allclose(result.log_objective, reference_bound, atol=1e-10, rtol=0)
    mean = features.T @ result.white_mean
    cov = cho_solve((result.precision_factor, True), np.eye(len(inducing)))
    marginals = kernel.diagonal(x) - q.diagonal() + np.sum(features * (cov @ features), axis=0)
    expected_loglik = -.5 * np.sum(np.log(2 * np.pi * noise) + ((y - mean)**2 + marginals) / noise)
    kl = .5 * (np.trace(cov) + result.white_mean @ result.white_mean - len(inducing)
               + 2 * np.log(result.precision_factor.diagonal()).sum())
    assert_allclose(expected_loglik - kl, reference_bound, atol=1e-10, rtol=0)
    full = multivariate_normal.logpdf(y, cov=kernel(x, x) + noise * np.eye(len(x)))
    assert full >= reference_bound - 1e-10
    dtc = fit_sparse(x, y, inducing, kernel, noise, "dtc")
    assert_allclose(dtc.predict(x), result.predict(x), atol=1e-12)
    fitc = fit_sparse(x, y, inducing, kernel, noise, "fitc")
    fitc_objective = multivariate_normal.logpdf(
        y, cov=q + np.diag(kernel.diagonal(x) - q.diagonal() + noise))
    assert_allclose(fitc.log_objective, fitc_objective, atol=1e-10, rtol=0)
    small_x = x[::3]
    small_y = y[::3]
    saturated = fit_sparse(small_x, small_y, small_x, kernel, noise, jitter=0.)
    test = np.linspace(.05, .95, 17)[:, None]
    exact = predict_gp(small_x, small_y, test, kernel, lambda t: np.zeros(len(t)), noise, noise)
    saturated_mean = saturated.predict(test)[0]
    assert_allclose(saturated_mean, exact.mean, atol=1e-10, rtol=0)
    return {"collapsed_dense_abs": abs(result.log_objective - reference_bound),
            "explicit_elbo_abs": abs(expected_loglik - kl - reference_bound),
            "evidence_minus_bound": float(full - reference_bound),
            "fitc_dense_abs": abs(fitc.log_objective - fitc_objective),
            "full_inducing_mean_max_abs": float(np.max(np.abs(saturated_mean - exact.mean)))}


def check_inference():
    q, p = np.array([.8, -.4]), np.array([1.2, .4])
    precision = np.array([[1., -.4], [-.4, 1.6]])
    gradient = lambda value: precision @ value
    trial_q, trial_p = leapfrog(q, p, gradient, .11, 19)
    back_q, back_p = leapfrog(trial_q, -trial_p, gradient, .11, 19)
    assert_allclose(back_q, q, atol=1e-13, rtol=0)
    assert_allclose(back_p, -p, atol=1e-13, rtol=0)
    from scipy.integrate import quad
    mean, std = 1.7, .8
    target_mean, target_std = 2., 1.3
    by_density = quad(lambda x: norm.pdf(x, mean, std) * (
        norm.logpdf(x, mean, std) - norm.logpdf(x, target_mean, target_std)),
        mean - 12 * std, mean + 12 * std, epsabs=1e-13)[0]
    formula = gaussian_kl(mean, std, target_mean, target_std)
    assert_allclose(formula, by_density, atol=1e-12, rtol=0)
    corr = .9
    _, diagonal = mean_field_for_gaussian(np.zeros(2), np.array([[1., corr], [corr, 1.]]))
    assert_allclose(diagonal, [1 - corr**2]*2, atol=1e-12)
    return {"leapfrog_reversibility": float(max(np.max(np.abs(back_q-q)), np.max(np.abs(back_p+p)))),
            "gaussian_kl_integral_abs": abs(formula - by_density),
            "mean_field_variance": diagonal.tolist()}
