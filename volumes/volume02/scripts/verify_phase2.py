"""Rebuild Phase 2 figures and tables, and check independently computed results."""

import argparse
from importlib.metadata import version
from pathlib import Path
import json
import platform
import re
from time import perf_counter

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.linalg import cho_solve, cholesky, solve
from scipy.sparse.linalg import cg
from scipy.stats import multivariate_normal, norm

from examples import (
    MATERIAL_NOISE_VAR, MATERIAL_X, MATERIAL_Y, SEED, constant_material_mean,
    learning_setup, linear_material_mean, material_hyperparameter_mixture, material_kernel,
)
from figures import (
    ROOT, bayes_figure, conditioning_figure, configure, decision_figure, joint_figure,
    likelihood_figure, material_figure, prior_prediction_figure, save_figure, stability_figure,
)
from gp_basics import (
    condition_normal, fit_multistart, log_marginal_and_grad, normal_mean_update,
    predict_gp, rbf, threshold_action,
)
from gpytorch_reference import botorch_fixed_reference, fixed_reference, torch_log_marginal_and_grad

SETTINGS = json.loads((ROOT / "experiments" / "e01-settings.json").read_text())


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def foundational_checks():
    risks = [threshold_action(76, sd, 74, 4, 1) for sd in (1, 5)]
    assert risks[0][-1] == "accept" and risks[1][-1] == "reject"
    bivariate = condition_normal(
        np.array([0.]), np.array([0.]), np.array([[4.]]), np.array([[3.]]),
        np.array([[9.]]), np.array([2.]),
    )
    assert_allclose([bivariate[0][0], bivariate[1][0, 0]], [1.5, 6.75], atol=1e-12)
    block = condition_normal(
        np.zeros(2), np.array([1.]), np.array([[2., 1.], [1., 2.]]),
        np.array([[1.], [0.5]]), np.array([[3.]]), np.array([2., -1.]),
    )
    assert_allclose([block[0][0], block[1][0, 0]], [2.0, 2.5], atol=1e-12)
    observations = np.array([78., 74., 77.])
    posterior_mean, posterior_var = normal_mean_update(75, 16, observations, 4)

    def joint_density(mean):
        return norm.pdf(mean, 75, 4) * np.prod(norm.pdf(observations, mean, 2))

    normalizer = quad(joint_density, 25, 125, epsabs=1e-14)[0]
    numeric_mean = quad(lambda m: m * joint_density(m), 25, 125, epsabs=1e-12)[0] / normalizer
    numeric_var = (
        quad(lambda m: (m - posterior_mean)**2 * joint_density(m), 25, 125, epsabs=1e-12)[0]
        / normalizer
    )
    assert_allclose([numeric_mean, numeric_var], [posterior_mean, posterior_var], atol=1e-10)
    return {"decision": risks, "normal_mean": posterior_mean, "normal_var": posterior_var,
            "quadrature_error": max_abs([numeric_mean, numeric_var], [posterior_mean, posterior_var])}


def posterior_checks():
    def zero(x):
        return np.zeros(len(x))

    def unit_kernel(x, z):
        return rbf(x, z, 0.5, 1)

    x = np.array([[0.], [1.]])
    y = np.array([1., -0.5])
    query = np.array([[0.25], [0.75]])
    fixed = predict_gp(x, y, query, unit_kernel, zero, 0.1, 0.1)
    assert_allclose(fixed.mean, [0.6780044386522548, -0.1894126424314832], atol=1e-13, rtol=0)
    assert_allclose(fixed.latent_cov, [[0.24890212379855148, 0.17802197797968905],
                                     [0.17802197797968905, 0.24890212379855137]],
                    atol=1e-13, rtol=0)

    x = MATERIAL_X
    y = MATERIAL_Y
    query = np.array([[-0.10], [0.24], [0.50], [0.81], [1.17]])
    known_query_var = np.array([4., 4., 9., 4., 4.])
    prediction = predict_gp(x, y, query, material_kernel, linear_material_mean,
                            MATERIAL_NOISE_VAR, known_query_var)
    cov_yy = material_kernel(x, x) + MATERIAL_NOISE_VAR * np.eye(len(x))
    cross = material_kernel(x, query)
    beta = solve(cov_yy, cross, assume_a="gen")
    independent_mean = linear_material_mean(query) + beta.T @ (y - linear_material_mean(x))
    independent_cov = material_kernel(query, query) - cross.T @ beta
    assert_allclose(prediction.mean, independent_mean, atol=SETTINGS["dense_absolute_tolerance"], rtol=0)
    assert_allclose(prediction.latent_cov, independent_cov,
                    atol=SETTINGS["dense_absolute_tolerance"], rtol=0)
    torch_mean, torch_cov, torch_observation, torch_score = fixed_reference(
        x, y, query, 0.22, 10., lambda z: 70 + 5 * z[..., 0],
        MATERIAL_NOISE_VAR, known_query_var,
    )
    expected_score = multivariate_normal.logpdf(y, mean=linear_material_mean(x), cov=cov_yy)
    library_tol = SETTINGS["library_absolute_tolerance"]
    assert_allclose(torch_mean, prediction.mean, atol=library_tol, rtol=0)
    assert_allclose(torch_cov, prediction.latent_cov, atol=library_tol, rtol=0)
    assert_allclose(torch_observation, prediction.observation_cov, atol=library_tol, rtol=0)
    assert_allclose(torch_score, expected_score, atol=library_tol, rtol=0)

    base = predict_gp(x, y, query, material_kernel, constant_material_mean, 4., 4.)
    bo_mean, bo_cov, bo_observation = botorch_fixed_reference(x, y, query, .22, 10., 72.5, 4., 4.)
    assert_allclose(bo_mean, base.mean, atol=library_tol, rtol=0)
    assert_allclose(bo_cov, base.latent_cov, atol=library_tol, rtol=0)
    assert_allclose(bo_observation, base.observation_cov, atol=library_tol, rtol=0)

    a, b, c, s = 1.7, -0.1, 70., 12.
    transformed = predict_gp(
        (x - b) / a, (y - c) / s, (query - b) / a,
        lambda u, v: rbf(u, v, 0.22 / a, 10. / s),
        lambda u: (linear_material_mean(a * u + b) - c) / s,
        MATERIAL_NOISE_VAR / s**2, known_query_var / s**2,
    )
    assert_allclose(s * transformed.mean + c, prediction.mean, atol=2e-12, rtol=0)
    assert_allclose(s**2 * transformed.observation_cov, prediction.observation_cov, atol=2e-12, rtol=0)
    assert_allclose(prediction.observation_cov - prediction.latent_cov,
                    np.diag(known_query_var), atol=1e-12)
    all_query = np.vstack((query, [[.64]]))
    before = predict_gp(x, y, all_query, material_kernel, linear_material_mean, 4., 4.)
    cross = before.latent_cov[:-1, -1]
    v_a = before.observation_cov[-1, -1]
    mean_update = before.mean[:-1] + cross * (67. - before.mean[-1]) / v_a
    cov_update = before.latent_cov[:-1, :-1] - np.outer(cross, cross) / v_a
    after = predict_gp(
        np.vstack((x, [[.64]])), np.append(y, 67.), query, material_kernel,
        linear_material_mean, 4.,
    )
    assert_allclose(mean_update, after.mean, atol=1e-10, rtol=0)
    assert_allclose(cov_update, after.latent_cov, atol=1e-10, rtol=0)
    rng = np.random.default_rng(SEED)
    samples = rng.multivariate_normal(fixed.mean, fixed.latent_cov, size=SETTINGS["mc_samples"])
    empirical_cov = np.cov(samples, rowvar=False)
    assert_allclose(empirical_cov, fixed.latent_cov, atol=0.006, rtol=0)
    return fixed, {
        "dense_mean_max_abs": max_abs(prediction.mean, independent_mean),
        "dense_covariance_max_abs": max_abs(prediction.latent_cov, independent_cov),
        "gpytorch_mean_max_abs": max_abs(prediction.mean, torch_mean),
        "gpytorch_covariance_max_abs": max_abs(prediction.latent_cov, torch_cov),
        "gpytorch_observation_covariance_max_abs": max_abs(prediction.observation_cov, torch_observation),
        "gpytorch_total_log_marginal_abs": abs(expected_score - torch_score),
        "botorch_mean_max_abs": max_abs(base.mean, bo_mean),
        "botorch_covariance_max_abs": max_abs(base.latent_cov, bo_cov),
        "botorch_observation_covariance_max_abs": max_abs(base.observation_cov, bo_observation),
        "scaled_mean_max_abs": max_abs(prediction.mean, s * transformed.mean + c),
        "scaled_covariance_max_abs": max_abs(prediction.observation_cov, s**2 * transformed.observation_cov),
        "sequential_mean_max_abs": max_abs(mean_update, after.mean),
        "sequential_covariance_max_abs": max_abs(cov_update, after.latent_cov),
        "mc_covariance_max_abs": max_abs(empirical_cov, fixed.latent_cov),
        "mc_fixed_correlation": float(np.corrcoef(samples, rowvar=False)[0, 1]),
        "fixed_mean": fixed.mean.tolist(), "fixed_covariance": fixed.latent_cov.tolist(),
    }


def learning_checks():
    starts, bounds, prior = learning_setup()
    results = {}
    for mode, chosen_prior in (("ml", None), ("map", prior)):
        fits = fit_multistart(MATERIAL_X, MATERIAL_Y, starts, bounds, chosen_prior)
        results[mode] = [
            {"objective": float(-fit.fun), "success": bool(fit.success), "iterations": int(fit.nit),
             "status": str(fit.message), "lengthscale": float(np.exp(fit.x[0])),
             "signal_sd": float(np.exp(fit.x[1])), "noise_sd": float(np.exp(fit.x[2])),
             "mean": float(fit.x[3])}
            for fit in fits
        ]
        assert all(np.isfinite(fit.fun) for fit in fits)
    parameters = np.array([np.log(.22), np.log(10.), np.log(2.), 72.5])
    score, grad = log_marginal_and_grad(parameters, MATERIAL_X, MATERIAL_Y)
    step = SETTINGS["gradient_step"]
    finite_difference = np.array([
        (log_marginal_and_grad(parameters + d, MATERIAL_X, MATERIAL_Y)[0]
         - log_marginal_and_grad(parameters - d, MATERIAL_X, MATERIAL_Y)[0]) / (2 * step)
        for d in np.eye(4) * step
    ])
    torch_score, torch_grad = torch_log_marginal_and_grad(parameters, MATERIAL_X, MATERIAL_Y)
    cov = rbf(MATERIAL_X, MATERIAL_X, .22, 10.) + 4 * np.eye(len(MATERIAL_X))
    scipy_score = multivariate_normal.logpdf(MATERIAL_Y, mean=np.full(len(MATERIAL_X), 72.5), cov=cov)
    assert_allclose(grad, finite_difference, atol=SETTINGS["gradient_absolute_tolerance"], rtol=0)
    assert_allclose(grad, torch_grad, atol=1e-11, rtol=0)
    assert_allclose(score, [torch_score, scipy_score], atol=1e-11, rtol=0)
    lengths, weights, means, variances, mean, within, between = material_hyperparameter_mixture()

    def mixture_density(value):
        return weights @ norm.pdf(value, means, np.sqrt(variances))

    integration_mean = quad(lambda v: v * mixture_density(v), 0, 160, epsabs=1e-12)[0]
    integration_variance = quad(lambda v: (v - mean)**2 * mixture_density(v),
                                0, 160, epsabs=1e-12)[0]
    assert_allclose([integration_mean, integration_variance], [mean, within + between],
                    atol=1e-10, rtol=0)
    mixture = {"lengthscales": lengths.tolist(), "weights": weights.tolist(),
               "conditional_means": means.tolist(), "conditional_variances": variances.tolist(),
               "mean": mean, "within_variance": within, "between_variance": between,
               "quadrature_max_abs": max_abs([integration_mean, integration_variance],
                                             [mean, within + between])}
    return {"fits": results, "hyperparameter_mixture": mixture, "fixed_log_marginal": score, "analytic_gradient": grad.tolist(),
            "finite_difference_max_abs": max_abs(grad, finite_difference),
            "autograd_max_abs": max_abs(grad, torch_grad),
            "scipy_log_marginal_abs": abs(score - scipy_score)}


def stability_checks():
    x = np.array([0., 0., 1e-7, 0.7, 1., 1.])[:, None]
    noise = SETTINGS["ill_conditioned_noise_variance"]
    cov = rbf(x, x, .35, 1.) + noise * np.eye(len(x))
    target = np.array([1., -1., 0.5, 0.25, -0.5, 0.5])
    response = cov @ target
    rows = []
    for dtype in (np.float64, np.float32):
        for jitter in SETTINGS["jitter_values"]:
            regularized = (cov + jitter * np.eye(len(x))).astype(dtype)
            row = {"dtype": dtype.__name__, "jitter": jitter}
            try:
                lower = cholesky(regularized, lower=True)
                computed = cho_solve((lower, True), response.astype(dtype)).astype(np.float64)
                row["relative_solution_error"] = float(np.linalg.norm(computed - target) / np.linalg.norm(target))
                row["original_relative_residual"] = float(np.linalg.norm(cov @ computed - response) / np.linalg.norm(response))
                row["regularized_relative_residual"] = float(
                    np.linalg.norm(regularized.astype(np.float64) @ computed - response) / np.linalg.norm(response)
                )
            except np.linalg.LinAlgError:
                row.update(relative_solution_error=None, original_relative_residual=None,
                           regularized_relative_residual=None)
            rows.append(row)
    assert rows[0]["relative_solution_error"] < 1e-6

    moderate_x = np.linspace(0., 1., 32)[:, None]
    moderate = rbf(moderate_x, moderate_x, .16, 1.) + .03 * np.eye(len(moderate_x))
    rhs = np.sin(7 * moderate_x[:, 0]) + .2
    iterations = []

    def callback(solution):
        iterations.append(float(np.linalg.norm(moderate @ solution - rhs) / np.linalg.norm(rhs)))

    estimate, info = cg(moderate, rhs, rtol=1e-10, atol=0, maxiter=100, callback=callback)
    expected = solve(moderate, rhs, assume_a="pos")
    assert info == 0
    assert_allclose(estimate, expected, atol=1e-8, rtol=0)
    timing = []
    rng = np.random.default_rng(SEED)
    for size in SETTINGS["timing_sizes"]:
        inputs = np.sort(rng.uniform(size=size))[:, None]
        matrix = rbf(inputs, inputs, .13, 1.) + .04 * np.eye(size)
        factor = cholesky(matrix, lower=True)
        outputs = rng.normal(size=size)
        measured = []
        for _ in range(SETTINGS["timing_repetitions"]):
            start = perf_counter()
            factor = cholesky(matrix, lower=True, check_finite=False)
            finished_factor = perf_counter()
            cho_solve((factor, True), outputs, check_finite=False)
            measured.append([finished_factor - start, perf_counter() - finished_factor])
        quartiles = np.quantile(1000 * np.asarray(measured), [.25, .50, .75], axis=0)
        timing.append({"n": size, "factor_ms_quartiles": quartiles[:, 0].tolist(),
                       "solve_ms_quartiles": quartiles[:, 1].tolist()})
    return {"condition_number": float(np.linalg.cond(cov)), "rows": rows,
            "cg_iterations": len(iterations), "cg_relative_residual": iterations[-1],
            "cg_solution_max_abs": max_abs(estimate, expected), "timings": timing}


def write_tables(learning, stability):
    destination = ROOT / "manuscript" / "generated"
    destination.mkdir(exist_ok=True)
    rows = [
        "| 推定 | 初期値 | 長さ尺度 | 信号SD [MPa] | ノイズSD [MPa] | 反復 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, fits in learning["fits"].items():
        for start, fit in enumerate(fits, 1):
            rows.append(f"| {mode.upper()} | {start} | {fit['lengthscale']:.4f} | "
                        f"{fit['signal_sd']:.2f} | {fit['noise_sd']:.2f} | {fit['iterations']} |")
    rows.append("\n: 合成材料6件での初期値別の推定。SDは標準偏差。 {#tbl-learning}")
    (destination / "learning.qmd").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = [
        "| 精度 | jitter | 解の相対誤差 | 元の式の相対残差 |",
        "|---|---:|---:|---:|",
    ]
    for row in stability["rows"]:
        error = row["relative_solution_error"]
        residual = row["original_relative_residual"]
        if row["jitter"] not in (0., 1e-8, 1e-7, 1e-5):
            continue
        error_text = f"{error:.2e}" if error is not None else "分解失敗"
        residual_text = f"{residual:.2e}" if residual is not None else "—"
        rows.append(f"| {row['dtype']} | {row['jitter']:.0e} | {error_text} | {residual_text} |")
    rows.append("\n: 重複点を含む例で観察した数値誤差。 {#tbl-stability}")
    (destination / "stability.qmd").write_text("\n".join(rows) + "\n", encoding="utf-8")


def check_book_snippets():
    pattern = re.compile(r"^\x60\x60\x60\{\.python \.p2-check\}\n(.*?)^\x60\x60\x60$", re.M | re.S)
    results = {}
    for path in sorted((ROOT / "manuscript" / "chapters").glob("0[1-6]-*.qmd")):
        snippets = pattern.findall(path.read_text(encoding="utf-8"))
        context = {}
        for index, snippet in enumerate(snippets, 1):
            exec(compile(snippet, f"{path.name}:example-{index}", "exec"), context)
        results[path.name] = len(snippets)
    assert len(results) == 6 and all(results.values())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-book", action="store_true")
    args = parser.parse_args()
    basics = foundational_checks()
    fixed, posterior = posterior_checks()
    learning = learning_checks()
    stability = stability_checks()
    configure()
    for fig, name in (
        (decision_figure(), "ch01_decision"),
        (conditioning_figure(), "ch02_conditioning"),
        (bayes_figure(basics["normal_mean"], basics["normal_var"]), "ch03_bayes"),
        (material_figure(), "ch04_prediction"),
        (joint_figure(fixed), "ch04_joint"),
        (likelihood_figure(), "ch05_likelihood"),
        (prior_prediction_figure(), "ch05_prior"),
        (stability_figure(stability["rows"]), "ch06_stability"),
    ):
        save_figure(fig, name)
    write_tables(learning, stability)
    output = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        **{p: version(p) for p in ("numpy", "scipy", "matplotlib", "torch", "gpytorch", "botorch")}},
        "settings": SETTINGS, "basics": basics, "posterior": posterior,
        "learning": learning, "stability": stability,
    }
    if args.check_book:
        output["book_examples"] = check_book_snippets()
    path = ROOT / "experiments" / "e01-results.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Validated E01 results: {path.name}")


if __name__ == "__main__":
    main()
