"""Paired fixed-parameter comparisons and numerical references for Part II."""
import json
from pathlib import Path
from functools import partial

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

from gp_basics import predict_gp, rbf
from kernels import (
    additive_posterior, brownian, change_gate, gibbs, linear, matern,
    periodic, polynomial, rational_quadratic, rff_features, soft_partition,
    spectral_mixture, warp_coordinate, window_gate,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "experiments" / "e02-settings.json").read_text())
NOISE_SD = SETTINGS["noise_sd"]


def zero(x):
    return np.zeros(len(x))


def kernel_sum(*kernels):
    return lambda x, z: sum(kernel(x, z) for kernel in kernels)


def axis_kernel(kernel, axis):
    return lambda x, z: kernel(x[:, axis:axis + 1], z[:, axis:axis + 1])


def additive_models():
    first = axis_kernel(partial(matern, lengthscale=.18, signal_sd=.85), 0)
    second = axis_kernel(partial(periodic, period=.72, lengthscale=.82, signal_sd=.60), 1)

    def interaction(x, z):
        return first(x, z) * second(x, z) / (.85 * .60)**2

    return first, second, interaction


def additive_truth(x):
    return .85 * np.sin(2 * np.pi * x[:, 0]) + .60 * np.cos(2 * np.pi * x[:, 1] / .72)


def product_truth(x):
    first = np.sin(2 * np.pi * x[:, 0])
    second = np.cos(2 * np.pi * x[:, 1] / .72)
    return first * second


def periodic_truth(x):
    coordinate = x[:, 0]
    return .8 * np.sin(2 * np.pi * coordinate / .38) + .24 * np.cos(4 * np.pi * coordinate / .38)


def drift_truth(x):
    coordinate = x[:, 0]
    return .8 * np.sin(2 * np.pi * (coordinate / .38 + .36 * coordinate**2))


def cp_gate(x):
    return change_gate(x, .51, .055)


def middle_gate(x):
    return window_gate(x, .35, .68, .045)


def local_length(x):
    return .22 - .17 * cp_gate(x)


def switching_truth(x):
    pos = x[:, 0]
    gate = cp_gate(x)
    return (1 - gate) * np.cos(2 * np.pi * pos) + gate * .69 * np.sin(13 * np.pi * pos)


def window_truth(x):
    pos = x[:, 0]
    return .75 * np.cos(2 * np.pi * pos) + middle_gate(x) * .60 * np.sin(17 * np.pi * pos)


def series_models():
    def cp(x, z):
        return soft_partition(x, z, partial(matern, lengthscale=.22),
                              partial(matern, lengthscale=.045), cp_gate, normalize=True)

    def cw(x, z):
        main = matern(x, z, lengthscale=.22, signal_sd=.85)
        local = matern(x, z, lengthscale=.045, signal_sd=.55)
        return main + np.outer(middle_gate(x), middle_gate(z)) * local

    def warped(x, z):
        transformed = [warp_coordinate(a, .51, .15, .95) for a in (x, z)]
        return matern(*transformed, lengthscale=.16)

    return {
        "rbf": partial(rbf, lengthscale=.145, signal_sd=1.),
        "matern": partial(matern, lengthscale=.145),
        "periodic": partial(periodic, period=.38, lengthscale=1.25),
        "period_wrong": partial(periodic, period=.42, lengthscale=1.25),
        "locally_periodic": lambda x, z: (
            periodic(x, z, period=.38, lengthscale=1.25) * rbf(x, z, .65, 1.)
        ),
        "spectral_mixture": partial(spectral_mixture, weights=[.78, .22],
                                    frequencies=[1/.38, 2/.38], frequency_sds=[.22, .35]),
        "change_point": cp,
        "change_window": cw,
        "warp": warped,
        "gibbs": partial(gibbs, local_lengthscale=local_length),
    }


def make_case(case, seed):
    rng = np.random.default_rng(seed)
    series = series_models()
    if case in {"additive", "interaction"}:
        size = SETTINGS["structure_train"]
        train = rng.uniform([0, 0], [.78, 1], size=(size, 2))
        grid = np.linspace(.04, .96, 9)
        within = np.array(np.meshgrid(.78 * grid, grid)).reshape(2, -1).T
        outside = np.array(np.meshgrid(.80 + .20 * grid, grid)).reshape(2, -1).T
        first, second, interaction = additive_models()
        truth = additive_truth if case == "additive" else product_truth
        models = {
            "rbf": partial(rbf, lengthscale=.20, signal_sd=1.),
            "matern": partial(matern, lengthscale=.20),
            "sum": kernel_sum(first, second),
            "product": interaction,
            "sum_product": kernel_sum(first, second, partial_scale(interaction, .55)),
        }
    else:
        size = SETTINGS["series_train"]
        count = SETTINGS["series_test_per_region"]
        train = np.sort(rng.uniform(0, .94, size=size))[:, None]
        within = np.linspace(.015, .925, count)[:, None]
        outside = np.linspace(.96, 1.66, count)[:, None]
        truth, names = {
            "periodic": (periodic_truth, ("rbf", "matern", "periodic", "period_wrong",
                                         "locally_periodic", "spectral_mixture")),
            "drift": (drift_truth, ("rbf", "matern", "periodic", "period_wrong",
                                   "locally_periodic", "spectral_mixture")),
            "switching": (switching_truth, ("rbf", "matern", "change_point", "change_window", "warp", "gibbs")),
            "local_window": (window_truth, ("rbf", "matern", "change_point", "change_window", "warp", "gibbs")),
        }[case]
        models = {name: series[name] for name in names}
    observed = truth(train) + rng.normal(0, NOISE_SD, size)
    tests = {}
    for region, query in (("inside", within), ("outside", outside)):
        exact = truth(query)
        tests[region] = (query, exact, exact + rng.normal(0, NOISE_SD, len(query)))
    return train, observed, tests, truth, models


def partial_scale(kernel, coefficient):
    return lambda x, z: coefficient * kernel(x, z)


CASES = ("additive", "interaction", "periodic", "drift", "switching", "local_window")


def metrics(prediction, latent_truth, observations):
    variance = np.diag(prediction.observation_cov)
    if np.any(variance <= 0) or not np.all(np.isfinite(variance)):
        raise RuntimeError("positive finite prediction variances are required")
    sd = np.sqrt(variance)
    error = (observations - prediction.mean) / sd
    mass = SETTINGS["interval_mass"]
    z = norm.ppf((1. + mass) / 2.)
    crps = sd * (error * (2 * ndtr(error) - 1) + 2 * norm.pdf(error) - 1/np.sqrt(np.pi))
    return {
        "rmse_latent": float(np.sqrt(np.mean((latent_truth - prediction.mean)**2))),
        "nlpd_obs": float(np.mean(.5 * (np.log(2 * np.pi * variance) + error**2))),
        "crps_obs": float(np.mean(crps)),
        "coverage_obs": float(np.mean(np.abs(error) <= z)),
        "width_obs": float(np.mean(2 * z * sd)),
    }


def benchmark():
    rows = []
    for case in CASES:
        for seed in SETTINGS["seeds"]:
            train, observed, tests, _, models = make_case(case, seed)
            for name, kernel in models.items():
                for region, (query, exact, test_y) in tests.items():
                    row = {"case": case, "seed": seed, "model": name, "region": region}
                    try:
                        p = predict_gp(train, observed, query, kernel, zero, NOISE_SD**2, NOISE_SD**2)
                        row.update(status="ok", **metrics(p, exact, test_y))
                    except (ValueError, np.linalg.LinAlgError, RuntimeError) as error:
                        row.update(status="failed", error=str(error))
                    rows.append(row)
    return rows


def summarize(rows):
    lookup = {}
    for row in rows:
        key = row["case"], row["region"], row["model"]
        lookup.setdefault(key, {})[row["seed"]] = row
    summary = []
    keys = ("rmse_latent", "nlpd_obs", "crps_obs", "coverage_obs", "width_obs")
    for (case, region, model), trials in sorted(lookup.items()):
        base = lookup[case, region, "matern"]
        paired = [seed for seed, row in trials.items()
                  if row["status"] == "ok" and base[seed]["status"] == "ok"]
        good = [row for row in trials.values() if row["status"] == "ok"]
        summaries = {
            f"{key}_{stat}": float(np.quantile([row[key] for row in good], level))
            for key in keys for stat, level in (("q1", .25), ("median", .5), ("q3", .75))
        } if good else {}
        difference = [
            trials[seed]["rmse_latent"] - base[seed]["rmse_latent"] for seed in paired
        ]
        summary.append({"case": case, "region": region, "model": model,
                        "successes": len(good), "planned": len(trials),
                        "paired_n": len(paired),
                        "delta_rmse_to_matern_median": float(np.median(difference)) if paired else None,
                        **summaries})
    return summary


def component_example(seed=2026):
    x, y, _, _, _ = make_case("additive", seed)
    first, second, _ = additive_models()
    query = np.column_stack((np.linspace(0, .98, 75), np.full(75, .43)))
    means, blocks = additive_posterior(x, y, query, (first, second), NOISE_SD**2)
    total = predict_gp(x, y, query, kernel_sum(first, second), zero, NOISE_SD**2)
    return x, y, query, means, blocks, total


def rff_experiment():
    x = np.linspace(-1., 1., 100)[:, None]
    ell = .34
    target = rbf(x, x, ell, 1.)
    rows = []
    for seed in range(SETTINGS["rff_seeds"]):
        rng = np.random.default_rng(100 + seed)
        n_freqs = max(SETTINGS["rff_features_pairs"])
        frequencies = rng.normal(0., 1/(2*np.pi*ell), (n_freqs, 1))
        for count in SETTINGS["rff_features_pairs"]:
            features = rff_features(x, frequencies[:count])
            absolute = np.linalg.norm(features @ features.T - target)
            rows.append({"seed": 100 + seed, "frequencies": count,
                         "relative_frobenius_error": float(absolute / np.linalg.norm(target))})
    return rows
