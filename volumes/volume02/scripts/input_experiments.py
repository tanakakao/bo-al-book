"""E05 paired trials for structured inputs."""
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize_scalar

from fetch_corn import load_corn
from gp_basics import predict_gp, rbf
from structured_inputs import (
    axis_kernel, distance_components, fit_inverse_scales, gaussian_scores,
    ilr, inverse_ilr, log_evidence, mixed_covariance, reduction, saas_grid,
    standardized_gp,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "experiments/e05-settings.json").read_text(encoding="utf-8"))


def zero(x):
    return np.zeros(len(x))


def result(case, method, seed, values, success=True, calls=0, elapsed=None):
    return {"case": case, "method": method, "seed": seed, **values,
            "status": "ok" if success else "finite-stop", "evaluations": calls,
            "time_ms": None if elapsed is None else 1000 * elapsed}


def mixed_design(seed):
    rng = np.random.default_rng(seed)

    def design(n):
        real = rng.uniform(0, 1, n)
        count = rng.integers(0, 5, n) / 4
        level = rng.integers(0, 3, n)
        shift = np.array([-.7, .5, .15])[level]
        phase = np.array([0., .6, 1.6])[level]
        return np.stack((real, count, level), axis=1), shift + np.sin(2*np.pi*real + phase) + .35*count

    x, truth = design(CFG["mixed_train"])
    q, latent = design(CFG["mixed_test"])
    return x, truth + rng.normal(0, .12, len(x)), q, latent, latent + rng.normal(0, .12, len(q))


def mixed_predictions(data):
    x, y, q, _, _ = data
    mapping = np.array([2, 0, 1])

    def remap(values):
        marked = values.copy()
        marked[:, 2] = mapping[marked[:, 2].astype(int)]
        return marked

    def numeric(a, b):
        return rbf(a, b, np.array([.27, .5, 1.]), 1.25)

    outcome = {}
    for name, kernel, train, test in (
        ("mixed", mixed_covariance, x, q), ("mixed-relabel", mixed_covariance, remap(x), remap(q)),
        ("integer-code", numeric, x, q), ("integer-relabel", numeric, remap(x), remap(q)),
    ):
        outcome[name] = predict_gp(train, y, test, kernel, zero, .12**2, .12**2)
    return outcome


def mixed_rows(seed):
    data = mixed_design(seed)
    for name, pred in mixed_predictions(data).items():
        yield result("mixed", name, seed, gaussian_scores(pred.mean, pred.observation_cov.diagonal(), *data[-2:]))


def high_design(seed, kind):
    rng = np.random.default_rng(seed)
    n, test, d = CFG["high_train"], CFG["high_test"], CFG["high_dimension"]
    x, q = rng.uniform(-1, 1, (n, d)), rng.uniform(-1, 1, (test, d))
    if kind == "sparse":
        def truth(a):
            return np.sin(2.3 * a[:, 0]) + .35 * np.cos(2.8 * a[:, 3])
    elif kind == "dense":
        w = np.array([1, -1] * (d // 2)) / np.sqrt(d)

        def truth(a):
            return np.sin(2.7*(a @ w)) + .23*np.sum(a**2, axis=1)/np.sqrt(d)
    else:
        raise ValueError(kind)
    y = truth(x) + rng.normal(0, .12, n)
    f = truth(q)
    return x, y, q, f, f + rng.normal(0, .12, test)


def high_rows(seed):
    for case in ("sparse", "dense"):
        x, y, q, f, obs = high_design(seed, case)
        for method in ("isotropic", "ard", "additive", "saas-map"):
            start = perf_counter()
            mean, var, rho, fit = standardized_gp(x, y, q, .12, method)
            scores = gaussian_scores(mean, var, f, obs)
            scores["rho_mass_axes_1_4"] = float(rho[[0, 3]].sum() / rho.sum())
            scores["lower_bound_axes"] = int(np.sum(rho < .000011))
            yield result(case, method, seed, scores, fit["success"], fit["evaluations"], perf_counter()-start)


def proxy_example():
    rng = np.random.default_rng(278)
    u = rng.uniform(-1., 1., 32)
    x = np.column_stack((u, u))
    q = np.column_stack((np.linspace(-1, 1, 41), np.zeros(41)))
    kernels = [axis_kernel(np.asarray(rhos)) for rhos in ((8., .02), (.02, 8.))]
    pred = [predict_gp(x, np.sin(2*u), q, kernel, zero, .08**2, .08**2) for kernel in kernels]
    return x, q, kernels, pred


def reduction_design(seed):
    rng = np.random.default_rng(seed)
    dimension = 32
    basis, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    amplitudes = np.array([2., 1.2, .55, .32] + [.20] * 27 + [.105])

    def draw(n):
        hidden = rng.normal(size=(n, dimension))
        x = (hidden * amplitudes) @ basis.T
        target = .80*hidden[:, -1] + .33*np.sin(hidden[:, 1])
        gradients = (.80/amplitudes[-1])*np.broadcast_to(basis[:, -1], x.shape)
        gradients = gradients + (.33*np.cos(hidden[:, 1])/amplitudes[1])[:, None]*basis[:, 1]
        return x, target, gradients

    x, f, grad = draw(CFG["reduction_train"])
    q, truth, _ = draw(CFG["reduction_test"])
    return x, f + rng.normal(0, .14, len(x)), q, truth, truth + rng.normal(0, .14, len(q)), grad


def projection_scale(train, query):
    center = train.mean(axis=0)
    train, query = train - center, query - center
    scale = np.sqrt(np.mean(np.sum(train**2, axis=1)))
    if scale <= 0:
        raise ValueError("projection has no training spread")
    return train/scale, query/scale


def reduction_rows(seed):
    x, y, q, f, obs, grad = reduction_design(seed)
    for method in ("full", "pca", "pls", "random", "active"):
        start = perf_counter()
        fit = reduction(method, x, y, CFG["reduction_rank"], seed, grad)
        z, zq = projection_scale(fit.transform(x), fit.transform(q))
        mean, var, _, details = standardized_gp(z, y, zq, .14, "isotropic")
        yield result("low-variance", method, seed, gaussian_scores(mean, var, f, obs),
                     details["success"], details["evaluations"], perf_counter()-start)


def corn_rows(path):
    x, y = load_corn(path)
    for seed in CFG["seeds"]:
        perm = np.random.default_rng(seed).permutation(len(x))
        train, test = perm[:CFG["corn_train"]], perm[CFG["corn_train"]:]
        for method in ("full", "pca", "pls", "random"):
            start = perf_counter()
            reduction_fit = reduction(method, x[train], y[train], CFG["corn_components"], seed)
            z, zq = projection_scale(reduction_fit.transform(x[train]), reduction_fit.transform(x[test]))
            shift, scale = y[train].mean(), y[train].std()
            target = (y[train] - shift) / scale
            distances = distance_components(z, z).sum(axis=2, keepdims=True)
            searches = []
            for noise in (.025, .06, .12, .25, .5, .9):
                fit = minimize_scalar(lambda a: -log_evidence(np.array([a]), distances, target, noise**2)[0],
                                      bounds=(-6., 8.), method="bounded")
                searches.append((fit.fun, fit.x, noise, fit.nfev, fit.success))
            _, log_rho, noise, _, success = min(searches)
            pred = predict_gp(z, target, zq, axis_kernel(np.exp(log_rho)), zero, noise**2, noise**2)
            mean, var = shift + scale*pred.mean, scale**2*pred.observation_cov.diagonal()
            scores = gaussian_scores(mean, var, y[test], y[test])
            scores["selected_noise_sd"] = float(noise*scale)
            yield result("corn-m5", method, seed, scores, success, sum(r[3] for r in searches), perf_counter()-start)


def latent_design(seed):
    rng = np.random.default_rng(seed)

    def create(n):
        t, s = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
        x = np.stack((t, 1.2*(t**2-.33), np.sin(np.pi*t), .14*s, .03*rng.normal(size=n)), axis=1)
        return x, np.sin(2.4*s)

    x, f = create(110)
    q, target = create(140)
    return x, f + rng.normal(0, .10, len(f)), q, target, target + rng.normal(0, .10, len(target))


def latent_rows(seed):
    from latent_inputs import decode_means, fit_encoder

    x, y, q, f, obs = latent_design(seed)
    center = x.mean(axis=0)
    for method in ("full", "ae", "vae"):
        start = perf_counter()
        if method == "full":
            train, test = x, q
            reconstruction = None
        else:
            model, history = fit_encoder(x-center, seed, stochastic=method == "vae")
            assert np.isfinite(history).all()
            train, _, _ = decode_means(model, x-center)
            test, reconstructed, _ = decode_means(model, q-center)
            reconstruction = float(np.sqrt(np.mean((q-center-reconstructed)**2)))
        z, zq = projection_scale(train, test)
        mean, var, _, fit = standardized_gp(z, y, zq, .10, "ard" if method == "full" else "isotropic")
        scores = gaussian_scores(mean, var, f, obs)
        scores["reconstruction_rmse"] = reconstruction
        yield result("latent", method, seed, scores, fit["success"], fit["evaluations"], perf_counter()-start)


def saas_example(axis_count=29):
    rng = np.random.default_rng(313)
    x = rng.uniform(-1, 1, (11, 2))
    y = np.sin(2*x[:, 0]) + rng.normal(0, .16, len(x))
    q = np.array([[-.5, .75], [.35, -.45], [.85, .90]])
    grid = saas_grid(x, y, q, .16**2, axis_count)
    rho, fit = fit_inverse_scales(x, y, .16**2, mode="saas-map", tau=.1)
    pred = predict_gp(x, y, q, axis_kernel(rho), zero, .16**2, .16**2)
    return grid, rho, pred, fit


def formula_checks():
    x, _, _, _, _ = mixed_design(610)
    gram_min = np.linalg.eigvalsh(mixed_covariance(x, x))[0]
    assert gram_min > -1e-10
    data = mixed_predictions(mixed_design(610))
    np.testing.assert_array_equal(data["mixed"].mean, data["mixed-relabel"].mean)
    np.testing.assert_array_equal(data["mixed"].latent_cov, data["mixed-relabel"].latent_cov)
    product = np.array([[.11, .16, .73], [.2, .6, .2]])
    roundtrip = float(np.max(np.abs(product - inverse_ilr(ilr(product)))))
    clr = np.log(product) - np.log(product).mean(axis=1, keepdims=True)
    geometry = abs(np.linalg.norm(np.diff(ilr(product), axis=0)) - np.linalg.norm(np.diff(clr, axis=0)))
    assert roundtrip < 2e-15 and geometry < 2e-15
    x, y, _, _, _ = high_design(610, "sparse")
    distances = distance_components(x, x)
    point = np.linspace(-2., .3, x.shape[1])
    _, grad = log_evidence(point, distances, y, .12**2)
    steps = 1e-5*np.eye(len(point))
    fd = np.array([(log_evidence(point + delta, distances, y, .12**2)[0]
                    - log_evidence(point - delta, distances, y, .12**2)[0])/2e-5 for delta in steps])
    np.testing.assert_allclose(grad, fd, atol=2e-7)
    x, _, kernels, models = proxy_example()
    np.testing.assert_array_equal(kernels[0](x, x), kernels[1](x, x))
    delta = float(np.max(abs(models[0].mean - models[1].mean)))
    assert delta > .9
    return {"mixed_gram_min_eigenvalue": float(gram_min), "relabel_max_difference": 0.,
            "ilr_roundtrip_max_abs": roundtrip, "ilr_geometry_diff": float(geometry),
            "ard_gradient_max_abs": float(np.max(abs(grad-fd))), "proxy_prediction_max_abs": delta}


def read_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
