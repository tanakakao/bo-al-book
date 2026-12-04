"""Regenerate E04 and execute the examples printed in Chapters 17–21."""
import argparse
import csv
import json
import re

import numpy as np

from evaluation_scores import regression_summary
from observation_uncertainty import (
    ROOT, SETTINGS, calibration, conformal_radius, gp, heteroscedastic,
    input_cases, noise_sd, robust, target,
)
from observation_figures import make_figures
from observation_review import proof_results


def e04_trials():
    cases = {name: [] for name in ("noise", "robust", "input", "calibration")}
    for seed in SETTINGS["seeds"]:
        for repeats in SETTINGS["replicates"]:
            x, values, query, obs, estimates = heteroscedastic(seed, repeats)
            for method, p in estimates.items():
                stat = regression_summary(obs, p.mean, np.sqrt(p.observation_cov.diagonal()))
                latent = np.sqrt(np.mean((p.mean - target(query))**2))
                cases["noise"].append(dict(seed=seed, repeats=repeats, method=method,
                                           latent_rmse=latent, **stat))
            full = gp(np.repeat(x, repeats), values.ravel(), query, np.repeat(noise_sd(x)**2, repeats))
            for field in ("mean", "latent_cov"):
                np.testing.assert_allclose(getattr(full, field),
                    getattr(estimates["known-variance"], field), atol=1e-10)
        for rate in SETTINGS["contamination"]:
            _, _, dirty, query, _, _, _, fit, metrics = robust(seed, rate)
            for method, mean, clean_nlpd in metrics:
                cases["robust"].append(dict(
                    seed=seed, rate=rate, method=method, contaminated=int(dirty.sum()),
                    latent_rmse=np.sqrt(np.mean((mean-target(query))**2)), clean_nlpd=clean_nlpd,
                    updates=fit.updates if method == "Student-t" else None,
                    stationarity=fit.stationarity if method == "Student-t" else None,
                ))
        for corr in (-.75, 0., .75):
            case = input_cases(seed, corr)
            assert abs(case["exact_marginal_mean"]-case["mc_marginal_mean"]) < 7*case["mc_mean_se"]
            np.testing.assert_allclose(case["latent_var"], case["conditional_latent_var"]+case["input_var"])
            np.testing.assert_allclose(case["observation_var"]-case["latent_var"], .075**2)
            assert abs(case["linear_mc_var"]/case["linear_exact_var"]-1) < .2
            cases["input"].append(dict(seed=seed, corr=corr, **case))
        cases["calibration"].extend(dict(seed=seed, **row) for row in calibration(seed))
    return cases


def conformal_check():
    scores = np.arange(1., 10.)
    assert conformal_radius(scores, .9) == 9
    assert np.isinf(conformal_radius(scores, .95))
    test = np.random.default_rng(8105).random((10000, 20))
    coverage = float((test[:, -1] <= np.sort(test[:, :-1], axis=1)[:, 17]).mean())
    assert abs(coverage-.90) < .02
    return coverage


def fixed_noise_check():
    from gpytorch_reference import botorch_fixed_reference, fixed_reference

    x, query = np.linspace(.15, .85, 8), np.linspace(.03, .97, 11)
    y = target(x)
    train_var, query_var = noise_sd(x)**2, noise_sd(query)**2
    length, signal = SETTINGS["lengthscale"], SETTINGS["signal_sd"]
    p = gp(x, y, query, train_var, query_var)
    gpy = fixed_reference(x[:, None], y, query[:, None], length, signal,
                          lambda a: a.new_zeros(len(a)), train_var, query_var)[:3]
    bot = botorch_fixed_reference(x[:, None], y, query[:, None], length, signal,
                                  0., train_var, query_var)
    fields = ("mean", "latent_cov", "observation_cov")
    result = {}
    for name, arrays in (("gpytorch", gpy), ("botorch", bot)):
        errors = {}
        for field, actual in zip(fields, arrays):
            expected = getattr(p, field)
            assert actual.shape == expected.shape
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.)
            errors[field] = float(np.abs(actual-expected).max())
        result[name] = errors
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def tables(trials):
    specs = {
        "noise": (("repeats", "method"), ("latent_rmse", "coverage90", "width90", "crps"),
                  ("反復", "方式", "潜在RMSE", "90%被覆", "幅", "CRPS"), "異分散観測。6試行の中央値"),
        "robust": (("rate", "method"), ("latent_rmse", "clean_nlpd"),
                   ("汚染率", "方式", "潜在RMSE", "正常測定NLPD"), "学習を汚染させて正常な観測を予測"),
        "input": (("corr",), ("linear_exact_var", "linear_mc_var", "conditional_latent_var",
                              "input_var", "observation_var"),
                  ("入力相関", "線形解析", "線形MC", "GP条件付き潜在", "GP入力", "GP観測"),
                  "入力相関を変えた分散。中央値は成分ごとに計算"),
        "calibration": (("domain", "method"), ("coverage", "width"),
                        ("領域", "方式", "90%被覆", "幅"), "保留観測での被覆率と幅の中央値"),
    }
    names = {"known-variance": "既知分散", "pooled": "同分散", "replicate-shrink": "局所縮小",
             "same-domain": "同一領域", "shifted": "シフト先", "Gaussian": "正規",
             "split-absolute": "絶対残差", "split-scaled": "標準化残差"}
    for name, (keys, metrics, labels, caption) in specs.items():
        rows = [r for r in trials[name] if all(k in r for k in metrics)]
        groups = sorted({tuple(row[key] for key in keys) for row in rows})
        body = ["| " + " | ".join(labels) + " |", "| " + " | ".join("---" for _ in labels) + " |"]
        for values in groups:
            selected = [r for r in rows if tuple(r[k] for k in keys) == values]
            cells = [names.get(v, str(v)) for v in values]
            cells += [f"{np.median([r[k] for r in selected]):.3f}" for k in metrics]
            body.append("| " + " | ".join(cells) + " |")
        (ROOT / "manuscript/generated" / f"e04-{name}.qmd").write_text(
            "\n".join(body) + f"\n\n: {caption} {{#tbl-e04-{name}}}\n", encoding="utf-8")


def check_book():
    counts = {}
    for number in range(17, 22):
        path, = (ROOT / "manuscript/chapters").glob(f"{number}-*.qmd")
        blocks = re.findall(r"^~~~\{\.python \.p5-check\}\n(.*?)^~~~$", path.read_text(encoding="utf-8"),
                            re.MULTILINE | re.DOTALL)
        assert blocks
        for code in blocks:
            exec(compile(code, str(path), "exec"), {})
        counts[path.name] = len(blocks)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-book", action="store_true")
    args = parser.parse_args()
    trials = e04_trials()
    for name, rows in trials.items():
        write_csv(ROOT / "experiments" / f"e04-{name}.csv", rows)
    tables(trials)
    make_figures(trials["input"], trials["calibration"])
    result = {"records": {name: len(rows) for name, rows in trials.items()},
              "exchangeable_check": conformal_check(), "fixed_noise_checks": fixed_noise_check(),
              "technical_examples": proof_results(),
              "book_examples": check_book() if args.check_book else None}
    (ROOT / "experiments/e04-verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
