"""Rebuild Part III graphics, numerical comparisons, and printed Python examples."""

import argparse
import csv
from importlib.metadata import version
import json
import platform
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from figures import configure, save_figure
from inference import mcmc_example, optimization_example
from inference_experiments import (
    ROOT, SETTINGS, RbfCovariance, benchmark_sparse, check_inference, check_sparse,
    run_predictor, sparse_design, structured_example, summarize_sparse,
)
from inference_figures import (
    lanczos_figure, mcmc_figure, optimization_figure, scaling_figure,
    sparse_figure, structured_figure, svgp_figure, vi_figure,
)
from sparse_gp import fit_sparse


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_printed_code():
    matcher = re.compile(r"^\x60{3}\{\.python \.p4-check\}\n(.*?)^\x60{3}$", re.M | re.S)
    results = {}
    for path in sorted((ROOT / "manuscript/chapters").glob("*.qmd")):
        if not 12 <= int(path.name.split("-")[0]) <= 16:
            continue
        blocks = matcher.findall(path.read_text(encoding="utf-8"))
        scope = {}
        for position, block in enumerate(blocks, 1):
            exec(compile(block, f"{path.name}:{position}", "exec"), scope)
        results[path.name] = len(blocks)
    assert len(results) == 5 and all(results.values())
    return results


def memory_worker(method):
    def peak_rss_mib():
        if sys.platform.startswith("linux"):
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024
            raise RuntimeError("VmHWM is unavailable")
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    before = peak_rss_mib()
    data = sparse_design(max(SETTINGS["train_sizes"]), SETTINGS["seeds"][0])
    count = 48 if method == "vfe" else 0
    result = run_predictor(data, method, count)
    assert np.isfinite(result[0]).all()
    return {"method": method, "n": len(data[0]), "m": count,
            "baseline_peak_rss_mib": before, "peak_rss_mib": peak_rss_mib()}


def benchmark_memory():
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        return []
    return [json.loads(subprocess.check_output(
        [sys.executable, __file__, "--memory-worker", method], text=True, timeout=60
    )) for method in ("exact", "vfe")]


def svgp_comparison():
    import torch
    from svgp_example import train_svgp

    torch.set_num_threads(1)
    data = sparse_design(120, 2040)
    x, y, query = data[:3]
    inducing = np.linspace(0., 1., 18)[:, None]
    variational = train_svgp(x, y, inducing, query)
    kernel = RbfCovariance(.075, 1.)
    collapsed = fit_sparse(x, y, inducing, kernel, .01, jitter=1e-7)
    mean, variance, _ = collapsed.predict(query)
    comparison = {"mean": mean, "elbo_per_observation": collapsed.log_objective / len(x)}
    history = variational["elbo_per_observation"]
    absolute = variational["mean"] - mean
    checks = {"epoch_trace": history.tolist(), "collapsed_per_observation": comparison["elbo_per_observation"],
              "rmse_mean_vs_collapsed": float(np.sqrt(np.mean(absolute**2))),
              "mean_abs_latent_var_vs_collapsed": float(np.mean(abs(variational["latent_var"] - variance)))}
    assert history[-1, 1] > history[0, 1]
    assert abs(checks["collapsed_per_observation"] - history[-1, 1]) < 2.0
    return data, variational, comparison, checks


def write_tables(optimization, sparse):
    generated = ROOT / "manuscript/generated"
    rows = ["| 初期値 | 方法 | 目的・勾配の評価回数 | 終点の負対数周辺尤度 |",
            "|---:|---|---:|---:|"]
    for result in optimization:
        rows.append(f"| {result['start']} | {result['method']} | {result['calls']} | {result['final_loss']:.4f} |")
    rows.append("\n: 同じ合成材料6点、対数座標、境界での学習。 {#tbl-p4-optimization}")
    (generated / "e03-optimization.qmd").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = ["| モデル | $m$ | 潜在RMSE | 厳密GPとの平均RMSE | 被覆率 | 時間 [ms] |",
            "|---|---:|---:|---:|---:|---:|"]
    for result in sparse:
        if result["n"] != max(SETTINGS["train_sizes"]):
            continue
        label = "厳密GP" if result["method"] == "exact" else result["method"].upper()
        if result["success"]:
            rows.append(f"| {label} | {result['m']} | {result['rmse_latent_median']:.3f} | "
                        f"{result['rmse_mean_vs_exact_median']:.2e} | {result['coverage_95_median']:.1%} | "
                        f"{result['wall_ms_median']:.2f} |")
        else:
            rows.append(f"| {label} | {result['m']} | 失敗 | — | — | — |")
    rows.append("\n: 学習1,536件。共通の3シード、時間は各3回計測の中央値をシード間で集計。 {#tbl-p4-sparse}")
    (generated / "e03-sparse.qmd").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-book", action="store_true")
    parser.add_argument("--memory-worker", choices=("exact", "vfe"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.memory_worker:
        print(json.dumps(memory_worker(args.memory_worker)))
        return

    memory = benchmark_memory()
    checks = check_inference()
    sparse_checks = check_sparse()
    structured = structured_example()
    optimization = optimization_example()
    grid, weights, chains, mcmc = mcmc_example()
    trial_rows = benchmark_sparse()
    summary = summarize_sparse(trial_rows)
    svgp_data, svgp, optimum, svgp_stats = svgp_comparison()

    output = ROOT / "experiments"
    write_csv(output / "e03-sparse-trials.csv", trial_rows)
    write_csv(output / "e03-sparse-summary.csv", summary)
    write_csv(output / "e03-mcmc-chains.csv",
              [{"draw": i + 1, **{f"chain_{j + 1}": value for j, value in enumerate(values)}}
               for i, values in enumerate(chains.T)])
    write_tables(optimization, summary)
    configure()
    for artist, stem in (
        (optimization_figure(optimization), "ch12_optimization"),
        (mcmc_figure(grid, weights, chains), "ch13_mcmc"),
        (vi_figure(), "ch14_mean_field"),
        (sparse_figure(), "ch15_sparse_prediction"),
        (svgp_figure(svgp_data, svgp, optimum), "ch15_svgp"),
        (scaling_figure(summary), "ch15_scaling"),
        (structured_figure(structured), "ch16_structure"),
        (lanczos_figure(structured), "ch16_lanczos"),
    ):
        save_figure(artist, stem)

    results = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{p: version(p) for p in ("numpy", "scipy", "torch", "gpytorch", "matplotlib")}},
        "settings": SETTINGS, "optimization": optimization, "mcmc": mcmc,
        "inference_checks": checks, "sparse_checks": sparse_checks, "structured": structured,
        "sparse_trials": len(trial_rows), "sparse_successes": sum(r["status"] == "ok" for r in trial_rows),
        "process_memory": memory, "svgp": svgp_stats,
    }
    if args.check_book:
        results["book_examples"] = check_printed_code()
    (output / "e03-validation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")
    print(f"E03: {results['sparse_successes']}/{len(trial_rows)} sparse trials")


if __name__ == "__main__":
    main()
