"""Rebuild Part II figures, run E02 and verify all printed Python examples."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re

import numpy as np

from check_kernels import checks
from figures import BLUE, ORANGE, GREEN, configure, save_figure
from kernel_experiments import ROOT, SETTINGS, benchmark, rff_experiment, summarize
from kernel_figures import (
    alias_rff_figure, base_figure, gram_figure, local_figure, prediction_figure,
    spectrum_figure, structure_figure,
)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_manuscript():
    matcher = re.compile(r"^\x60{3}\{\.python \.p3-check\}\n(.*?)^\x60{3}$", re.M | re.S)
    results = {}
    for path in sorted((ROOT / "manuscript/chapters").glob("*.qmd")):
        number = int(path.name.split("-")[0])
        if not 7 <= number <= 11:
            continue
        blocks = matcher.findall(path.read_text(encoding="utf-8"))
        namespace = {}
        for position, block in enumerate(blocks, 1):
            exec(compile(block, f"{path.name}:{position}", "exec"), namespace)
        results[path.name] = len(blocks)
    assert len(results) == 5 and all(results.values())
    return results


RENDER_TABLES = {
    "e02-structure": [("additive", "inside", m) for m in ("matern", "sum", "product", "sum_product")]
                   + [("interaction", "inside", m) for m in ("matern", "sum", "product", "sum_product")],
    "e02-period": [("periodic", "outside", m) for m in ("matern", "periodic", "period_wrong", "spectral_mixture")]
                + [("drift", "outside", m) for m in ("matern", "periodic", "locally_periodic", "spectral_mixture")],
    "e02-local": [("switching", "inside", m) for m in ("matern", "change_point", "change_window", "warp", "gibbs")]
               + [("local_window", "inside", m) for m in ("matern", "change_point", "change_window", "warp", "gibbs")],
}


def write_tables(summary):
    labels = {"additive": "加法", "interaction": "交互作用", "periodic": "周期一定", "drift": "周期変化",
              "switching": "変化点", "local_window": "変化区間", "matern": "Matérn", "sum": "和",
              "product": "積", "sum_product": "和＋積", "periodic_kernel": "周期", "period_wrong": "周期ずれ",
              "spectral_mixture": "スペクトル混合", "locally_periodic": "局所周期",
              "change_point": "変化点", "change_window": "変化区間", "warp": "入力変換", "gibbs": "Gibbs"}
    lookup = {(row["case"], row["region"], row["model"]): row for row in summary}
    for file, keys in RENDER_TABLES.items():
        rows = ["| 生成条件 | モデル | RMSE | NLPD | CRPS | 被覆率 | 幅 |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for key in keys:
            row = lookup[key]
            case, _, model = key
            parts = (
                f"{row['rmse_latent_median']:.3f}",
                f"{row['nlpd_obs_median']:.3f}",
                f"{row['crps_obs_median']:.3f}",
                f"{row['coverage_obs_median']:.1%}",
                f"{row['width_obs_median']:.3f}",
            ) if row["successes"] else ("失敗",)*5
            rows.append("| "+" | ".join((labels[case], labels["periodic_kernel" if model=="periodic" else model], *parts))+" |")
        description = ("領域内" if keys[0][1]=="inside" else "外挿域") + "の20シードの中央値。"
        rows.append(f"\n: {description}全設定と四分位範囲は実験結果に収録。 {{#tbl-{file}}}")
        (ROOT / f"manuscript/generated/{file}.qmd").write_text("\n".join(rows)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-book", action="store_true")
    args = parser.parse_args()
    validation = checks()
    rows = benchmark()
    summary = summarize(rows)
    features = rff_experiment()
    output = ROOT / "experiments"
    write_rows(output / "e02-trials.csv", rows)
    write_rows(output / "e02-summary.csv", summary)
    write_rows(output / "e02-rff.csv", features)
    write_tables(summary)
    configure()
    spectral_models = (("periodic",BLUE,"-","周期固定"),("spectral_mixture",ORANGE,"--","スペクトル混合"),
                       ("matern",GREEN,"-.","Matérn"))
    local_models = (("change_point",BLUE,"-","変化点"),("change_window",ORANGE,"--","変化区間"),
                    ("matern",GREEN,"-.","Matérn"))
    for artist, name in (
        (gram_figure(),"ch07_gram"), (base_figure(),"ch08_basics"),
        (structure_figure(),"ch09_components"), (spectrum_figure(),"ch10_spectrum"),
        (alias_rff_figure(features),"ch10_alias_rff"),
        (prediction_figure(("periodic","drift"),spectral_models,("周期一定","周期変化")),"ch10_forecast"),
        (local_figure(),"ch11_location"),
        (prediction_figure(("switching","local_window"),local_models,("変化点のある信号","変化区間のある信号")),"ch11_forecast"),
    ):
        save_figure(artist,name)
    validation.update(
        environment={"python":platform.python_version(), "platform":platform.platform(),
                     **{package:version(package) for package in ("numpy","scipy","matplotlib")}},
        total_trials=len(rows), successes=sum(row["status"]=="ok" for row in rows))
    if args.check_book:
        validation["book_examples"]=check_manuscript()
    (output/"e02-validation.json").write_text(json.dumps(validation,ensure_ascii=False,indent=2,allow_nan=False)+"\n",
                                             encoding="utf-8")
    print(f"E02 {validation['successes']}/{len(rows)} 区間別評価")


if __name__ == "__main__":
    main()
