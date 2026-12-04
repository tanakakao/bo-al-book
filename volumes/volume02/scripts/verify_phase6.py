"""Rebuild E05 figures, numerical tables and checks for Part V."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re

import numpy as np
from fetch_corn import SHA256
from figures import configure, save_figure
from input_experiments import (
    CFG, ROOT, corn_rows, formula_checks, high_design, high_rows, latent_rows, mixed_design,
    mixed_rows, read_csv, reduction_rows, saas_example,
)
from input_figures import (
    LABELS, composition_plot, distance_plot, latent_plot, mixed_plot,
    performance_plot, proxy_plot, saas_plot,
)


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def public_api_checks():
    import torch
    from botorch_inputs import botorch_prediction

    torch.manual_seed(862)
    report = {}
    for mode, data in (("mixed", mixed_design(610)), ("saas", high_design(610,"sparse"))):
        x, y, q = data[:3]
        if mode=="saas":
            x, q = (x+1)/2, (q+1)/2
        mean, cov, var = botorch_prediction(x,y,q[:6],.12,mode)
        assert mean.shape==(6,) and cov.shape==(6,6)
        assert np.isfinite(mean).all() and np.linalg.eigvalsh(cov)[0]>-1e-10
        np.testing.assert_allclose(var-cov.diagonal(),.12**2)
        report[mode] = {"mean_shape":list(mean.shape),"covariance_shape":list(cov.shape)}
    return report


def check_book():
    matcher = re.compile(r"^~{3}\{\.python \.p6-check\}\n(.*?)^~{3}$", re.M | re.S)
    counts = {}
    for path in sorted((ROOT/"manuscript/chapters").glob("2[2-6]-*.qmd")):
        scope = {}
        blocks = matcher.findall(path.read_text(encoding="utf-8"))
        assert blocks
        for i, block in enumerate(blocks,1):
            exec(compile(block,f"{path.name}:{i}","exec"),scope)
        counts[path.name]=len(blocks)
    assert len(counts)==5
    return counts


def summary_rows(rows):
    for case, method in sorted({(r["case"],r["method"]) for r in rows}):
        group = [r for r in rows if r["case"]==case and r["method"]==method]
        data = {"case":case,"method":method,"trials":len(group),"normal_stops":sum(r["status"]=="ok" for r in group)}
        for metric in ("rmse","nlpd","crps","coverage","width","reconstruction_rmse","time_ms"):
            values = [r.get(metric) for r in group if r.get(metric) is not None]
            if values:
                for score,key in zip(np.quantile(values,[.25,.5,.75]),("q1","median","q3")):
                    data[f"{metric}_{key}"] = float(score)
        yield data


def write_tables(rows):
    suites = {"high": (("sparse","dense"),"12次元合成の軸疎と混合方向"),
              "reduction": (("low-variance","corn-m5"),"低分散の合成信号とCorn M5"),
              "latent": (("latent",),"非線形合成の予測")}
    labels = {"sparse":"軸疎","dense":"混合方向","low-variance":"低分散信号","corn-m5":"Corn M5","latent":"合成"}
    for name,(cases,title) in suites.items():
        lines = ["| ケース | 方法 | RMSE | NLPD | CRPS | 被覆 | 幅 |","|---|---|---:|---:|---:|---:|---:|"]
        for case in cases:
            for row in rows:
                if row["case"]!=case:
                    continue
                lines.append(f"| {labels[case]} | {LABELS[row['method']]} | {row['rmse_median']:.3f} | "
                             f"{row['nlpd_median']:.3f} | {row['crps_median']:.3f} | "
                             f"{row['coverage_median']:.1%} | {row['width_median']:.3f} |")
        lines.append(f"\n: {title}。指標ごとの中央値。 {{#tbl-p6-{name}}}")
        (ROOT/f"manuscript/generated/e05-{name}.qmd").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corn",type=Path)
    parser.add_argument("--check-book", action="store_true")
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)

    directory=ROOT/"experiments"
    rows=[r for seed in CFG["seeds"] for fn in (mixed_rows,high_rows,reduction_rows) for r in fn(seed)]
    rows.extend(r for seed in CFG["latent_seeds"] for r in latent_rows(seed))
    corn_path=directory/"e05-corn.csv"
    if args.corn:
        corn=list(corn_rows(args.corn))
        write_csv(corn_path,corn)
    else:
        corn=read_csv(corn_path)
        for r in corn:
            for key in ("rmse","nlpd","crps","coverage","width","time_ms","selected_noise_sd"):
                r[key]=float(r[key])
            for key in ("seed","evaluations"):
                r[key]=int(r[key])
    rows.extend(corn)
    assert len(rows)==len({(r["case"],r["method"],r["seed"]) for r in rows})==180
    assert all(np.isfinite([r[key] for key in ("rmse","nlpd","crps","coverage","width")]).all() for r in rows)
    grid,rho,map_pred,fit=saas_example()
    fine,*_=saas_example(41)
    diff=float(np.max(abs(grid["mean"]-fine["mean"])))
    assert diff<.03 and np.isclose(grid["weights"].sum(),1)
    checks=formula_checks()
    summary=list(summary_rows(rows))
    write_csv(directory/"e05-trials.csv",rows)
    write_csv(directory/"e05-summary.csv",summary)
    write_tables(summary)
    configure()
    images=((mixed_plot(),"ch22_mixed"),(composition_plot(),"ch22_composition"),(distance_plot(),"ch23_concentration"),
            (proxy_plot(),"ch23_proxy"),
            (performance_plot(rows,("low-variance",),("full","pca","pls","random","active"),("合成",),"無次元"),"ch24_reduction"),
            (performance_plot(rows,("corn-m5",),("full","pca","pls","random"),("M5",),"水分の目盛"),"ch24_corn"),
            (saas_plot(grid,rho),"ch25_saas"),
            (performance_plot(rows,("sparse","dense"),("isotropic","ard","additive","saas-map"),
                              ("軸疎","混合方向"),"無次元"),"ch25_sparse_comparison"),
            (latent_plot(rows),"ch26_latent"))
    for figure,name in images:
        save_figure(figure,name)
    report={"environment":{"python":platform.python_version(),"platform":platform.platform(),
                **{k:version(k) for k in ("numpy","scipy","scikit-learn","torch","gpytorch","botorch","matplotlib")}},
            "trials":len(rows),"normal_stops":sum(r["status"]=="ok" for r in rows),
            "corn_sha256":SHA256,"corn_recomputed":bool(args.corn),"checks":checks,"botorch":public_api_checks(),
            "saas":{"rho_map":rho.tolist(),"map_fit":fit,"mean":grid["mean"].tolist(),"within":grid["within"].tolist(),
                    "between":grid["between"].tolist(),"map_var":map_pred.observation_cov.diagonal().tolist(),
                    "finer_grid_max_mean_delta":diff}}
    if args.check_book:
        report["book_examples"]=check_book()
    (directory/"e05-verification.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                                                 encoding="utf-8")
    print(f"E05 {report['normal_stops']}/{len(rows)} normal optimizer stops; Corn from raw file: {bool(args.corn)}")


if __name__=="__main__":
    main()
