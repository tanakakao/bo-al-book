"""Rebuild E06 and check all displayed Python snippets."""
import argparse
from collections import defaultdict
import csv
from importlib.metadata import version
import json
import platform
import re

import numpy as np

from figures import configure, save_figure
from multioutput_experiments import (
    ROOT, SETTINGS, fidelity_design, fidelity_trials, pathwise_check, spectra, spectra_trials,
    structured_checks, task_design, task_trials,
)
from multioutput_figures import CASES, LABELS, fidelity_plot, lmc_plot, score_plot, spectra_plot, task_plot


def csv_write(path, rows):
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    grouping=defaultdict(list)
    for r in rows:
        grouping[r["case"],r["scope"],r["model"]].append(r)
    for (case,scope,model),group in sorted(grouping.items()):
        summary={"case":case,"scope":scope,"model":model,"trials":len(group)}
        for key in ("rmse","nlpd","crps","coverage","width","rho_fit"):
            values=[r[key] for r in group if r.get(key) is not None]
            if values:
                lo,median,hi=np.quantile(values,[.25,.50,.75])
                summary.update({f"{key}_q1":float(lo),f"{key}_median":float(median),f"{key}_q3":float(hi)})
        yield summary


def make_tables(summary):
    suites={"transfer":(("icm","mismatch"),"対象タスクの保留予測（12試行の中央値）。","対象"),
            "spectra":(("spectra-full","spectra-random","spectra-band"),"合成スペクトルの保留予測（12試行の中央値）。","全波長"),
            "fidelity":(("linked","disconnected"),"高忠実度に対する保留予測（12試行の中央値）。","高忠実度")}
    for name,(cases,note,scope) in suites.items():
        table=["| 生成条件 | モデル | RMSE | NLPD | CRPS | 被覆率 | 区間幅 |",
               "|---|---|---:|---:|---:|---:|---:|"]
        for case in cases:
            for row in summary:
                if (case,scope)!=(row["case"],row["scope"]):
                    continue
                table.append(f"| {CASES[case]} | {LABELS[row['model']]} | {row['rmse_median']:.3f} | "
                             f"{row['nlpd_median']:.3f} | {row['crps_median']:.3f} | "
                             f"{row['coverage_median']:.1%} | {row['width_median']:.3f} |")
        table.append(f"\n: {note} {{#tbl-p7-{name}}}")
        (ROOT/f"manuscript/generated/e06-{name}.qmd").write_text("\n".join(table)+"\n",encoding="utf-8")


def check_book():
    pattern=re.compile(r"^~{3}\{\.python \.p7-check\}\n(.*?)^~{3}$",re.M|re.S)
    counts={}
    for path in sorted((ROOT/"manuscript/chapters").glob("*.qmd")):
        if not 27<=int(path.name.split("-")[0])<=30:
            continue
        blocks=pattern.findall(path.read_text(encoding="utf-8"))
        assert blocks,path
        for index,code in enumerate(blocks,1):
            exec(compile(code,f"{path.name}:{index}","exec"),{})
        counts[path.name]=len(blocks)
    assert len(counts)==4
    return counts


def check_public_api():
    import torch
    from botorch_multioutput import long_example, aligned_example, masked_example, fidelity_example

    torch.manual_seed(721)
    torch.set_num_threads(1)
    results={}
    data=((long_example,task_design(621,"icm")[0],(3,2)),
          (aligned_example,spectra(621,7,8),(2,8)),
          (masked_example,spectra(621,8,10),(2,10)),
          (fidelity_example,fidelity_design(621,"linked"),(3,1)))
    for method,source,shape in data:
        mean,var,samples,*other=method(source)
        assert mean.shape==var.shape==shape and samples.shape==(4,*shape), (method.__name__,mean.shape,samples.shape)
        assert torch.isfinite(samples).all() and torch.isfinite(mean).all() and (var>=0).all()
        results[method.__name__]={"mean_shape":list(mean.shape),"sample_shape":list(samples.shape)}
        if other:
            assert other[0]<1e-4
            results[method.__name__]["cg_mean_max_abs"]=other[0]
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-book",action="store_true")
    parser.add_argument("--check-api",action="store_true")
    args=parser.parse_args()
    output=ROOT/"experiments"
    rows=[r for seed in SETTINGS["seeds"] for experiment in (task_trials,fidelity_trials,spectra_trials)
          for r in experiment(seed)]
    assert len(rows)==len({(r["case"],r["scope"],r["model"],r["seed"]) for r in rows})==288
    assert all(np.isfinite([r[k] for k in ("rmse","nlpd","crps","coverage","width")]).all() for r in rows)
    summary=list(summarize(rows))
    structures=structured_checks()
    pathwise=pathwise_check()
    csv_write(output/"e06-trials.csv",rows)
    csv_write(output/"e06-summary.csv",summary)
    csv_write(output/"e06-structure.csv",structures)
    make_tables(summary)
    configure()
    figures=((lmc_plot(),"ch27_lmc"),(task_plot(),"ch28_task_curves"),
             (score_plot(rows,("icm","mismatch"),("independent","separable","lmc"),"対象"),"ch28_transfer"),
             (spectra_plot(),"ch29_spectra"),
             (score_plot(rows,("spectra-full","spectra-random","spectra-band"),("independent","grid"),"全波長"),"ch29_coverage"),
             (fidelity_plot(),"ch30_fidelity"),
             (score_plot(rows,("linked","disconnected"),("high-only","ar-fixed","ar-learned","anchored-input"),"高忠実度"),"ch30_scoring"))
    for fig,name in figures:
        save_figure(fig,name)
    report={"environment":{"python":platform.python_version(), "platform":platform.platform(),
          **{n:version(n) for n in ("numpy","scipy","matplotlib")}},
          "prediction_rows":len(rows),"structured":structures,"pathwise":pathwise}
    if args.check_book:
        report["examples"]=check_book()
    if args.check_api:
        report["api"]=check_public_api()
        report["environment"].update({n:version(n) for n in ("botorch","gpytorch","torch")})
    (output/"e06-verification.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n",
                                               encoding="utf-8")
    print(f"E06 {len(rows)} prediction records, {len(structures)} masked comparisons")


if __name__=="__main__":
    main()
