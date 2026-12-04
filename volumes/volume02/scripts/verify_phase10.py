"""Generate Part IX results, fold manifests, and source tables."""
import argparse
import csv
from importlib.metadata import version
import json
import platform
import re

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from sklearn.metrics import brier_score_loss, log_loss

from evaluation_experiments import (DESIGNS,LABELS,REGRESSION,ROOT,SETTINGS,class_run,
                                    interval_examples,jitter_examples,model_selection,reg_run)
from evaluation_scores import classification_summary, gaussian_crps, regression_summary


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, by, measures):
    signatures=sorted({tuple(row[k] for k in by) for row in rows})
    output=[]
    for signature in signatures:
        subset=[r for r in rows if tuple(r[k] for k in by)==signature]
        row=dict(zip(by,signature),units=len(subset))
        for metric in measures:
            data=[r[metric] for r in subset if r.get(metric) is not None]
            if data:
                for name,value in zip(("q1","median","q3"),np.quantile(data,[.25,.5,.75])):
                    row[metric+"_"+name]=float(value)
        output.append(row)
    return output


def tables(regression,classes,jitter):
    folder=ROOT/"manuscript/generated"
    r=["| 分割 | 方式 | RMSE | NLPD 前／後 | 90%被覆 前／後 |",
       "|---|---|---:|---:|---:|"]
    for mode in DESIGNS:
        for model in REGRESSION:
            a,b=[next(x for x in regression if (x["mode"],x["method"],x["calibration"])==(mode,model,status))
                 for status in ("raw","scaled")]
            r.append(f"| {LABELS[mode]} | {LABELS[model]} | {a['rmse_median']:.3f} | "
                     f"{a['nlpd_median']:.3f}／{b['nlpd_median']:.3f} | "
                     f"{a['coverage90_median']:.2f}／{b['coverage90_median']:.2f} |")
    r.append("\n: 同じ評価foldを共有する方式の比較。24外側foldの中央値。 {#tbl-p10-lots}")
    (folder/"eval10-lots.qmd").write_text("\n".join(r)+"\n",encoding="utf-8")

    j=["| Jitter | 分解 | 2ノルム条件数 |","|---:|---|---:|"]
    for row in jitter:
        j.append(f"| {row['jitter']:.0e} | {'成功' if row['cholesky_ok'] else '失敗'} | {row['cond2']:.2e} |")
    j.append("\n: 重複入力を含む無雑音のGramによる診断。 {#tbl-p10-jitter}")
    (folder/"eval10-jitter.qmd").write_text("\n".join(j)+"\n",encoding="utf-8")

    methods=(("rare","gp-probit","二値GP"),("rare","forest","二値森林"),
             ("nominal","gp-softmax","多クラスGP"),("nominal","forest","多クラス森林"),
             ("ordinal","gp-ordinal","順序GP"),("ordinal","ordinal-logit","順序Logit"))
    cls=["| 方式 | Log loss 前／後 | Top-ECE 前／後 | 主指標（校正前） |",
         "|---|---:|---:|---:|"]
    for case,method,label in methods:
        raw,cal=[next(r for r in classes if (r["case"],r["method"],r["calibration"])==(case,method,s))
                 for s in ("raw","temperature")]
        key,metric=({"rare":("positive_ap","陽性AP"),"nominal":("macro_f1","Macro F1"),
                     "ordinal":("rps","RPS")}[case])
        cls.append(f"| {label} | {raw['logloss_median']:.3f}／{cal['logloss_median']:.3f} | "
                   f"{raw['top_ece_median']:.3f}／{cal['top_ece_median']:.3f} | {metric} {raw[key+'_median']:.3f} |")
    cls.append("\n: E07の6乱数種を共通条件で再実行。校正は温度調整。 {#tbl-p10-class}")
    (folder/"eval10-class.qmd").write_text("\n".join(cls)+"\n",encoding="utf-8")


def numeric_checks():
    y=.6
    integral=lambda a:(norm.cdf(a,loc=.1,scale=.8)-(a>=y))**2
    known=quad(integral,-np.inf,y)[0]+quad(integral,y,np.inf)[0]
    crps=gaussian_crps(y,.1,.8)
    np.testing.assert_allclose(crps,known,atol=1e-10)
    labels=np.array([0,1,0,1])
    p=np.array([.15,.8,.55,.6])
    predicted=np.column_stack((1-p,p))
    scored=classification_summary(labels,predicted)
    np.testing.assert_allclose(scored["brier_sum"],2*brier_score_loss(labels,p))
    np.testing.assert_allclose(scored["logloss"],log_loss(labels,predicted))
    reference=classification_summary(np.array([0,0,0]),np.tile([.9,.1],(3,1)))
    assert reference["ranking_classes"]==0 and reference["ap"] is None
    y=np.array([0,0])
    p=np.array([[0,1,0,0],[0,0,0,1]])
    rps=classification_summary(y,p,ordered=True)["rps"]
    np.testing.assert_allclose(rps,2/3)
    scales=[regression_summary(data,mean,sd) for data,examples in (interval_examples(),)
            for _,mean,sd in examples]
    assert scales[0]["rmse"]==scales[1]["rmse"]==scales[2]["rmse"]
    assert scales[0]["coverage90"]<scales[1]["coverage90"]<scales[2]["coverage90"]
    assert scales[1]["nlpd"]<min(scales[0]["nlpd"],scales[2]["nlpd"])
    return {"crps_error":float(abs(known-crps)),
            "brier_sklearn_error":float(abs(scored["brier_sum"]-2*brier_score_loss(labels,[.15,.8,.55,.6]))),
            "ordinal_test_rps":rps,
            "pit_experiment":[{k:float(v) for k,v in r.items()} for r in scales]}


def verify_book():
    pattern=re.compile(r"^~~~\{\.python \.p10-check\}\n(.*?)^~~~$",re.M|re.S)
    counts={}
    for n in range(41,46):
        path,=(ROOT/"manuscript/chapters").glob(f"{n}-*.qmd")
        snippets=pattern.findall(path.read_text(encoding="utf-8"))
        assert snippets,path
        for idx,source in enumerate(snippets,1):
            exec(compile(source,f"{path.name}:{idx}","exec"),{})
        counts[path.name]=len(snippets)
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-book",action="store_true")
    parser.add_argument("--skip-figures",action="store_true")
    args=parser.parse_args()
    out=ROOT/"experiments"
    reg=[]; point=[]; folds=[]
    for mode in DESIGNS:
        for seed in SETTINGS["regression_seeds"]:
            for manifest,rows,prediction in reg_run(seed,mode):
                folds.append(manifest); reg.extend(rows); point.extend(prediction)
    assert len(folds)==72 and len(reg)==432
    for state in ("raw","scaled"):
        trial=[r for r in reg if r["calibration"]==state]
        assert all(r["budget"]==9 for r in trial)
    cls=[]; class_plot={}
    for case in ("rare","nominal","ordinal"):
        for seed in SETTINGS["classification_seeds"]:
            for row,truth,prob in class_run(seed,case):
                cls.append(row)
                if case=="rare" and seed==801 and row["method"]=="gp-probit":
                    class_plot[row["calibration"]]=(truth,prob)
    assert len(cls)==144 and set(class_plot)=={"raw","temperature"}
    reg_sum=aggregate(reg,("mode","method","calibration"),
                      ("rmse","mae","r2","nlpd","crps","coverage90","width90","select_ms","fit_predict_ms","cal_scale"))
    cls_sum=aggregate(cls,("case","method","calibration"),
                      ("accuracy","macro_f1","logloss","brier_sum","top_ece","positive_ece","positive_auc",
                       "roc_auc","ap","positive_ap","rps","test_cost_cal","test_cost_half","test_cost_bayes"))
    median_diff=[]
    for mode in DESIGNS:
        keys=[(r["seed"],r["fold"]) for r in reg if r["mode"]==mode and r["method"]=="rbf" and r["calibration"]=="raw"]
        for seed,fold in keys:
            rr=[r for r in reg if (r["mode"],r["seed"],r["fold"],r["calibration"])==(mode,seed,fold,"raw")]
            a=next(r for r in rr if r["method"]=="rbf")
            b=next(r for r in rr if r["method"]=="lot-gp")
            median_diff.append({"mode":mode,"seed":seed,"fold":fold,"lot_minus_rbf_rmse":b["rmse"]-a["rmse"]})
    jitter=jitter_examples()
    assert any(not r["cholesky_ok"] for r in jitter) and all(r["cholesky_ok"] for r in jitter[1:])
    for fname,rows in (("regression",reg),("regression-summary",reg_sum),("predictions",point),
                       ("classification",cls),("classification-summary",cls_sum),("paired",median_diff),("jitter",jitter)):
        write_csv(out/f"eval10-{fname}.csv",rows)
    (out/"eval10-folds.json").write_text(json.dumps(folds,indent=1)+"\n",encoding="utf-8")
    candidates,final=model_selection(reg)
    assert len(candidates)==9 and len(final)==12
    write_csv(out/"eval10-selection.csv",candidates)
    write_csv(out/"eval10-confirmation.csv",final)
    tables(reg_sum,cls_sum,jitter)
    check=numeric_checks()
    if not args.skip_figures:
        from evaluation_figures import make_figures
        make_figures(median_diff,class_plot)
    result={"environment":{"python":platform.python_version(),**{p:version(p) for p in
            ("numpy","scipy","scikit-learn","matplotlib")}},
            "folds":len(folds),"regression_rows":len(reg),"observation_rows":len(point),
            "classification_rows":len(cls),"paired_rows":len(median_diff),
            "selection_rows":len(candidates),"confirmation_rows":len(final),
            "regression_warning_fits":sum(bool(r["warnings_count"]) for r in reg if r["calibration"]=="raw"),
            "synthetic_jitter_failures":sum(not r["cholesky_ok"] for r in jitter),"checks":check}
    if args.check_book:
        result["book_examples"]=verify_book()
    (out/"eval10-verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Verified",len(folds),"folds,",len(reg),"regression rows,",len(cls),"classification rows.")


if __name__=="__main__":
    main()
