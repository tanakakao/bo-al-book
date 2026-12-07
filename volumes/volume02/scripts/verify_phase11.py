"""Reproduce data cases E09 and fixed-pool decisions E10."""
import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import os
import platform
import re
import warnings

import numpy as np

from fetch_phase11_data import SOURCES,fetch_all
from phase11_data_cases import E09,ROOT,concrete_runs,corn_runs,load_concrete,load_spectra,load_wine,wine_runs
from phase11_decisions import (E10,al_runs,bo_runs,information,
                              joint_constraint_demo,public_posterior_demo,uncertain_input_demo)


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,keys,fields):
    for signature in sorted({tuple(r[k] for k in keys) for r in rows}):
        group=[r for r in rows if tuple(r[k] for k in keys)==signature]
        row=dict(zip(keys,signature),trials=len(group))
        for field in fields:
            data=[r[field] for r in group if r.get(field) is not None]
            if data:
                for stat,value in zip(("q1","median","q3"),np.quantile(data,[.25,.5,.75])):
                    row[f"{field}_{stat}"]=float(value)
        yield row


def write_table(name,body,caption):
    path=ROOT/f"manuscript/generated/{name}.qmd"
    path.write_text("\n".join(body)+f"\n\n: {caption} {{#tbl-{name}}}\n",encoding="utf-8")


def e09_tables(rows):
    primary=[r for r in rows if r["calibration"]=="calibrated"]
    col=["| 評価 | 方法 | RMSE | NLPD | 90%被覆 |",
         "|---|---|---:|---:|---:|"]
    modes={"new-mix":"未観測配合","late-age":"材齢57日以上"}
    for r in primary:
        if r["case"]=="concrete":
            name="Matérn GP" if r["method"]=="matern" else "Ridge"
            col.append(f"| {modes[r['mode']]} | {name} | {r['rmse_median']:.3f} | "
                       f"{r['nlpd_median']:.3f} | {r['coverage90_median']:.2f} |")
    write_table("e09-concrete",col,"UCI Concreteの6分割の中央値。RMSEはMPa。校正後の観測区間")
    col=["| 方法 | M5 RMSE | MP6 RMSE | M5被覆 | MP6被覆 |",
         "|---|---:|---:|---:|---:|"]
    for method,name in (("ridge","全波長Ridge"),("pca-ridge","PCA＋Ridge"),("pls","PLS")):
        pair=[next(r for r in primary if (r["case"],r["method"],r["domain"])==("corn",method,domain))
              for domain in ("m5","mp6")]
        col.append("| "+name+" | "+" | ".join(f"{r[k+'_median']:.3f}" for k in
                   ("rmse","coverage90") for r in pair)+" |")
    write_table("e09-corn",col,"Corn NIRの6分割。同じ保留試料で評価。モデルと区間校正はM5のみ")
    col=["| 方法 | Accuracy | RPS | Log loss | 等級MAE |",
         "|---|---:|---:|---:|---:|"]
    names={"ordinal-gp":"順序GP","ordinal-logit":"順序Logit","softmax-gp":"Softmax GP",
           "multinomial-logit":"多クラスLogit"}
    for r in primary:
        if r["case"]=="wine":
            col.append("| "+names[r["method"]]+" | "+" | ".join(
                f"{r[k+'_median']:.3f}" for k in ("accuracy","rps","logloss","ordinal_mae"))+" |")
    write_table("e09-wine",col,"UCI Wine Qualityの赤ワイン。温度校正後、6分割の中央値")


def e10_tables(bo,al):
    col=["| 事後の核・方式 | q | 単純リグレット | 推薦リグレット |",
         "|---|---:|---:|---:|"]
    for r in bo:
        if r["used"]==E10["bo_budget"]:
            col.append(f"| {r['method']} | {r['q']} | {r['best_sampled_regret_median']:.3f} | "
                       f"{r['recommendation_regret_median']:.3f} |")
    write_table("e10-bo",col,"追加6観測の時点。共通の初期4点から始めた8試行の中央値")
    primary={"binary":("二値","brier_sum","Brier"),
             "nominal":("多クラス","brier_sum","Brier"),
             "ordinal":("順序","rps","RPS"),
             "regression":("回帰","crps","CRPS"),
             "level":("レベル集合","near_error","境界近傍誤判定率")}
    col=["| 予測課題 | 取得方式 | 指標 | 追加8観測時 |","|---|---|---|---:|"]
    for r in al:
        if r["used"]==E10["al_budget"]:
            label,metric,unit=primary[r["case"]]
            col.append(f"| {label} | {r['method']} | {unit} | {r[metric+'_median']:.3f} |")
    write_table("e10-al",col,"保持した評価データで学習曲線を採点。8試行の中央値")


def check_code():
    pattern=re.compile(r"^~~~\{\.python \.p11-check\}\n(.*?)^~~~$",re.M|re.S)
    result={}
    for number in (46,47,48):
        path,=(ROOT/"manuscript/chapters").glob(f"{number}-*.qmd")
        cells=pattern.findall(path.read_text(encoding="utf-8"))
        assert cells,path
        for i,code in enumerate(cells,1):
            exec(compile(code,f"{path.name}:{i}","exec"),{})
        result[path.name]=len(cells)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--check-book",action="store_true")
    parser.add_argument("--skip-figures",action="store_true")
    args=parser.parse_args()
    if args.fetch:
        fetch_all(args.data)
    out=ROOT/"experiments"
    e09=[]; preds=[]; splits=[]
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        for seed in E09["seeds"]:
            for runner in (concrete_runs,corn_runs,wine_runs):
                for m,r,p in runner(args.data,seed):
                    e09.extend(r); preds.extend(p); splits.append(m)
            print("E09",seed,len(e09),flush=True)
    e09_warnings=[f"{w.category.__name__}: {w.message}" for w in found]
    keys=("case","mode","domain","method","calibration")
    e09_sum=list(summarize(e09,keys,("rmse","mae","nlpd","crps","coverage90","width90","accuracy",
                       "rps","logloss","ordinal_mae","top_ece","brier_sum","macro_f1")))
    assert len(e09)==168 and len(splits)==24
    for label,rows in (("trials",e09),("summary",e09_sum),("predictions",preds)):
        write_csv(out/f"e09-{label}.csv",[r for r in rows if label!="predictions" or r["case"]!="corn"])
    (out/"e09-splits.json").write_text(json.dumps(splits,indent=1)+"\n",encoding="utf-8")
    e09_tables(e09_sum)

    bo=[]; al=[]
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        for seed in E10["seeds"]:
            bo.extend(bo_runs(seed))
            for case in ("regression","binary","nominal","ordinal","level"):
                al.extend(al_runs(seed,case))
        public=public_posterior_demo()
    e10_warnings=[f"{w.category.__name__}: {w.message}" for w in found]
    assert len(bo)==208 and len(al)==936
    assert all(r["n_seen"]==E10["bo_initial"]+r["used"] for r in bo)
    assert all(r["n_seen"]==E10["al_initial"]+r["used"] for r in al)
    bo_sum=list(summarize(bo,("method","q","used"),("best_sampled_regret","recommendation_regret")))
    al_sum=list(summarize(al,("case","method","used"),("rmse","crps","coverage90","rps","cal_rps",
                           "r2","brier_sum","logloss","cal_brier_sum","top_ece","cal_top_ece",
                           "near_error","level_brier")))
    for name,rows in (("bo-trials",bo),("al-trials",al),("bo-summary",bo_sum),("al-summary",al_sum)):
        write_csv(out/f"e10-{name}.csv",rows)
    e10_tables(bo_sum,al_sum)

    x,y,g=load_concrete(args.data)
    corn,_,moisture,axis=load_spectra(args.data)
    wx,wy,wg=load_wine(args.data)
    toy=joint_constraint_demo()
    assert np.max(abs(np.array(toy["0.0"]["joint"])-toy["0.0"]["product"]))<.004
    info=information(np.array([[[.9,.1],[.5,.5]],[[.1,.9],[.5,.5]]]))[2]
    assert info[0]>.35 and info[1]==0.
    result={"environment":{"python":platform.python_version(),**{k:version(k) for k in
            ("numpy","scipy","scikit-learn","matplotlib","xlrd","torch","gpytorch","botorch")}},
            "sources":{n:dict(url=v[0],sha256=v[1]) for n,v in SOURCES.items()},
            "datasets":{"concrete":dict(rows=len(x),mix_groups=len(set(g)),unique_ages=np.unique(x[:,7]).tolist()),
                        "corn":dict(rows=len(corn),columns=len(axis),property="Moisture",
                                    target_range=[float(moisture.min()),float(moisture.max())]),
                        "wine":dict(rows=len(wx),unique_x=len(set(wg)),support=np.bincount(wy).tolist())},
            "e09_folds":len(splits),"e09_records":len(e09),"e09_prediction_rows":sum(r["case"]!="corn" for r in preds),"e09_warnings":e09_warnings,
            "e10_bo_records":len(bo),"e10_al_records":len(al),"e10_warnings":e10_warnings,
            "public_posterior":public,"constraint_demo":toy,
            "input_demo":uncertain_input_demo(),"bald_check":info.tolist()}
    if args.check_book:
        os.environ["VOLUME02_PHASE11_DATA"]=str(args.data.resolve())
        result["book_examples"]=check_code()
    if not args.skip_figures:
        from phase11_figures import make_figures
        make_figures(args.data,preds,e09_sum,bo_sum,al_sum)
    (out/"phase11-verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("Verified E09",len(e09),"rows, E10 BO",len(bo),"AL",len(al),flush=True)


if __name__=="__main__":
    main()
