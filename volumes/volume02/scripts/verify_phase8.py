"""Execute E07, numerical cross-checks, and release figures."""
import argparse
import csv
from collections import defaultdict
from importlib.metadata import version
import json
import platform
import re

import numpy as np
from scipy.special import ndtr
from scipy.stats import nbinom

from classification_experiments import ROOT, SETTINGS, class_design, class_trials, count_trials, reliability
from classification_figures import (
    CASES,NAMES,binary_curve,calibration_plot,count_plot,noise_plot,nominal_curve,ordinal_curve,posterior_contours,
)
from figures import configure,save_figure
from non_gaussian import count_terms,normal_log_interval,ordinal_probability,ordinal_terms,softmax_terms
from non_gaussian_reference import run_reference


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key,group in sorted(groups.items()):
        summary=dict(zip(keys,key))
        summary["n_seeds"]=len(group)
        for metric in metrics:
            values=[r[metric] for r in group if metric in r]
            if values:
                for tag,value in zip(("q1","median","q3"),np.quantile(values,[.25,.5,.75])):
                    summary[f"{metric}_{tag}"]=float(value)
        yield summary


def generated_tables(reference,classes,counts):
    folder=ROOT/"manuscript/generated"
    text=["| 方法 | 潜在値1の平均 | 潜在値1の分散 | 新点の陽性確率 |","|---|---:|---:|---:|"]
    names={"Quadrature":"求積参照","Laplace":"Laplace","EP":"EP","VI":"Gaussian VI","MCMC":"MCMC"}
    for row in reference:
        text.append(f"| {names[row['method']]} | {row['f1_mean']:.5f} | {row['f1_variance']:.5f} | {row['probability']:.5f} |")
    text.append("\n: 2潜在値の例における事後モーメントと新点の予測。 {#tbl-p8-reference}")
    (folder/"e07-reference.qmd").write_text("\n".join(text)+"\n",encoding="utf-8")
    for name,cases in (("binary",("binary","rare")),("nominal",("nominal",)),("ordinal",("ordinal",))):
        third="RPS" if name=="ordinal" else "Brier"
        text=["| データ | 方式 | Log loss | 校正後 | "+third+" | Macro-F1 |",
              "|---|---|---:|---:|---:|---:|"]
        for case in cases:
            for row in classes:
                if row["case"]!=case or row["calibration"]!="raw":
                    continue
                other=next(r for r in classes if (r["case"],r["method"],r["calibration"])
                           ==(case,row["method"],"temperature"))
                score=row["rps_median" if name=="ordinal" else "brier_median"]
                text.append(f"| {CASES[case]} | {NAMES[row['method']]} | {row['log_loss_median']:.3f} | "
                            f"{other['log_loss_median']:.3f} | {score:.3f} | {row['macro_f1_median']:.3f} |")
        text.append(f"\n: 合成データ12種の中央値。校正後の列はLog loss。その他は校正前。 {{#tbl-p8-{name}}}")
        (folder/f"e07-{name}.qmd").write_text("\n".join(text)+"\n",encoding="utf-8")
    text=["| 生成条件 | 方式 | NLPD | 件数平均RMSE |","|---|---|---:|---:|"]
    for r in counts:
        text.append(f"| {CASES[r['case']]} | {NAMES[r['method']]} | {r['count_nlpd_median']:.3f} | "
                    f"{r['mean_rmse_median']:.3f} |")
    text.append("\n: カウント生成12種の中央値。 {#tbl-p8-count}")
    (folder/"e07-count.qmd").write_text("\n".join(text)+"\n",encoding="utf-8")


def checks():
    y=np.array([0,3,1,2])
    f=np.array([-.3,1.4,.02,-.9])
    b=np.array([-.8,.03,.78])
    analytic=ordinal_terms(f,y,b)
    plus=ordinal_terms(f+1e-5,y,b)
    minus=ordinal_terms(f-1e-5,y,b)
    derivative=float(np.max(abs((plus[0]-minus[0])/2e-5-analytic[1])))
    curvature=float(np.max(abs((plus[1]-minus[1])/2e-5+analytic[2])))
    assert max(derivative,curvature)<1e-7
    x=np.array([-22.,-3.,0.,2.4,22.])
    p=ordinal_probability(x,np.full(len(x),.13),b)
    assert np.all(p>=0.)
    ordinal_mass=float(np.max(abs(p.sum(1)-1.)))
    assert ordinal_mass<2e-12
    latent=np.array([-.4,.5,1.])
    q=np.array([0,3,8])
    duration=np.array([1.,1.4,2.])
    observed=count_terms(latent,q,duration,2.)[0]
    mu=duration*np.exp(latent)
    expected=nbinom.logpmf(q,2.,2./(2.+mu))
    count_error=float(np.max(abs(expected-observed)))
    assert count_error<1e-12
    np.testing.assert_allclose(np.exp(normal_log_interval(np.array([-np.inf]),np.array([-.5]))),ndtr(-.5))
    return {"ordered_probability_mass_max_abs":ordinal_mass,"ordered_gradient_max_abs":derivative,
            "ordered_curvature_max_abs":curvature,"negative_binomial_logpmf_max_abs":count_error}


def api_checks():
    from gpytorch_classification import fit_variational
    output={}
    for case,classes in (("binary",None),("nominal",3)):
        x,y,_,_,q,_,_=class_design(802,case)
        p,trace,shape=fit_variational(x,y,q[:6],classes)
        assert trace[-1]<trace[0]
        output[case]={"latent_shape":list(shape),"probability_shape":list(p.shape),
                      "initial_objective":float(trace[0]),"final_objective":float(trace[-1])}
    return output


def check_book():
    pattern=re.compile(r"^~{3}\{\.python \.p8-check\}\n(.*?)^~{3}$",re.M|re.S)
    output={}
    for path in sorted((ROOT/"manuscript/chapters").glob("3[1-6]-*.qmd")):
        blocks=pattern.findall(path.read_text(encoding="utf-8"))
        assert blocks,path
        for i,block in enumerate(blocks):
            exec(compile(block,f"{path.name}:{i+1}","exec"),{})
        output[path.name]=len(blocks)
    assert len(output)==6
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-book",action="store_true")
    parser.add_argument("--check-api",action="store_true")
    args=parser.parse_args()
    reference,diagnostics,approx=run_reference()
    output=ROOT/"experiments"
    rows,bins,classwise=[],[],[]
    selected=defaultdict(lambda: ([],[]))
    for seed in SETTINGS["seeds"]:
        for result,p,y in class_trials(seed):
            rows.append(result)
            predicted=p.argmax(1)
            if (result["case"],result["method"]) in {("rare","gp-probit"),("nominal","gp-softmax")}:
                p_all,y_all=selected[result["case"],result["method"],result["calibration"]]
                p_all.append(p)
                y_all.append(y)
            ids={key:result[key] for key in ("case","seed","method","calibration")}
            for k in range(p.shape[1]):
                indicator=y==k
                baseline=p[:,k]
                score=np.mean((baseline-indicator)**2)
                classwise.append({**ids,"class":k,"support":int(indicator.sum()),"brier_class":float(score),
                                  "recall":float(np.mean(predicted[indicator]==k)) if indicator.any() else None})
            for k,n,conf,rate in reliability(p.max(1),predicted==y,SETTINGS["reliability_bins"]):
                bins.append({**ids,"bin":k,"count":n,"mean_confidence":conf,"observed_accuracy":rate})
    counts=[r for seed in SETTINGS["seeds"] for r in count_trials(seed)]
    assert len(rows)==384 and len(counts)==48
    assert len({(r["case"],r["seed"],r["method"],r["calibration"]) for r in rows})==len(rows)
    assert all(np.isfinite([r["log_loss"],r["brier"],r["ece"]]).all() for r in rows)
    cls=list(summarize(rows,("case","method","calibration"),
                       ("log_loss","brier","accuracy","macro_f1","ece","rps","ordinal_mae","true_probability_rmse")))
    cnt=list(summarize(counts,("case","method"),("count_nlpd","mean_rmse","mean_observation_variance")))
    for name,data in (("class-trials",rows),("class-summary",cls),("count-trials",counts),("count-summary",cnt),
                      ("reference",reference),("reliability",bins),("classwise",classwise)):
        write_csv(output/f"e07-{name}.csv",data)
    generated_tables(reference,cls,cnt)
    configure()
    pooled={k:(np.vstack(a),np.concatenate(b)) for k,(a,b) in selected.items()}
    for fig,name in ((posterior_contours(approx,diagnostics["quadrature_log_evidence"]),"ch31_approx"),
                     (binary_curve(),"ch32_binary"),(nominal_curve(),"ch33_softmax"),(ordinal_curve(),"ch34_ordinal"),
                     (count_plot(),"ch35_counts"),(calibration_plot(pooled),"ch36_reliability"),(noise_plot(),"ch36_noise")):
        save_figure(fig,name)
    verify={"environment":{"python":platform.python_version(),
                           **{k:version(k) for k in ("numpy","scipy","scikit-learn","matplotlib","torch","gpytorch")}},
            "classification_records":len(rows),"count_records":len(counts),
            "classwise_records":len(classwise),"reliability_records":len(bins),
            "numeric":checks(),"reference":diagnostics}
    if args.check_api:
        verify["public_api"]=api_checks()
    if args.check_book:
        verify["examples"]=check_book()
    (output/"e07-verification.json").write_text(json.dumps(verify,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(f"E07 {len(rows)} classification/ordinal records and {len(counts)} count records")


if __name__=="__main__":
    main()
