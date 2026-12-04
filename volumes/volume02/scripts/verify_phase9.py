"""Execute E08 and verify numerical identities, notebook helpers, and printed code."""
import argparse
import csv
from importlib.metadata import version
import json
import platform
import re

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm
import torch

from deep_surrogates import GaussianComponents, as_tensor, deep_prediction, fit_deep_gp, fit_feature_gp
from neural_priors import (bayesian_linear, finite_ntk_samples, gram_posterior, linear_features,
                           relu_kernels, relu_prior_samples)
from surrogate_comparison import (CASES, METHODS, NAMES, ROOT, SETTINGS, ZONES, compare_split, design,
                                  mixture_crps, mixture_nlpd, mixture_quantile, scores)


def tabulate(target,rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with target.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    keys = ("case","n","method","zone")
    fields = ("rmse_center","mae_observed","coverage90","width90","nlpd","crps",
              "fit_ms","predict_ms","fit_predict_ms","raw_coverage90","conformal_expansion")
    for signature in sorted({tuple(r[k] for k in keys) for r in rows}):
        subset = [r for r in rows if tuple(r[k] for k in keys)==signature]
        row = dict(zip(keys,signature),seeds=len(subset))
        for metric in fields:
            values = [r[metric] for r in subset if metric in r]
            if values:
                for suffix,value in zip(("q1","median","q3"),np.quantile(values,[.25,.5,.75])):
                    row[f"{metric}_{suffix}"] = float(value)
        yield row


def tabulate_book(summary,case,n):
    rows = ["| 方式 | RMSE 内／外 | NLPD 内／外 | 被覆 内／外 | 幅 内／外 |",
            "|---|---:|---:|---:|---:|"]
    for model in METHODS:
        pair = [next(r for r in summary if (r["case"],r["n"],r["method"],r["zone"]) == (case,n,model,z))
                for z in ZONES]
        data = []
        for field in ("rmse_center","nlpd","coverage90","width90"):
            key = field+"_median"
            data.append("／".join(f"{r[key]:.2f}" for r in pair) if key in pair[0] else "—")
        rows.append("| "+" | ".join([NAMES[model],*data])+" |")
    rows.append(f"\n: {CASES[case]}・学習{n}件。6乱数種の中央値。90%区間は将来観測が対象。 {{#tbl-p9-{case}}}")
    (ROOT/f"manuscript/generated/e08-{case}.qmd").write_text("\n".join(rows)+"\n",encoding="utf-8")


def check_numerical():
    g = GaussianComponents(np.array([[.7]]), np.array([[.64]]))
    np.testing.assert_allclose(mixture_quantile(g,.95), norm.ppf(.95,loc=.7,scale=.8))
    np.testing.assert_allclose(mixture_nlpd(g,np.array([.8])), -norm.logpdf(.8,loc=.7,scale=.8))
    mixture = GaussianComponents(np.array([[-1.],[1.]]),np.array([[.20],[.20]]))
    def integral(z):
        cdf = ndtr((z-mixture.means[:,0])/np.sqrt(mixture.variances[:,0])).mean()
        return (cdf-(z>=.6))**2
    truth = quad(integral,-np.inf,.6)[0]+quad(integral,.6,np.inf)[0]
    score = mixture_crps(mixture,np.array([.6]))
    np.testing.assert_allclose(mixture.variance,[1.20])
    np.testing.assert_allclose(score,truth,atol=1e-10)
    x = np.array([[.6,-.75],[-.4,.8],[.5,.4],[-.5,-.3]])
    covariance,tangent = relu_kernels(x,x,depth=1)
    np.testing.assert_allclose(covariance.diagonal(),.05+(x*x).sum(1)/2)
    cov_mc = np.cov(relu_prior_samples(x,72,10000,900),rowvar=False)
    ntk_mc = finite_ntk_samples(x,72,700,312)
    np.testing.assert_allclose(cov_mc,covariance,atol=.045)
    np.testing.assert_allclose(ntk_mc,tangent,atol=.045)
    assert all(np.linalg.eigvalsh(m).min()>-1e-10 for m in relu_kernels(x,x,4))
    data = design(901,"warp",24)
    q = data.in_range[:11]
    m,v,_,_ = bayesian_linear(data.train,data.y,q,data.noise_sd)
    a,b = linear_features(data.train),linear_features(q)
    rm,rv = gram_posterior(a@a.T,a@b.T,(b*b).sum(1),data.y,data.noise_sd)
    np.testing.assert_allclose(m,rm,atol=5e-9)
    np.testing.assert_allclose(v,rv,atol=5e-9)
    _,_,dkl,*_ = fit_feature_gp(data.train,data.y,q,.12,"dkl",100,901)
    with torch.no_grad():
        t = as_tensor(data.train)
        eigen = np.linalg.eigvalsh(dkl.kernel(t,t).numpy()).min()
    assert eigen>-1e-10
    return {"crps_quadrature_abs":abs(truth-score),
            "nngp_covariance_max_abs":float(abs(cov_mc-covariance).max()),
            "ntk_max_abs":float(abs(ntk_mc-tangent).max()),
            "blr_mean_max_abs":float(abs(m-rm).max()),
            "blr_variance_max_abs":float(abs(v-rv).max()),
            "dkl_min_eigenvalue":float(eigen)}


def sensitivity():
    data = design(902,"warp",24)
    q = data.in_range
    sensitivity_rows = []
    mc = {}
    for method in ("dkl","deep-gp"):
        for budget in SETTINGS["sensitivity_budgets"]:
            for seed in SETTINGS["sensitivity_seeds"]:
                if method=="dkl":
                    pred,trace,_,elapsed,_ = fit_feature_gp(data.train,data.y,q,.12,method,budget,seed)
                else:
                    pred,trace,model,elapsed,_ = fit_deep_gp(data.train,data.y,q,.12,budget,seed)
                    if budget==115 and seed==1011:
                        ref = deep_prediction(model,q[:9],768,470)
                        for count in (12,48,192,768):
                            p = deep_prediction(model,q[:9],count,470)
                            mc[str(count)] = dict(shape=list(p.means.shape),
                                mean_abs=float(abs(p.mean-ref.mean).max()),
                                variance_abs=float(abs(p.variance-ref.variance).max()))
                lo,hi = mixture_quantile(pred,.05),mixture_quantile(pred,.95)
                result = scores(pred,data.observed[:len(q)],lo,hi,pred.mean,data.latent[:len(q)])
                sensitivity_rows.append(dict(method=method,budget=budget,seed=seed,initial=trace[0],
                                             last=trace[-1],fit_ms=1000*elapsed,**result))
    return sensitivity_rows,mc


def check_book():
    marker = re.compile(r"^~~~\{\.python \.p9-check\}\n(.*?)^~~~$",re.M|re.S)
    output = {}
    for number in range(37,41):
        path, = (ROOT/"manuscript/chapters").glob(f"{number}-*.qmd")
        code = marker.findall(path.read_text(encoding="utf-8"))
        assert code,path
        for i,block in enumerate(code,1):
            exec(compile(block,f"{path.name}:{i}","exec"),{})
        output[path.name] = len(code)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-book",action="store_true")
    parser.add_argument("--skip-figures",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    check = check_numerical()
    e = ROOT/"experiments"
    rows = []
    for size in SETTINGS["train_n"]:
        for case in CASES:
            for seed in SETTINGS["seeds"]:
                rows.extend(compare_split(seed,case,size))
            print(f"{case} n={size}: {len(rows)} records",flush=True)
    assert len(rows)==432
    assert all(np.isfinite([r["rmse_center"],r["mae_observed"],r["coverage90"],r["width90"]]).all() for r in rows)
    assert sum("nlpd" in r and np.isfinite([r["nlpd"],r["crps"]]).all() for r in rows)==384
    assert len({(r["case"],r["n"],r["seed"],r["zone"],r["method"]) for r in rows})==432
    summary = list(summarize(rows))
    variants,mc = sensitivity()
    for name,values in (("trials",rows),("summary",summary),("sensitivity",variants)):
        tabulate(e/f"e08-{name}.csv",values)
    tabulate_book(summary,"warp",24)
    tabulate_book(summary,"threshold",80)
    result = dict(environment={"python":platform.python_version(),**{key:version(key) for key in
                  ("numpy","scipy","torch","gpytorch","scikit-learn","matplotlib")}},
                  comparison_records=len(rows),sensitivity_records=len(variants),
                  warning_trials=sum(bool(r["warning_count"]) for r in rows if r["zone"]=="in_range"),
                  numerical_checks=check,deep_mc_checks=mc)
    if args.check_book:
        result["book_examples"] = check_book()
    if not args.skip_figures:
        from advanced_figures import make_figures
        make_figures(rows)
    (e/"e08-verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"Verified {len(rows)} E08 records and {len(variants)} sensitivity records.")


if __name__=="__main__":
    main()
