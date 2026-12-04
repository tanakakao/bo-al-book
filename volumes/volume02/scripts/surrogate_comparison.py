"""E08 paired comparisons and scoring of predictive mixtures."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.special import logsumexp, ndtr
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor

from deep_surrogates import GaussianComponents, fit_deep_gp, fit_feature_gp
from neural_priors import bayesian_linear, gram_posterior, relu_kernels

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT/"experiments/e08-settings.json").read_text(encoding="utf-8"))
METHODS = ("rbf-gp","fixed-feature-gp","dkl","deep-gp","nngp","bayes-linear",
           "forest","extra-trees","boost-quantile")
CASES = {"warp":"変形周期","threshold":"段差"}
ZONES = {"in_range":"範囲内","outside":"範囲外"}
NAMES = dict(zip(METHODS, ("RBF GP","固定特徴GP","DKL","Deep GP","NNGP","Bayes線形",
                           "RF","Extra Trees","分位Boosting")))


@dataclass
class Data:
    train: np.ndarray
    y: np.ndarray
    calibration: np.ndarray
    calibration_y: np.ndarray
    in_range: np.ndarray
    outside: np.ndarray
    observed: np.ndarray
    latent: np.ndarray
    noise_sd: float


def signal(x, case):
    a,b = x.T
    if case == "warp":
        phase = a+.15*np.tanh(11*(a-.57))+.17*(b-.5)
        return np.sin(2*np.pi*phase)+.22*np.cos(2*np.pi*b)
    if case == "threshold":
        return .6*np.sin(2*np.pi*a)+.30*b+.95*(a+.27*b>.71)
    raise ValueError(case)


def design(seed, case, size):
    rng = np.random.default_rng(seed)
    largest = max(SETTINGS["train_n"])
    train = rng.random((largest,2))
    sigma = SETTINGS["noise_sd"]
    noisy = signal(train,case)+sigma*rng.standard_normal(largest)
    cal = rng.random((SETTINGS["calibration_n"],2))
    cal_y = signal(cal,case)+sigma*rng.standard_normal(len(cal))
    inside = rng.random((SETTINGS["test_n"],2))
    outside = rng.random((SETTINGS["test_n"],2))
    outside[:,0] = 1.+.35*outside[:,0]
    latent = signal(np.vstack((inside,outside)),case)
    hold = latent+sigma*rng.standard_normal(len(latent))
    return Data(train[:size],noisy[:size],cal,cal_y,inside,outside,hold,latent,sigma)


def forest_estimator(method, seed, bootstrap=True):
    if method == "forest":
        return RandomForestRegressor(n_estimators=100,min_samples_leaf=3,
                                     random_state=seed,n_jobs=1,bootstrap=bootstrap)
    if method == "extra-trees":
        return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=3,random_state=seed,n_jobs=1)
    raise ValueError(method)


def empirical_leaf_weights(model, train, query):
    if model.bootstrap:
        raise ValueError("original-row leaf weights require bootstrap=False")
    original = model.apply(train)
    same = model.apply(query)[:,None,:] == original[None,:,:]
    return (same/same.sum(axis=1,keepdims=True)).mean(axis=2)


def residual_distribution(model, calibration, y, query):
    residual = y-model.predict(calibration)
    bandwidth = max(.01,1.06*np.std(residual,ddof=1)*len(residual)**(-.2))
    location = model.predict(query)[None,:]+residual[:,None]
    return GaussianComponents(location,np.full_like(location,bandwidth**2))


def boost_quantiles(x, y, query, seed):
    outputs = []
    for level in (.05,.5,.95):
        model = GradientBoostingRegressor(loss="quantile",alpha=level,random_state=seed,
                                          n_estimators=130,max_depth=2,min_samples_leaf=4)
        outputs.append(model.fit(x,y).predict(query))
    raw = np.stack(outputs,axis=1)
    crossed = np.any(np.diff(raw,axis=1)<0.,axis=1)
    return np.sort(raw,axis=1), crossed


def conformal_expansion(quantiles,y,alpha=.10):
    scores = np.maximum(quantiles[:,0]-y,y-quantiles[:,-1])
    rank = int(np.ceil((len(y)+1)*(1.-alpha)))
    if rank > len(y):
        return np.inf
    return max(0.,float(np.partition(scores,rank-1)[rank-1]))


def mixture_quantile(pred, level):
    mean, sd = pred.means, np.sqrt(pred.variances)
    low = (mean-12*sd).min(0)
    high = (mean+12*sd).max(0)
    for _ in range(45):
        midpoint = .5*(low+high)
        smaller = ndtr((midpoint-mean)/sd).mean(0)<level
        low = np.where(smaller,midpoint,low)
        high = np.where(smaller,high,midpoint)
    return .5*(low+high)


def mixture_nlpd(pred, y):
    log_p = -.5*(np.log(2*np.pi*pred.variances)+(y-pred.means)**2/pred.variances)
    return float(np.mean(np.log(len(pred.means))-logsumexp(log_p,axis=0)))


def absolute_normal(mean, sd):
    z = mean/sd
    return sd*np.sqrt(2/np.pi)*np.exp(-.5*z*z)+mean*(2*ndtr(z)-1.)


def mixture_crps(pred, y):
    first = absolute_normal(pred.means-y,np.sqrt(pred.variances)).mean(0)
    second = np.zeros_like(first)
    for mean,var in zip(pred.means,pred.variances):
        second += absolute_normal(mean-pred.means,np.sqrt(var+pred.variances)).mean(0)
    return float(np.mean(first-.5*second/len(pred.means)))


def scores(pred, observed, lower, upper, center, latent):
    row = {"rmse_center":float(np.sqrt(np.mean((center-latent)**2))),
           "mae_observed":float(np.mean(abs(center-observed))),
           "coverage90":float(np.mean((lower<=observed)&(observed<=upper))),
           "width90":float(np.mean(upper-lower))}
    if pred is not None:
        row.update(nlpd=mixture_nlpd(pred,observed),crps=mixture_crps(pred,observed))
    return row


def experiment_model(data, query, method, seed):
    x,y,sigma = data.train,data.y,data.noise_sd
    start = perf_counter()
    if method in ("rbf-gp","fixed-feature-gp","dkl","deep-gp"):
        if method == "deep-gp":
            pred,trace,_,fit_time,pred_time = fit_deep_gp(
                x,y,query,sigma,SETTINGS["deep_steps"],seed,
                SETTINGS["inducing_n"],SETTINGS["prediction_draws"])
        else:
            pred,trace,_,fit_time,pred_time = fit_feature_gp(
                x,y,query,sigma,method,SETTINGS["dense_steps"],seed)
        diagnostics = dict(objective_start=trace[0],objective_end=trace[-1],
                           fit_ms=1000*fit_time,predict_ms=1000*pred_time)
    elif method == "boost-quantile":
        query_with_cal = np.vstack((data.calibration,query))
        quantiles,crossed = boost_quantiles(x,y,query_with_cal,seed)
        cal_n = len(data.calibration)
        expand = conformal_expansion(quantiles[:cal_n],data.calibration_y)
        lo,center,hi = quantiles[cal_n:].T
        return None,center,lo-expand,hi+expand,dict(fit_predict_ms=1000*(perf_counter()-start),
            quantile_crossing_fraction=float(crossed[cal_n:].mean()),conformal_expansion=expand,
            raw_lower=lo,raw_upper=hi)
    elif method in ("nngp","bayes-linear"):
        if method == "nngp":
            x,q = 2*x-1,2*query-1
            center = y.mean()
            train_gram = relu_kernels(x,x,2)[0]
            cross = relu_kernels(x,q,2)[0]
            diag = relu_kernels(q,q,2)[0].diagonal()
            mean,var = gram_posterior(train_gram,cross,diag,y-center,sigma)
            mean += center
        else:
            mean,var,_,_ = bayesian_linear(x,y,query,sigma)
        pred = GaussianComponents(mean[None,:],var[None,:])
        diagnostics = dict(fit_predict_ms=1000*(perf_counter()-start))
    else:
        estimator = forest_estimator(method,seed).fit(x,y)
        fit_time = perf_counter()-start
        start = perf_counter()
        pred = residual_distribution(estimator,data.calibration,data.calibration_y,query)
        diagnostics = dict(fit_ms=1000*fit_time,predict_ms=1000*(perf_counter()-start))
    return pred,pred.mean,mixture_quantile(pred,.05),mixture_quantile(pred,.95),diagnostics


def compare_split(seed,case,size,methods=METHODS):
    data = design(seed,case,size)
    query = np.vstack((data.in_range,data.outside))
    n = len(data.in_range)
    rows = []
    for method in methods:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prediction,center,lo,hi,details = experiment_model(data,query,method,seed)
        raw_lower = details.pop("raw_lower",None)
        raw_upper = details.pop("raw_upper",None)
        for zone,idx in (("in_range",slice(0,n)),("outside",slice(n,None))):
            pred = None if prediction is None else GaussianComponents(
                prediction.means[:,idx],prediction.variances[:,idx])
            observed = data.observed[idx]
            result = scores(pred,observed,lo[idx],hi[idx],center[idx],data.latent[idx])
            if raw_lower is not None:
                result["raw_coverage90"] = float(np.mean((raw_lower[idx]<=observed)&(observed<=raw_upper[idx])))
            rows.append(dict(seed=seed,case=case,n=size,method=method,zone=zone,**result,
                warning_count=len(caught),warnings=" | ".join(sorted({str(w.message) for w in caught})),**details))
    return rows
