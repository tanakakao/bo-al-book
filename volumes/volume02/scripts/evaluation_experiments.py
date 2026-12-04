"""Nested, paired evaluation with separate held-out calibration."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
from scipy.linalg import cholesky
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from classification_experiments import class_design, fit_temperature, model_probabilities, temperature
from evaluation_scores import (choose_threshold, classification_summary, decision_cost,
                               regression_summary, regression_values)
from gp_basics import predict_gp, rbf

ROOT=Path(__file__).resolve().parents[1]
SETTINGS=json.loads((ROOT/"experiments/eval10-settings.json").read_text(encoding="utf-8"))
DESIGNS=("row","lot","time")
REGRESSION=("ridge","rbf","lot-gp")
LABELS={"row":"行ランダム","lot":"未観測ロット","time":"将来ロット",
        "ridge":"Ridge","rbf":"RBF GP","lot-gp":"ロットGP",
        "raw":"無校正","scaled":"分散校正","temperature":"温度校正"}


@dataclass
class Lots:
    features: np.ndarray
    target: np.ndarray
    group: np.ndarray


@dataclass
class Fold:
    fit: np.ndarray
    calibration: np.ndarray
    test: np.ndarray


def lot_data(seed):
    rng=np.random.default_rng(seed)
    groups,rep=SETTINGS["lots"],SETTINGS["replicates"]
    lot=np.repeat(np.arange(groups),rep)
    condition=rng.uniform(-1.,1.,size=(groups,2))
    x=condition[lot]+rng.normal(0,.18,size=(len(lot),2))
    common=rng.normal(0,.60,groups)
    drift=.055*np.maximum(lot-15,0)
    y=.8*np.sin(2*x[:,0])+.45*x[:,1]+common[lot]+drift
    y+=rng.normal(0,SETTINGS["gaussian_noise_sd"],len(lot))
    return Lots(x,y,lot)


def fold_indices(group,mode,seed,folds):
    ids=np.arange(len(group))
    unique=np.unique(group)
    if mode=="row":
        yield from KFold(folds,shuffle=True,random_state=seed).split(ids)
    elif mode=="lot":
        for a,b in KFold(folds,shuffle=True,random_state=seed).split(unique):
            yield ids[np.isin(group,unique[a])],ids[np.isin(group,unique[b])]
    elif mode=="time":
        blocks=np.array_split(unique,folds+2)
        for i in range(folds):
            # Earlier groups fit, the immediately preceding group is a gap.
            earlier=np.concatenate(blocks[:i+2])[:-1]
            yield ids[np.isin(group,earlier)],ids[np.isin(group,blocks[i+2])]
    else:
        raise ValueError(mode)


def outer_folds(group,mode,seed):
    for fold,(train,test) in enumerate(fold_indices(group,mode,seed,SETTINGS["outer_folds"]),1):
        rng=np.random.default_rng(seed*10+fold)
        if mode=="row":
            order=rng.permutation(train)
            cal_n=round(len(order)*.25)
            fit,cal=order[cal_n:],order[:cal_n]
        else:
            unique=np.unique(group[train])
            order=unique if mode=="time" else rng.permutation(unique)
            n=max(2,round(len(order)*.25))
            cal_mask=np.isin(group[train],order[-n:])
            fit,cal=train[~cal_mask],train[cal_mask]
        yield Fold(np.sort(fit),np.sort(cal),test)


def check_fold(group,fold,mode):
    assert not set(fold.fit)&set(fold.calibration)
    assert not set(fold.fit)&set(fold.test)
    assert not set(fold.calibration)&set(fold.test)
    if mode!="row":
        assert not set(group[fold.fit])&set(group[fold.test])
        assert not set(group[fold.fit])&set(group[fold.calibration])
        assert not set(group[fold.calibration])&set(group[fold.test])
    if mode=="time":
        assert group[fold.fit].max()<group[fold.calibration].min()
        assert group[fold.calibration].max()+1<group[fold.test].min()


def fit_predict(data,train,query,method,param):
    x=data.features
    scale=StandardScaler().fit(x[train])
    a,b=scale.transform(x[train]),scale.transform(x[query])
    y=data.target[train]
    sd=SETTINGS["gaussian_noise_sd"]
    if method=="ridge":
        model=Ridge(alpha=param).fit(a,y)
        s=max(sd,np.sqrt(np.mean((y-model.predict(a))**2)))
        return model.predict(b),np.full(len(query),s)
    x_with_lot=np.column_stack((a,data.group[train]))
    q_with_lot=np.column_stack((b,data.group[query]))
    amplitude=max(sd,float(y.std()))
    centre=float(y.mean())
    relative=SETTINGS["lot_relative_sd"] if method=="lot-gp" else 0.

    def kernel(left,right):
        smooth=rbf(left[:,:-1],right[:,:-1],param,amplitude)
        same=left[:,-1,None]==right[None,:,-1]
        return smooth+(relative*amplitude)**2*same

    result=predict_gp(x_with_lot,y,q_with_lot,kernel,lambda z: np.full(len(z),centre),
                      sd**2,sd**2,jitter=1e-9)
    variance=result.observation_cov.diagonal()
    assert np.all(variance>0)
    return result.mean,np.sqrt(variance)


def select_parameter(data,fit,mode,seed,method):
    search=SETTINGS["ridge_alphas"] if method=="ridge" else SETTINGS["gp_lengths"]
    folds=list(fold_indices(data.group[fit],mode,seed,SETTINGS["inner_folds"]))
    losses=[]
    for value in search:
        errors=[]
        for aa,bb in folds:
            a,b=fit[aa],fit[bb]
            m,_=fit_predict(data,a,b,method,value)
            errors.extend((data.target[b]-m)**2)
        losses.append(float(np.sqrt(np.mean(errors))))
    index=int(np.argmin(losses))
    return search[index],losses[index],len(search)*len(folds)


def reg_run(seed,mode,methods=REGRESSION):
    data=lot_data(seed)
    for i,fold in enumerate(outer_folds(data.group,mode,seed),1):
        check_fold(data.group,fold,mode)
        manifest=dict(seed=seed,mode=mode,fold=i,fit=fold.fit.tolist(),calibration=fold.calibration.tolist(),
                      test=fold.test.tolist())
        metrics=[]
        predictions=[]
        for method in methods:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                tick=perf_counter()
                parameter,inner_loss,budget=select_parameter(data,fold.fit,mode,seed,method)
                select_ms=(perf_counter()-tick)*1000
                tick=perf_counter()
                idx=np.r_[fold.calibration,fold.test]
                mean,sd=fit_predict(data,fold.fit,idx,method,parameter)
                fit_predict_ms=(perf_counter()-tick)*1000
                m=len(fold.calibration)
                # Refit SD only, with the predicted mean fixed and positive SD guarded.
                residual=(data.target[fold.calibration]-mean[:m])/sd[:m]
                ratio=float(np.clip(np.sqrt(np.mean(residual**2)),*SETTINGS["sd_calibration_bounds"]))
            unseen=~np.isin(data.group[fold.test],data.group[fold.fit])
            for state,scale in (("raw",1.),("scaled",ratio)):
                obs=data.target[fold.test]
                pred=mean[m:]
                sigma=sd[m:]*scale
                row=dict(seed=seed,mode=mode,fold=i,method=method,calibration=state,
                         fit_n=len(fold.fit),cal_n=m,test_n=len(fold.test),unseen=int(unseen.sum()),
                         parameter=parameter,inner_rmse=inner_loss,budget=budget,cal_scale=scale,
                         select_ms=select_ms,fit_predict_ms=fit_predict_ms,
                         gram_bytes=8*len(fold.fit)**2 if method!="ridge" else 0,
                         warnings_count=len(caught))
                metrics.append(row|regression_summary(obs,pred,sigma))
                values=regression_values(obs,pred,sigma)
                for j,idx in enumerate(fold.test):
                    predictions.append(dict(seed=seed,mode=mode,fold=i,method=method,calibration=state,
                            row=int(idx),lot=int(data.group[idx]),unseen=int(unseen[j]),y=obs[j],
                            mean=pred[j],sd=sigma[j],pit=values["pit"][j],covered=int(values["covered"][j])))
        yield manifest,metrics,predictions


def class_run(seed,case):
    x,y,cal,ycal,test,truth,_=class_design(seed,case)
    query=np.vstack((cal,test))
    # The shared design and base models come from E07.
    for method,p,iterations,seconds in model_probabilities(case,x,y,query,seed):
        t=fit_temperature(p[:len(cal)],ycal)
        for state,scale in (("raw",1.),("temperature",t)):
            prob=temperature(p,scale)
            test_prob=prob[len(cal):]
            metrics=classification_summary(truth,test_prob,case=="ordinal")
            row=dict(seed=seed,case=case,method=method,calibration=state,temperature=scale,
                     train_n=len(y),cal_n=len(ycal),test_n=len(truth),iterations=iterations,
                     fit_predict_ms=seconds*1000,**metrics)
            if case=="rare":
                fp,fn=SETTINGS["false_positive_cost"],SETTINGS["false_negative_cost"]
                threshold=choose_threshold(ycal,prob[:len(cal),1],np.linspace(.025,.975,39),fp,fn)
                bayes=fp/(fp+fn)
                row.update(cal_threshold=threshold,test_cost_cal=decision_cost(truth,test_prob[:,1],threshold,fp,fn),
                           test_cost_half=decision_cost(truth,test_prob[:,1],.5,fp,fn),
                           test_cost_bayes=decision_cost(truth,test_prob[:,1],bayes,fp,fn))
            yield row,truth,test_prob


def interval_examples():
    rng=np.random.default_rng(4145)
    y=rng.normal(0.,1.,1600)
    return y,[(f"{scale:g}",np.zeros_like(y),np.full(len(y),scale)) for scale in (.5,1.,2.)]


def lengthscale_examples():
    x=np.array([0.,.14,.36,.51,.72,1.])[:,None]
    query=np.linspace(-.16,1.20,260)[:,None]
    latent=lambda z: np.sin(2*np.pi*z[:,0])
    y=latent(x)+np.array([.03,-.08,.035,-.03,.06,-.02])
    result=[]
    for ell in (.018,.20,5.):
        p=predict_gp(x,y,query,lambda a,b:rbf(a,b,ell,1.),lambda z:np.zeros(len(z)),.08**2,.08**2)
        result.append((ell,p.mean,np.sqrt(p.observation_cov.diagonal())))
    return x,y,query,latent(query),result


def jitter_examples():
    x=np.array([0.,.3,.3,.8,1.])[:,None]
    gram=rbf(x,x,.24,1.)
    # An exactly duplicated row and column force algebraic singularity.
    rows=[]
    for jitter in (0.,1e-12,1e-8,1e-4):
        cov=gram+jitter*np.eye(len(x))
        try:
            lower=cholesky(cov,lower=True)
            ok=True
            equation_error=float(abs(lower@lower.T-cov).max())
        except np.linalg.LinAlgError:
            ok=False
            equation_error=None
        rows.append({"jitter":jitter,"cholesky_ok":ok,"cond2":float(np.linalg.cond(cov)),
                     "factor_max_abs":equation_error,"small_eigenvalue":float(np.linalg.eigvalsh(cov).min())})
    return rows

def model_selection(regression_rows):
    """Apply an illustrative, prespecified screening rule to development results."""
    limits=SETTINGS["selection"]
    candidates=[]
    final=[]
    for mode in DESIGNS:
        group=[]
        for method in REGRESSION:
            rows=[r for r in regression_rows if (r["mode"],r["method"],r["calibration"])==(mode,method,"scaled")]
            coverage,width,crps=(float(np.median([r[key] for r in rows]))
                                 for key in ("coverage90","width90","crps"))
            accepted=coverage>=limits["min_coverage"] and width<=limits["max_width"]
            group.append(dict(mode=mode,method=method,dev_coverage=coverage,dev_width=width,
                              dev_crps=crps,eligible=accepted))
        available=[r for r in group if r["eligible"]]
        winner=min(available,key=lambda r:r["dev_crps"]) if available else None
        for row in group:
            candidates.append(row | {"selected":row is winner})
        if winner is not None:
            for _,rows,_ in reg_run(limits["final_seed"],mode,(winner["method"],)):
                final.extend(r for r in rows if r["calibration"]=="scaled")
    return candidates,final
