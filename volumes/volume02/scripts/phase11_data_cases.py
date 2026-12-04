"""Public data cases. Source row IDs are kept through every split."""
from dataclasses import dataclass
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.special import ndtri
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import xlrd

from classification_experiments import fit_temperature, ordinal_logit, temperature
from evaluation_scores import classification_summary, regression_summary
from fetch_phase11_data import source_bytes
from non_gaussian import gp_marginals, ordinal_probability, softmax_gp

ROOT=Path(__file__).resolve().parents[1]
E09=json.loads((ROOT/"experiments/e09-settings.json").read_text())
DATASETS=("concrete","corn","wine")


@dataclass
class Split:
    learn: np.ndarray
    validate: np.ndarray
    calibrate: np.ndarray
    test: np.ndarray

    def check(self,groups,shared_test=False):
        arrays=(self.learn,self.validate,self.calibrate,self.test)
        assert all(len(a)>0 and len(a)==len(set(a)) for a in arrays)
        for i,a in enumerate(arrays):
            for j,b in enumerate(arrays[i+1:],i+1):
                assert not np.intersect1d(a,b).size
                if not (j==3 and shared_test):
                    assert not np.intersect1d(groups[a],groups[b]).size

    @property
    def fit(self):
        return np.r_[self.learn,self.validate]

    def manifest(self,case,mode,seed):
        return {"case":case,"mode":mode,"seed":seed,
                **{name:getattr(self,name).tolist()
                   for name in ("learn","validate","calibrate","test")}}


def load_concrete(directory):
    with ZipFile(BytesIO(source_bytes(directory,"concrete.zip"))) as archive:
        payload=archive.read("Concrete_Data.xls")
    sheet=xlrd.open_workbook(file_contents=payload).sheet_by_index(0)
    values=np.asarray([sheet.row_values(i) for i in range(1,sheet.nrows)],dtype=float)
    assert values.shape==(1030,9) and np.isfinite(values).all()
    x=values[:,:8]
    _,groups=np.unique(x[:,:7],axis=0,return_inverse=True)
    return x,values[:,8],groups


def load_spectra(directory):
    raw=loadmat(BytesIO(source_bytes(directory,"corn.mat")),simplify_cells=True)
    m5,mp6=raw["m5spec"],raw["mp6spec"]
    spectra,cross=m5["data"],mp6["data"]
    wave=m5["axisscale"][1,0]
    assert np.array_equal(wave,mp6["axisscale"][1,0])
    assert np.array_equal(wave,np.arange(1100,2500,2))
    y=raw["propvals"]["data"][:,0].copy()
    assert raw["propvals"]["label"][1,0][0].strip()=="Moisture"
    assert spectra.shape==cross.shape==(80,700) and y.shape==(80,)
    assert all(np.isfinite(p).all() for p in (spectra,cross,y))
    return spectra,cross,y,wave


def load_wine(directory):
    with ZipFile(BytesIO(source_bytes(directory,"wine.zip"))) as archive:
        body=archive.read("winequality-red.csv").decode("utf-8")
    values=np.loadtxt(StringIO(body),delimiter=";",skiprows=1)
    assert values.shape==(1599,12) and np.isfinite(values).all()
    x,y=values[:,:11],values[:,11].astype(int)
    assert np.array_equal(np.unique(y),E09["wine_quality_order"])
    _,groups=np.unique(x,axis=0,return_inverse=True)
    return x,y-3,groups


def group_hold(idx,groups,seed,fraction=.2):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed)
             .split(idx,groups=groups[idx]))
    return idx[a],idx[b]


def concrete_split(x,groups,mode,seed):
    if mode=="new-mix":
        pool,test=group_hold(np.arange(len(x)),groups,seed)
    elif mode=="late-age":
        older=x[:,7]>E09["concrete_late_age_days"]
        pool,test=np.flatnonzero(~older),np.flatnonzero(older)
    else:
        raise ValueError(mode)
    train,cal=group_hold(pool,groups,seed+100)
    fit,val=group_hold(train,groups,seed+200)
    split=Split(fit,val,cal,test)
    split.check(groups,shared_test=mode=="late-age")
    if mode=="late-age":
        assert x[split.fit,7].max()<x[test,7].min()
    return split


def _reg_predict(x,y,fit,q,kind,option):
    scaler=StandardScaler().fit(x[fit])
    a,b=scaler.transform(x[fit]),scaler.transform(q)
    target=y[fit]
    if kind=="matern":
        length,white=option
        gp=GaussianProcessRegressor(kernel=ConstantKernel(1.)*Matern(length,nu=2.5)+
                                    WhiteKernel(white),optimizer=None,normalize_y=True,
                                    alpha=1e-8).fit(a,target)
        return gp.predict(b,return_std=True)
    if kind=="pca-ridge":
        transform=PCA(n_components=option,svd_solver="full").fit(a)
        a,b=transform.transform(a),transform.transform(b)
    if kind=="pls":
        model=PLSRegression(n_components=option,scale=False).fit(a,target)
    else:
        model=Ridge(alpha=10. if kind=="pca-ridge" else option).fit(a,target)
    sd=max(1e-6,float(np.sqrt(np.mean((target-model.predict(a).ravel())**2))))
    return model.predict(b).ravel(),np.full(len(q),sd)


def _reg_runs(case,mode,seed,x,y,s,options,test_inputs):
    rows=[]; points=[]
    cal=y[s.calibrate]
    for kind,grid in options.items():
        trial=[]
        for option in grid:
            mean,_=_reg_predict(x,y,s.learn,x[s.validate],kind,option)
            trial.append(float(np.mean((mean-y[s.validate])**2)))
        chosen=grid[int(np.argmin(trial))]
        all_q=np.vstack([x[s.calibrate],*test_inputs.values()])
        means,sd=_reg_predict(x,y,s.fit,all_q,kind,chosen)
        assert (sd>0).all()
        count=len(cal)
        scale=float(np.clip(np.sqrt(np.mean(((cal-means[:count])/sd[:count])**2)),.25,8.))
        pos=count
        for domain in test_inputs:
            ix=slice(pos,pos+len(s.test))
            pos+=len(s.test)
            for label,factor in (("raw",1.),("calibrated",scale)):
                case_id=dict(case=case,mode=mode,seed=seed,method=kind,domain=domain,calibration=label)
                record=dict(**case_id,fit_n=len(s.fit),validation_n=len(s.validate),cal_n=count,
                            test_n=len(s.test),setting=str(chosen),calibration_scale=factor)
                rows.append(record | regression_summary(y[s.test],means[ix],sd[ix]*factor))
                for i,index in enumerate(s.test):
                    points.append(dict(**case_id,row=int(index),y=y[index],mean=means[ix][i],sd=sd[ix][i]*factor))
    return rows,points


def concrete_runs(directory,seed):
    x,y,g=load_concrete(directory)
    choices={"ridge":(.1,1.,10.),"matern":((.9,.03),(1.8,.05),(3.2,.08))}
    for mode in ("new-mix","late-age"):
        s=concrete_split(x,g,mode,seed)
        manifest=s.manifest("concrete",mode,seed)
        manifest["shared_test_groups"]=int(len(np.intersect1d(g[s.fit],g[s.test])))
        # log1p(age) is declared before the split; scaling is learned inside it.
        features=x.copy()
        features[:,7]=np.log1p(features[:,7])
        yield manifest,*_reg_runs("concrete",mode,seed,features,y,s,choices,{"observed":features[s.test]})


def corn_runs(directory,seed):
    x,mp6,y,_=load_spectra(directory)
    order=np.random.default_rng(seed).permutation(len(y))
    s=Split(order[:36],order[36:48],order[48:64],order[64:])
    s.check(np.arange(len(y)))
    options={"ridge":(10.,100.,1000.),"pca-ridge":(3,5,8),"pls":(2,4,6)}
    yield s.manifest("corn","sample",seed),*_reg_runs("corn","sample",seed,x,y,s,options,
                                                     {"m5":x[s.test],"mp6":mp6[s.test]})


def _strat_group(idx,y,groups,seed):
    i,j=next(StratifiedGroupKFold(5,shuffle=True,random_state=seed)
             .split(idx,y[idx],groups[idx]))
    return idx[i],idx[j]


def wine_split(y,groups,seed):
    pool,test=_strat_group(np.arange(len(y)),y,groups,seed)
    pool,cal=_strat_group(pool,y,groups,seed+100)
    pool,val=_strat_group(pool,y,groups,seed+200)
    # Guarantee two observations per class when the designated pool has them.
    rng=np.random.default_rng(seed)
    core=np.concatenate([rng.permutation(pool[y[pool]==i])[:2] for i in range(6)])
    assert set(y[core])==set(range(6))
    remain=np.setdiff1d(pool,core)
    fit=np.r_[core,rng.permutation(remain)[:E09["wine_training_budget"]-len(core)]]
    split=Split(fit,val,cal,test)
    split.check(groups)
    return split


def wine_runs(directory,seed):
    x,y,groups=load_wine(directory)
    split=wine_split(y,groups,seed)
    labels=y[split.learn]
    # Models share the same 150 training rows. The validation fold is used only
    # to choose the length for the ordinal GP and C for multinomial regression.
    qid=np.r_[split.validate,split.calibrate,split.test]
    scaler=MinMaxScaler().fit(x[split.learn])
    train,q=scaler.transform(x[split.learn]),scaler.transform(x[qid])
    nv,nc=len(split.validate),len(split.calibrate)
    cal_ids=slice(nv,nv+nc)
    test_ids=slice(nv+nc,None)
    classes=6
    prior_sd=1.5
    counts=np.bincount(labels,minlength=classes)+.5
    thresholds=np.sqrt(1+prior_sd**2)*ndtri(counts.cumsum()[:-1]/counts.sum())

    def ordinal_prob(length):
        m,v,_=gp_marginals(train,labels,q,"ordinal",thresholds=thresholds,length=length,scale=prior_sd)
        return ordinal_probability(m,v,thresholds)

    candidates={"ordinal-gp":{str(length):ordinal_prob(length) for length in (.45,.85,1.5)},
                "multinomial-logit":{str(c):LogisticRegression(C=c,max_iter=400)
                                    .fit(train,labels).predict_proba(q) for c in (.5,2.,8.)},
                "ordinal-logit":{"ordered":ordinal_logit(train,labels,q,classes)},
                "softmax-gp":{"fixed":softmax_gp(train,labels,q,classes=classes,length=.85,scale=1.3,power=8)[0]}}
    out=[]; points=[]
    for method,estimates in candidates.items():
        setting=min(estimates,key=lambda key: -np.log(temperature(estimates[key][:nv],1.)[
                    np.arange(nv),y[split.validate]]).mean())
        values=estimates[setting]
        t=fit_temperature(values[cal_ids],y[split.calibrate])
        for state,temp in (("raw",1.),("calibrated",t)):
            p=temperature(values[test_ids],temp)
            truth=y[split.test]
            median=(p.cumsum(1)<.5).sum(1)
            base=dict(case="wine",mode="duplicate-group",seed=seed,method=method,
                      domain="red",calibration=state)
            metrics=classification_summary(truth,p,ordered=True)
            out.append(dict(**base,setting=setting,fit_n=len(split.learn),test_n=len(truth),
                            temperature=temp,ordinal_mae=float(abs(median-truth).mean())) | metrics)
            for k,index in enumerate(split.test):
                points.append(dict(**base,row=int(index),y=int(truth[k]+3),
                                   **{f"p{c+3}":float(p[k,c]) for c in range(classes)}))
    yield split.manifest("wine","duplicate-group",seed),out,points
