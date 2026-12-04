"""Paired synthetic classification, ordinal and count experiments for E07."""
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logsumexp, ndtr, softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from non_gaussian import binary_probability, count_terms, gp_marginals, ordinal_probability, softmax_gp


ROOT=Path(__file__).resolve().parents[1]
SETTINGS=json.loads((ROOT/"experiments/e07-settings.json").read_text(encoding="utf-8"))
THRESHOLDS=np.array([-1.,-.10,.85])


def class_design(seed,case):
    rng=np.random.default_rng(seed)
    x=rng.random((SETTINGS["train_n"]+SETTINGS["cal_n"]+SETTINGS["test_n"],2))
    a,b=x.T
    f=1.8*np.sin(2*np.pi*a)+1.3*np.cos(2*np.pi*b)+.7*(a-b)
    if case in ("binary","rare"):
        shift=0. if case=="binary" else -1.85
        p=ndtr(f+shift)
        truth=np.column_stack((1-p,p))
    elif case=="nominal":
        f=np.column_stack((2.1*np.sin(2*np.pi*a)+1.1*(b-.5),
                           2.0*np.cos(2*np.pi*b)-.8*(a-.5),
                           1.7*np.sin(2*np.pi*(a+b))))
        truth=softmax(f,axis=1)
    elif case=="ordinal":
        truth=ordinal_probability(f,np.zeros(len(f)),THRESHOLDS)
    else:
        raise ValueError(case)
    y=(rng.uniform(size=(len(truth),1))>truth.cumsum(1)[:,:-1]).sum(1)
    n,k=SETTINGS["train_n"],SETTINGS["cal_n"]
    return x[:n],y[:n],x[n:n+k],y[n:n+k],x[n+k:],y[n+k:],truth[n+k:]


def strictly_positive(probabilities):
    values=np.maximum(probabilities,SETTINGS["probability_floor"])
    return values / values.sum(axis=1,keepdims=True)


def temperature(probabilities, scale):
    logp=np.log(strictly_positive(probabilities))
    return softmax(logp/float(scale),axis=1)


def fit_temperature(p,y):
    estimate=minimize_scalar(lambda t: -np.log(temperature(p,np.exp(t))[np.arange(len(y)),y]).mean(),
                             bounds=(np.log(.25),np.log(8.)),method="bounded")
    if not estimate.success:
        raise RuntimeError(estimate.message)
    return float(np.exp(estimate.x))


def reliability(prob,y,bins=8):
    memberships=np.minimum((prob*bins).astype(int),bins-1)
    rows=[]
    for cell in range(bins):
        retain=memberships==cell
        if retain.any():
            rows.append((cell,int(retain.sum()),float(prob[retain].mean()),float(y[retain].mean())))
    return rows


def evaluate_class(p,y,truth,is_ordinal=False):
    p=strictly_positive(p)
    rows=np.arange(len(y))
    eye=np.eye(p.shape[1])[y]
    chosen=p.argmax(1)
    pmax=p[rows,chosen]
    rel=reliability(pmax,chosen==y,SETTINGS["reliability_bins"])
    statistics={"log_loss":float(-np.log(p[rows,y]).mean()),
                "brier":float(np.mean(np.sum((p-eye)**2,axis=1))),
                "accuracy":float((chosen==y).mean()),
                "macro_f1":float(f1_score(y,chosen,labels=np.arange(p.shape[1]),average="macro",zero_division=0)),
                "ece":float(sum(n*abs(conf-rate) for _,n,conf,rate in rel)/len(y)),
                "true_probability_rmse":float(np.sqrt(np.mean((p-truth)**2))),
                "class_counts":";".join(map(str,np.bincount(y,minlength=p.shape[1])))}
    if is_ordinal:
        cdf=p.cumsum(1)[:,:-1]
        cdf_obs=eye.cumsum(1)[:,:-1]
        med=(cdf<.5).sum(1)
        statistics["rps"]=float(np.mean((cdf-cdf_obs)**2))
        statistics["ordinal_mae"]=float(np.abs(med-y).mean())
    return statistics


def ordinal_logit(train,y,query,classes):
    def edges(z):
        return np.r_[-np.inf,z[0],z[0]+np.cumsum(np.logaddexp(0.,z[1:classes-1])+.03),np.inf]

    def predict(x,z):
        return np.diff(expit(edges(z)[None,:]-(x-.5)@z[classes-1:,None]),axis=1)

    def objective(z):
        prob=np.maximum(predict(train,z)[np.arange(len(y)),y],1e-13)
        return -np.log(prob).sum()+.2*np.sum(z[classes-1:]**2)

    fit=minimize(objective,np.zeros(classes-1+train.shape[1]),method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return predict(query,fit.x)


def model_probabilities(case,x,y,query,seed):
    k=4 if case=="ordinal" else 3 if case=="nominal" else 2
    if set(y)!=set(range(k)):
        raise ValueError((case,seed,"some classes absent from training"))
    if k==2:
        for link in ("probit","logit"):
            tick=perf_counter()
            m,v,it=gp_marginals(x,y,query,link)
            p=binary_probability(m,v,link)
            yield f"gp-{link}",np.column_stack((1-p,p)),it,perf_counter()-tick
    elif k==3:
        tick=perf_counter()
        prob,_,_,it=softmax_gp(x,y,query)
        yield "gp-softmax",prob,it,perf_counter()-tick
        tick=perf_counter()
        scores=[]
        iterations=0
        for target in range(k):
            m,v,it=gp_marginals(x,(y==target).astype(int),query,"logit")
            iterations+=it
            scores.append(binary_probability(m,v,"logit"))
        scores=np.asarray(scores).T
        yield "gp-ovr",scores/scores.sum(1,keepdims=True),iterations,perf_counter()-tick
    else:
        tick=perf_counter()
        m,v,it=gp_marginals(x,y,query,"ordinal",thresholds=THRESHOLDS)
        yield "gp-ordinal",ordinal_probability(m,v,THRESHOLDS),it,perf_counter()-tick
        tick=perf_counter()
        yield "ordinal-logit",ordinal_logit(x,y,query,k),None,perf_counter()-tick
    tick=perf_counter()
    logreg=LogisticRegression(C=2.,max_iter=150).fit(x,y)
    yield "logistic",logreg.predict_proba(query),int(logreg.n_iter_.max()),perf_counter()-tick
    tick=perf_counter()
    forest=RandomForestClassifier(n_estimators=150,min_samples_leaf=4,random_state=seed,n_jobs=1).fit(x,y)
    yield "forest",forest.predict_proba(query),None,perf_counter()-tick


def class_trials(seed):
    for case in ("binary","rare","nominal","ordinal"):
        x,y,cal,ycal,test,test_y,truth=class_design(seed,case)
        q=np.vstack((cal,test))
        for name,p,it,dt in model_probabilities(case,x,y,q,seed):
            assert np.all(p>=-1e-12) and np.max(abs(p.sum(1)-1.))<2e-12
            t=fit_temperature(p[:len(cal)],ycal)
            for status,temp in (("raw",1.),("temperature",t)):
                prob=temperature(p[len(cal):],temp)
                scores=evaluate_class(prob,test_y,truth,case=="ordinal")
                yield ({"case":case,"seed":seed,"method":name,"calibration":status,
                         "temperature":temp,"its":it,"model_ms":dt*1000,
                         "training_minor":int(np.bincount(y).min()),**scores},prob,test_y)


def count_design(seed,case):
    rng=np.random.default_rng(seed)
    features=rng.uniform(0,1,135)[:,None]
    exposure=rng.uniform(.35,3.0,len(features))
    log_rate=.45+1.25*np.sin(2*np.pi*features[:,0])
    mu=exposure*np.exp(log_rate)
    if case=="poisson":
        y=rng.poisson(mu)
    else:
        y=rng.negative_binomial(2.,2./(2.+mu))
    return features[:55],y[:55],exposure[:55],features[55:],y[55:],exposure[55:],mu[55:]


def count_predictions(data,dispersion):
    x,y,exposure,q,hold,test_exp,truth=data
    m,v,steps=gp_marginals(x,y,q,"count",exposure=exposure,dispersion=dispersion,length=.24,scale=1.5)
    expected=test_exp*np.exp(m+.5*v)
    second=test_exp**2*np.exp(2*m+2*v)
    within=expected if dispersion is None else expected+second/dispersion
    variance=within+second-expected**2
    nodes,w=hermgauss(28)
    latent=m[:,None]+np.sqrt(2*v[:,None])*nodes
    logp=count_terms(latent,hold[:,None],test_exp[:,None],dispersion)[0]
    nlpd=-np.mean(logsumexp(logp+np.log(w)[None,:]-.5*np.log(np.pi),axis=1))
    return expected,variance,float(nlpd),steps


def count_trials(seed):
    for case in ("poisson","overdispersed"):
        data=count_design(seed,case)
        for method,disp in (("poisson-gp",None),("nb-gp",2.)):
            m,v,nlpd,steps=count_predictions(data,disp)
            yield {"case":case,"seed":seed,"method":method,"count_nlpd":nlpd,"mean_rmse":float(np.sqrt(np.mean((m-data[-1])**2))),
                   "mean_observation_variance":float(v.mean()),"iterations":steps}
