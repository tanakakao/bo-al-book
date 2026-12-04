"""E06: paired synthetic tests of transfer, masking, and fidelity."""
from dataclasses import dataclass
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize_scalar

from gp_basics import rbf
from multioutput import (
    ar_components, independent, kron_full_solve, lmc_covariance, lmc_posterior,
    mask_solve, masked_kron_operator, pathwise_spectra, spectral_posterior,
)
from structured_inputs import gaussian_scores


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT/"experiments/e06-settings.json").read_text(encoding="utf-8"))
TASK_NOISE = np.array([.06, .10])**2
LONG = np.array([[.85, .72], [.72, .85]])
SHORT = np.array([[.15, .13], [.13, .15]])
F_RHO, F_DISC, F_LOW_LENGTH, F_DELTA_LENGTH = .85, .32, .23, .12
FID_NOISE = np.array([.035, .065])**2


@dataclass(frozen=True)
class Trial:
    x: np.ndarray
    task: np.ndarray
    y: np.ndarray
    z: np.ndarray
    target: np.ndarray
    latent: np.ndarray
    observed: np.ndarray
    train_variance: np.ndarray
    test_variance: np.ndarray

    def predict(self, terms):
        return lmc_posterior(self.x, self.task, self.y, self.z, self.target, terms,
                             self.train_variance, self.test_variance)


def sample_gp(rng, covariance):
    return cholesky(covariance + 1e-10*np.eye(len(covariance)), lower=True) @ rng.normal(size=len(covariance))


def task_design(seed, scenario):
    rng = np.random.default_rng(seed)
    x0 = np.sort(rng.uniform(0., 1., 32))
    x1 = np.sort(rng.uniform(0., .76, 7))
    test = np.linspace(.015,.985,40)
    x = np.r_[x0,x1][:,None]
    task = np.repeat([0,1],[len(x0),len(x1)])
    q = np.tile(test, 2)[:,None]
    target = np.repeat([0,1],len(test))
    if scenario == "icm":
        truth = ((np.array([[1., .87], [.87, 1.]]), .22),)
    elif scenario == "mismatch":
        truth = ((LONG,.22),(np.array([[.15,-.13],[-.13,.15]]),.065))
    else:
        raise ValueError(scenario)
    full_x, full_task = np.vstack((x,q)), np.r_[task,target]
    sample = sample_gp(rng,lmc_covariance(full_x,full_task,full_x,full_task,truth))
    train_var, test_var = TASK_NOISE[task], TASK_NOISE[target]
    return (Trial(x,task,sample[:len(x)]+rng.normal(size=len(x))*np.sqrt(train_var),
                  q,target,sample[len(x):],sample[len(x):]+rng.normal(size=len(q))*np.sqrt(test_var),
                  train_var,test_var),truth)


def task_models(scenario, truth):
    if scenario == "icm":
        shared = truth
    else:
        shared = ((.85*np.array([[1.,.87],[.87,1.]]), .22),(.15*np.array([[1.,.87],[.87,1.]]),.065))
    models = {"independent": independent(truth), "separable": shared}
    if scenario == "mismatch":
        models["lmc"] = truth
    return models


def score_row(case, model, seed, scope, prediction, f, y, elapsed):
    metrics = gaussian_scores(prediction.mean, prediction.observation_cov.diagonal(), f, y)
    return {"case":case,"model":model,"seed":seed,"scope":scope,**metrics,"time_ms":elapsed*1000,"status":"ok"}


def task_trials(seed):
    for scenario in ("icm","mismatch"):
        data, truth = task_design(seed,scenario)
        for name, terms in task_models(scenario,truth).items():
            tick = perf_counter()
            fit = data.predict(terms)
            elapsed = perf_counter()-tick
            for scope, task in (("補助",0),("対象",1)):
                ix = data.target==task
                model = type(fit)(fit.mean[ix],fit.latent_cov[np.ix_(ix,ix)],fit.observation_cov[np.ix_(ix,ix)])
                yield score_row(scenario,name,seed,scope,model,data.latent[ix],data.observed[ix],elapsed)


def fit_cross_weight(data, cap):
    def objective(weight):
        terms = ar_components(weight, F_LOW_LENGTH,F_DELTA_LENGTH,F_DISC,high_scale=cap)
        cov = lmc_covariance(data.x,data.task,data.x,data.task,terms)+np.diag(data.train_variance)
        chol = cholesky(cov,lower=True)
        scaled = solve_triangular(chol,data.y,lower=True)
        return float(.5*scaled@scaled+np.log(chol.diagonal()).sum())

    fit = minimize_scalar(objective, bounds=(-cap,cap), method="bounded", options={"xatol":1e-8})
    candidates = [(fit.fun,fit.x),(objective(-cap),-cap),(objective(cap),cap),(objective(0.),0.)]
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(min(candidates)[1])


def fidelity_design(seed,scenario):
    rng = np.random.default_rng(seed)
    low = np.linspace(.01,.99,36)
    high = np.sort(rng.choice(low,9,replace=False))
    q = np.linspace(.005,.995,65)
    x = np.r_[low,high][:,None]
    tasks = np.repeat([0,1],[len(low),len(high)])
    targets = np.ones(len(q),dtype=int)
    split = {"linked":F_RHO,"disconnected":0.}[scenario]
    true = ar_components(split,F_LOW_LENGTH,F_DELTA_LENGTH,F_DISC,high_scale=F_RHO)
    joined, indexes = np.vstack([x,q[:,None]]), np.r_[tasks,targets]
    signal = sample_gp(rng,lmc_covariance(joined,indexes,joined,indexes,true))
    y = signal[:len(x)] + rng.normal(size=len(x))*np.sqrt(FID_NOISE[tasks])
    latent = signal[len(x):]
    observed = latent + rng.normal(size=len(q))*np.sqrt(FID_NOISE[1])
    return Trial(x,tasks,y,q[:,None],targets,latent,observed,FID_NOISE[tasks],FID_NOISE[targets])


def fidelity_predictions(data):
    shared = ar_components(F_RHO,F_LOW_LENGTH,F_DELTA_LENGTH,F_DISC)
    marginal = independent(shared)
    # Discrete values of an anchored continuous fidelity kernel, s=0 or 1.
    # High variance is preserved; low fidelity has the additional discrepancy.
    one, delta = np.ones((2,2)), np.diag([1.,0.])
    anchored = ((F_RHO**2*one,F_LOW_LENGTH),(F_DISC**2*one,F_DELTA_LENGTH),(.35**2*delta,.16))
    selected = data.task==1
    output = {}
    for name in ("high-only","ar-fixed","ar-learned","anchored-input"):
        tick = perf_counter()
        rho = None
        if name=="high-only":
            prediction = lmc_posterior(data.x[selected],data.task[selected],data.y[selected],
                                       data.z,data.target,marginal,data.train_variance[selected],data.test_variance)
        elif name=="ar-learned":
            rho = fit_cross_weight(data,F_RHO)
            prediction = data.predict(ar_components(rho,F_LOW_LENGTH,F_DELTA_LENGTH,F_DISC,high_scale=F_RHO))
        else:
            prediction = data.predict(shared if name=="ar-fixed" else anchored)
        output[name]=(prediction,rho,perf_counter()-tick)
    return output


def fidelity_trials(seed):
    for scenario in ("linked","disconnected"):
        data = fidelity_design(seed,scenario)
        for name,(fit,rho,dt) in fidelity_predictions(data).items():
            row = score_row(scenario,name,seed,"高忠実度",fit,data.latent,data.observed,dt)
            row["rho_fit"]=rho
            yield row


def spectra(seed,n=14,m=24):
    rng=np.random.default_rng(seed)
    x=np.linspace(0.,1.,n)[:,None]
    wavelengths=np.linspace(950.,1250.,m)
    axis=wavelengths[:,None]
    raw_kernel=rbf(axis,axis,32.,1.) + 1e-7*np.eye(m)
    query=np.array([[.64]])
    x_full=np.vstack((x,query))
    kernel=rbf(x_full,x_full,.19,1.) + 1e-9*np.eye(n+1)
    signal=cholesky(kernel,lower=True)@rng.normal(size=(n+1,m))@cholesky(raw_kernel,lower=True).T
    noise=(.035 + .04*((wavelengths-950)/300))**2
    y=signal[:-1]+rng.normal(size=(n,m))*np.sqrt(noise)
    held = signal[-1] + rng.normal(size=m)*np.sqrt(noise)
    full = np.ones(y.shape,dtype=bool)
    random = rng.uniform(size=y.shape)>.28
    band = full.copy()
    band[n//2-1:n//2+4,m//3:2*m//3+1]=False
    band[-1,::5]=False
    return {"x":x[:,0],"wavelengths":wavelengths,"query":float(query[0,0]),"k_x":kernel[:-1,:-1],
            "k_s":raw_kernel,"cross":kernel[:-1,-1],"test_var":float(kernel[-1,-1]),"y":y,
            "latent":signal[-1],"observed":held,"noise":noise,"full":full,"random":random,"band":band}


def spectrum_fit(data,mask,indep=False):
    axis = data["k_s"]
    if indep:
        axis=np.diag(axis.diagonal())
    return spectral_posterior(data["k_x"],axis,mask,data["noise"],data["y"],data["cross"],
                              data["test_var"],test_noise=data["noise"])


def spectra_trials(seed):
    data=spectra(seed)
    for scenario in ("full","random","band"):
        for method in ("grid","independent"):
            tick=perf_counter()
            fit=spectrum_fit(data,data[scenario],indep=method=="independent")
            dt=perf_counter()-tick
            yield score_row("spectra-"+scenario,method,seed,"全波長",fit,data["latent"],data["observed"],dt)


def structured_checks():
    rows=[]
    for n,m in ((8,12),(14,24),(22,36)):
        data=spectra(724,n,m)
        a,b,y,noise=(data[key] for key in ("k_x","k_s","y","noise"))
        tick=perf_counter()
        dense=np.kron(a,b)+np.diag(np.tile(noise,n))
        chol=cholesky(dense,lower=True)
        ref=cho_solve((chol,True),y.ravel())
        logdet=2*np.log(chol.diagonal()).sum()
        dense_ms=1000*(perf_counter()-tick)
        tick=perf_counter()
        fast,fast_logdet=kron_full_solve(a,b,noise,y)
        fast_ms=1000*(perf_counter()-tick)
        diff=np.max(abs(ref-fast.ravel()))
        assert diff<3e-8 and abs(logdet-fast_logdet)<1e-7
        for case in ("random","band"):
            mask=data[case]
            op=masked_kron_operator(a,b,mask,noise)
            subset=dense[np.ix_(mask.ravel(),mask.ravel())]
            assert np.max(abs(op@np.ones(op.shape[0])-subset.sum(axis=1)))<1e-10
            tick=perf_counter()
            coef,stats=mask_solve(op,y[mask])
            iterative_ms=1000*(perf_counter()-tick)
            correct=cho_solve((cholesky(subset,lower=True),True),y[mask])
            rel=np.linalg.norm(coef-correct)/np.linalg.norm(correct)
            projected = np.kron(data["cross"][None,:], b)[:,mask.ravel()] @ coef
            mean_diff = float(np.max(abs(projected - spectrum_fit(data,mask).mean)))
            assert stats["info"]==0 and rel<2e-8 and mean_diff<1e-8
            rows.append({"n":n,"m":m,"mask":case,"retained":int(mask.sum()),"dense_bytes":dense.nbytes,
                         "axis_bytes":a.nbytes+b.nbytes+noise.nbytes,"full_abs_diff":float(diff),
                         "logdet_abs_diff":float(abs(logdet-fast_logdet)), "masked_rel_error":float(rel),
                         "masked_mean_max_abs":mean_diff,
                         "dense_ms":dense_ms,"kron_ms":fast_ms,"iterative_ms":iterative_ms,**stats})
    return rows


def pathwise_check():
    data=spectra(610,8,12)
    mask=data["band"]
    fit=spectrum_fit(data,mask)
    samples=pathwise_spectra(data["k_x"],data["k_s"],mask,data["noise"],data["y"],
                            data["cross"],data["test_var"],5000,589)
    residual=float(np.max(abs(samples.mean(axis=0)-fit.mean)))
    rel=float(np.linalg.norm(np.cov(samples,rowvar=False)-fit.latent_cov)/np.linalg.norm(fit.latent_cov))
    assert residual<.035 and rel<.12
    return {"draws":len(samples),"mean_max_abs":residual,"cov_relative_frobenius":rel}
