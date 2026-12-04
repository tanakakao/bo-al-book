"""Fixed-candidate Bayesian optimization and active learning examples."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, softmax, xlogy

from classification_experiments import fit_temperature, temperature
from evaluation_scores import classification_summary, regression_summary
from gp_basics import predict_gp, rbf
from kernels import matern
from non_gaussian import gp_marginals, ordinal_probability, softmax_gp

ROOT=Path(__file__).resolve().parents[1]
E10=json.loads((ROOT/"experiments/e10-settings.json").read_text())
ORDERED=np.array([-.65,.65])
REG_NOISE=.12


def zero(x):
    return np.zeros(len(x))


def gaussian_posterior(x,y,q,noise,kind="rbf",length=.27,signal_sd=1.):
    if kind=="rbf":
        kernel=lambda a,b:rbf(a,b,length,signal_sd)
    elif kind=="matern":
        kernel=lambda a,b:matern(a,b,length,signal_sd,nu=1.5)
    else:
        raise ValueError(kind)
    return predict_gp(x,y,q,kernel,zero,noise**2,noise**2,jitter=1e-9)


def joint_draws(mean,covariance,normal):
    lower=np.linalg.cholesky(covariance+1e-10*np.eye(len(mean)))
    return mean+normal@lower.T


def improvement_scores(draws, baseline_ids, choices):
    """Sampled improvement over the best of the same sample's baseline values."""
    if choices.ndim!=2 or choices.shape[1]<1:
        raise ValueError("choices must have an explicit batch dimension")
    incumbent=draws[:,baseline_ids].max(axis=1)
    values=draws[:,choices].max(axis=2)
    return np.maximum(values-incumbent[:,None],0.).mean(axis=0)


def bo_design(seed):
    rng=np.random.default_rng(seed)
    x=np.linspace(0,1,E10["bo_candidates"])[:,None]
    a=x[:,0]
    shift=rng.uniform(-.035,.035)
    truth=.6*np.sin(5.4*np.pi*(a+shift))+.55*np.exp(-((a-.73-shift)/.07)**2)
    y=truth+E10["bo_noise_sd"]*rng.normal(size=len(x))
    initial=np.sort(rng.choice(len(x),E10["bo_initial"],replace=False))
    return x,y,truth,initial


def bo_pick(x,y,seen,q,kind,seed):
    untested=np.setdiff1d(np.arange(len(x)),seen)
    posterior=gaussian_posterior(x[seen],y[seen],x,E10["bo_noise_sd"],kind,length=.17)
    if q==1:
        candidates=untested[:,None]
    elif q==2:
        a,b=np.triu_indices(len(untested),k=1)
        candidates=np.column_stack((untested[a],untested[b]))
    else:
        raise ValueError("this fixed-pool exercise supports q=1 or q=2")
    normals=np.random.default_rng(seed).standard_normal((E10["bo_mc"],len(x)))
    draws=joint_draws(posterior.mean,posterior.latent_cov,normals)
    values=improvement_scores(draws,seen,candidates)
    return candidates[values.argmax()],posterior,values,candidates


def bo_runs(seed):
    x,y,truth,initial=bo_design(seed)
    variants=(("rbf",1),("rbf",2),("matern",1),("matern",2),("random",2))
    for method,q in variants:
        seen=initial.copy()
        rng=np.random.default_rng(seed+6000)
        last=[]
        for used in range(0,E10["bo_budget"]+1,q):
            p=gaussian_posterior(x[seen],y[seen],x,E10["bo_noise_sd"],
                                 "rbf" if method=="random" else method,length=.17)
            yield {"case":"bo","seed":seed,"method":method,"q":q,"used":used,
                   "best_sampled_regret":float(truth.max()-truth[seen].max()),
                   "recommendation_regret":float(truth.max()-truth[p.mean.argmax()]),
                   "added":" ".join(map(str,last)),"n_seen":len(seen)}
            if used==E10["bo_budget"]:
                break
            available=np.setdiff1d(np.arange(len(x)),seen)
            if method=="random":
                last=np.sort(rng.choice(available,q,replace=False))
            else:
                last=bo_pick(x,y,seen,q,method,seed+10_000+used)[0]
            assert len(set(last))==q and not np.intersect1d(last,seen).size
            seen=np.r_[seen,last]


def entropy(p):
    return -np.sum(xlogy(p,p),axis=-1)


def information(samples):
    probability=samples.mean(axis=0)
    marginal=entropy(probability)
    conditional=entropy(samples).mean(axis=0)
    assert np.all(marginal+1e-12>=conditional)
    return probability,marginal,np.maximum(0.,marginal-conditional)


def al_design(seed,case):
    rng=np.random.default_rng(seed)
    count=E10["al_pool"]+E10["al_holdout"]+E10["al_calibration"]
    x=rng.random((count,2))
    a,b=x.T
    latent=.95*np.sin(2*np.pi*a)+.40*np.cos(2*np.pi*b)+.28*(a-b)
    if case in ("regression","level"):
        y=latent+rng.normal(0,REG_NOISE,len(x))
    else:
        if case=="binary":
            p=ndtr(1.7*latent-.25)
            probs=np.column_stack((1-p,p))
        elif case=="ordinal":
            probs=ordinal_probability(1.7*latent,np.zeros(len(x)),ORDERED)
        elif case=="nominal":
            scores=np.column_stack((1.7*latent,1.8*np.sin(2*np.pi*b),1.35*np.cos(2*np.pi*(a+b))))
            probs=softmax(scores,axis=1)
        else:
            raise ValueError(case)
        y=(rng.random((len(x),1))>probs.cumsum(1)[:,:-1]).sum(axis=1)
    p=E10["al_pool"]
    h=E10["al_holdout"]
    initial=np.sort(rng.choice(p,E10["al_initial"],replace=False))
    return x,y,latent,initial,np.arange(p,p+h),np.arange(p+h,len(x))


def class_posterior_samples(x,y,query,case,seed,count):
    rng=np.random.default_rng(seed)
    if case=="nominal":
        _,m,cov,_=softmax_gp(x,y,query,classes=3,length=.33,scale=1.25,power=6)
        lower=np.linalg.cholesky(cov+1e-10*np.eye(2)[None,:,:])
        eps=rng.standard_normal((count,len(query),2))
        logits=m[None,:,:]+np.einsum("qij,sqj->sqi",lower,eps)
        return softmax(np.concatenate((logits,np.zeros((*logits.shape[:2],1))),axis=2),axis=2)
    mode="ordinal" if case=="ordinal" else "probit"
    m,v,_=gp_marginals(x,y,query,mode,thresholds=ORDERED,length=.33,scale=1.45)
    f=m+np.sqrt(v)*rng.standard_normal((count,len(query)))
    if case=="ordinal":
        return ordinal_probability(f.ravel(),np.zeros(f.size),ORDERED).reshape(count,len(query),3)
    p=ndtr(f)
    return np.stack((1-p,p),axis=2)


def al_runs(seed,case):
    x,y,latent,initial,hold,cal=al_design(seed,case)
    ids=np.arange(len(x))
    pool=ids[:E10["al_pool"]]
    if case=="regression":
        policies=("information","random")
    elif case=="level":
        policies=("straddle","random")
    else:
        policies=("entropy","bald","random")
    for policy in policies:
        seen=initial.copy()
        rng=np.random.default_rng(seed+810)
        outcome=-1
        for used in range(E10["al_budget"]+1):
            if case in ("regression","level"):
                p=gaussian_posterior(x[seen],y[seen],x,REG_NOISE)
                sd=np.sqrt(np.maximum(p.latent_cov.diagonal(),0.))
                if case=="regression":
                    stats=regression_summary(y[hold],p.mean[hold],np.sqrt(p.observation_cov.diagonal()[hold]))
                    score=.5*np.log1p((sd/REG_NOISE)**2)
                else:
                    limit=E10["level_threshold"]
                    distance=np.abs(latent[hold]-limit)
                    event=latent[hold]>=limit
                    probability=ndtr((p.mean[hold]-limit)/np.maximum(sd[hold],1e-12))
                    near=distance<=E10["level_near_radius"]
                    assert near.any()
                    stats={"level_brier":float(np.mean((probability-event)**2)),
                           "near_error":float(np.mean(((probability>=.5)!=event)[near])),
                           "near_n":int(near.sum())}
                    score=1.96*sd-abs(p.mean-limit)
            else:
                samples=class_posterior_samples(x[seen],y[seen],x,case,seed+4200+used,E10["al_mc"])
                prob,h,mi=information(samples)
                temp=fit_temperature(prob[cal],y[cal])
                raw=classification_summary(y[hold],temperature(prob[hold],1.),case=="ordinal")
                tuned=classification_summary(y[hold],temperature(prob[hold],temp),case=="ordinal")
                stats=raw|{"cal_"+k:tuned[k] for k in ("brier_sum","top_ece","logloss")}
                if case=="ordinal":
                    stats["cal_rps"]=tuned["rps"]
                stats["temperature"]=temp
                score=mi if policy=="bald" else h
            yield {"case":case,"seed":seed,"method":policy,"used":used,"added":int(outcome),
                   "n_seen":len(seen),**stats}
            if used==E10["al_budget"]:
                break
            available=np.setdiff1d(pool,seen)
            outcome=int(rng.choice(available) if policy=="random" else available[score[available].argmax()])
            assert outcome not in seen and outcome not in hold and outcome not in cal
            seen=np.r_[seen,outcome]


def joint_constraint_demo():
    """Toy latent bivariate forecast: maximize objective subject to constraint >= 0."""
    means=np.array([[.15,-.1],[.13,.05]])
    threshold=.1
    sd=.23
    rng=np.random.default_rng(1818)
    normals=rng.standard_normal((12000,2))
    result={}
    for correlation in (-.75,0.,.75):
        cov=sd**2*np.array([[1.,correlation],[correlation,1.]])
        draws=np.stack([joint_draws(mean,cov,normals) for mean in means],axis=1)
        reward=np.maximum(draws[:,:,0]-threshold,0.)
        feasible=draws[:,:,1]>=0.
        result[str(correlation)]={"joint":(reward*feasible).mean(0).tolist(),
                                  "product":(reward.mean(0)*feasible.mean(0)).tolist()}
    return result


def uncertain_input_demo():
    x,y,_,seen=bo_design(1703)
    p=gaussian_posterior(x[seen],y[seen],x,E10["bo_noise_sd"],length=.17)
    centres=np.setdiff1d(np.arange(2,len(x)-2),seen)
    point=centres[p.mean[centres].argmax()]
    shifted=.15*p.mean[centres-2]+.35*p.mean[centres]+.50*p.mean[centres+2]
    robust=centres[shifted.argmax()]
    return dict(point=int(point),averaged=int(robust),x=[float(x[point,0]),float(x[robust,0])])


def public_posterior_demo():
    import torch
    from botorch.models import SingleTaskGP
    from gpytorch.kernels import RBFKernel, ScaleKernel
    from gpytorch.means import ZeroMean

    torch.set_num_threads(1)
    torch.manual_seed(1328)
    x,y,_,seen=bo_design(1701)
    observed=x[seen]
    tx=torch.as_tensor(observed,dtype=torch.double)
    ty=torch.as_tensor(y[seen,None],dtype=torch.double)
    noise=torch.full_like(ty,E10["bo_noise_sd"]**2)
    chosen=bo_pick(x,y,seen,2,"rbf",601)[0]
    query=torch.as_tensor(x[chosen],dtype=torch.double)
    cov=ScaleKernel(RBFKernel()).double()
    cov.outputscale=1.
    cov.base_kernel.lengthscale=.17
    model=SingleTaskGP(tx,ty,train_Yvar=noise,covar_module=cov,mean_module=ZeroMean(),
                       outcome_transform=None).double().eval()
    with torch.no_grad():
        latent=model.posterior(query,observation_noise=False)
        obs=model.posterior(query,observation_noise=True)
        draws=latent.rsample(torch.Size([128]))
        increment=(obs.variance-latent.variance).view(-1).numpy()
        m=latent.mean.view(-1).numpy()
    p=gaussian_posterior(observed,y[seen],x[chosen],E10["bo_noise_sd"],length=.17)
    np.testing.assert_allclose(m,p.mean,atol=2e-7)
    np.testing.assert_allclose(increment,E10["bo_noise_sd"]**2,atol=2e-8)
    assert tuple(draws.shape)==(128,2,1)
    return dict(candidates=chosen.tolist(),sample_shape=list(draws.shape),
                observation_variance_increment=increment.tolist(),mean_max_abs=float(abs(m-p.mean).max()))
