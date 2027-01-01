"""Verified public APIs used in the integration chapters."""
import json
import time

import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, ModelListGP, SingleTaskMultiFidelityGP
from botorch.optim import optimize_acqf_discrete, optimize_acqf_mixed
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood, SumMarginalLogLikelihood

import integration_common as lab

DTYPE=torch.double
CHOICES=torch.tensor(lab.CAT / [2,1,2],dtype=DTYPE)


def fit(model):
    cls=SumMarginalLogLikelihood if isinstance(model,ModelListGP) else ExactMarginalLogLikelihood
    fit_gpytorch_mll(cls(model.likelihood,model),optimizer_kwargs={"options":{"maxiter":45}})
    return model.eval()


def mixed_models(x,y):
    return ModelListGP(*[MixedSingleTaskGP(x,y[:,j:j+1],cat_dims=[0]) for j in range(2)])


def public_mo(seed=0):
    torch.manual_seed(seed)
    truth,_,boot,noise,*_=lab.mixed_data(seed)
    initial=CHOICES[boot]
    outputs=torch.tensor(truth+noise,dtype=DTYPE)
    model=fit(mixed_models(initial,outputs[boot]))
    synthetic=CHOICES[:6].reshape(2,3,3)
    with torch.no_grad():
        shape=model.posterior(synthetic).rsample(torch.Size([16])).shape
    acquisition=qLogNoisyExpectedHypervolumeImprovement(model=model,ref_point=[0.,0.],
                X_baseline=initial,sampler=SobolQMCNormalSampler(torch.Size([24]),seed=seed))
    choices=CHOICES[~torch.isin(torch.arange(len(CHOICES)),torch.as_tensor(boot))]
    candidates,value=optimize_acqf_discrete(acquisition,q=3,choices=choices,unique=True)
    matches=torch.isclose(candidates[:,None,:],CHOICES[None,:,:]).all(dim=-1)
    assert matches.sum(dim=1).eq(1).all() and tuple(shape)==(16,2,3,2)
    ids=matches.nonzero()[:,1]
    updated=fit(mixed_models(torch.cat([initial,candidates]),torch.cat([outputs[boot],outputs[ids]])))
    assert torch.isfinite(updated.posterior(candidates).mean).all()
    return dict(sample_shape=list(shape),candidates=candidates.tolist(),values=value.reshape(-1).tolist(),
                observed=outputs[ids].tolist(),training_rows=len(boot)+len(ids))


def partial_models(seed=0):
    torch.manual_seed(seed)
    truth,error,boot=lab.mf_data(seed,"Reliable low fidelity")
    x,y=[[],[]],[[],[]]
    for index in boot:
        for j in range(2):
            x[j].append([lab.GRID[index],1.])
            y[j].append([truth[index,1,j]+error[index,1,j]])
    for index in range(0,len(lab.GRID),5):
        for j in range(2):
            x[j].append([lab.GRID[index],0.])
            y[j].append([truth[index,0,j]+error[index,0,j]])
    def model():
        return fit(ModelListGP(*[SingleTaskMultiFidelityGP(torch.tensor(x[j],dtype=DTYPE),
                   torch.tensor(y[j],dtype=DTYPE),data_fidelities=[1]) for j in range(2)]))
    gp=model()
    target=torch.tensor(np.column_stack([lab.GRID,np.ones_like(lab.GRID)]),dtype=DTYPE)
    with torch.no_grad():
        before=gp.posterior(target).mean
    point=13
    x[0].append([lab.GRID[point],0.])
    y[0].append([truth[point,0,0]+error[point,0,0]])
    gp=model()
    with torch.no_grad():
        after=gp.posterior(target).mean
    assert torch.isfinite(after).all()
    torch.testing.assert_close(before[:,1],after[:,1],atol=1e-7,rtol=1e-7)
    return dict(measured_output=0,fidelity=0,training_rows=[len(x[0]),len(x[1])],
                target_posterior_shape=list(after.shape),cost=int(lab.COST[0,0]))


def public_classifier(seed=0):
    from robotorchan.models.classification import BinarySingleTaskGPClassifier
    torch.manual_seed(seed)
    _,p,boot,_,u,_=lab.mixed_data(seed)
    y=torch.as_tensor(u[boot]<p[boot],dtype=DTYPE)
    assert len(y.unique())==2
    gp=BinarySingleTaskGPClassifier(CHOICES[boot],y,inducing_points=8)
    gp.fit()
    with torch.no_grad():
        proba=gp.predict_proba(CHOICES[:5])
    assert list(proba.shape)==[5,2]
    torch.testing.assert_close(proba.sum(dim=-1),torch.ones(5,dtype=DTYPE))
    return dict(shape=list(proba.shape),positive=proba[:,1].tolist())


def scalar_response(x,c):
    return float(.95-2.2*(x-(.25+.45*c))**2-.045*c+.025*np.sin(8*x))


def warm_points(seed):
    random=np.random.default_rng(seed)
    return [(float(x),float(c)) for x,c in zip(random.uniform(0,1,10),np.resize([0.,1.],10))]


def direct_loop(seed=0):
    history=warm_points(seed)
    y=[scalar_response(*a) for a in history]
    out=[]
    for i in range(10):
        torch.manual_seed(seed*100+i)
        X=torch.tensor(history,dtype=DTYPE)
        Y=torch.tensor(y,dtype=DTYPE).unsqueeze(-1)
        gp=fit(MixedSingleTaskGP(X,Y,train_Yvar=torch.full_like(Y,.0025),cat_dims=[1]))
        acquisition=LogExpectedImprovement(gp,Y.max())
        candidate,_=optimize_acqf_mixed(acquisition,torch.tensor([[0.,0.],[1.,1.]],dtype=DTYPE),q=1,
                                      num_restarts=3,raw_samples=24,fixed_features_list=[{1:0.},{1:1.}])
        x,c=candidate[0].tolist()
        assert 0<=x<=1 and c in (0.,1.)
        value=scalar_response(x,c)
        history.append((x,c));y.append(value)
        out.append(dict(seed=seed,method="BoTorch",step=i+1,x=x,category=c,result=value,
                        state="COMPLETE",cost=i+11,restored=False))
    return out


def study_loop(seed=0):
    from robotorchan.study import Categorical, Continuous, Trial, TrialState, create_study

    space = {"x": Continuous(0., 1.), "c": Categorical([0., 1.])}
    initial=[Trial(i,{"x":x,"c":c},TrialState.COMPLETE,scalar_response(x,c))
             for i,(x,c) in enumerate(warm_points(seed))]
    def open_study(records):
        return create_study(
            search_space=space, direction="maximize", optimizer="botorch",
            optimizer_kwargs={"num_restarts": 3, "raw_samples": 24},
            seed=seed, n_initial_trials=10, initial_trials=records,
        )
    study=open_study(initial)
    out=[]
    for i in range(10):
        torch.manual_seed(seed*100+i)
        trial=study.ask()
        if i==4:
            snapshot=json.dumps([dict(number=t.number,params=dict(t.params),state=t.state.value,value=t.value)
                                 for t in study.trials])
            study=open_study([Trial(r["number"],r["params"],TrialState(r["state"]),r["value"])
                              for r in json.loads(snapshot)])
            trial = study.get_trial(trial.number)
            assert trial.state == TrialState.RUNNING
        x,c=trial.params["x"],trial.params["c"]
        assert 0<=x<=1 and c in (0.,1.)
        value=scalar_response(x,c) if i!=7 else None
        final=study.tell(trial,value,state=TrialState.COMPLETE if value is not None else TrialState.FAIL)
        out.append(dict(seed=seed,method="robotorchan",step=i+1,x=x,category=c,
                        result=value if value is not None else "",state=final.state.value,
                        cost=i+11,restored=i==4))
    assert len(study.trials)==20 and sum(r.state==TrialState.COMPLETE for r in study.trials)==19
    return out


if __name__=="__main__":
    from integration_common import OUT,write_csv
    from importlib.util import find_spec
    for name,fn in [("N32a_public",public_mo),("N32b_public",partial_models)]:
        result=fn()
        (OUT/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
        print(name,result,flush=True)
    if find_spec("robotorchan"):
        info=public_classifier()
        (OUT/"N32a_classifier.json").write_text(json.dumps(info,indent=2)+"\n")
        print("N32a_classifier",info,flush=True)
    rows=[]
    for seed in range(5):
        for loop in ([direct_loop,study_loop] if find_spec("robotorchan") else [direct_loop]):
            t=time.perf_counter()
            rows.extend(loop(seed))
            print("N33",seed,loop.__name__,round(time.perf_counter()-t,3),flush=True)
    write_csv(OUT/"N33_workflow.csv",rows)
