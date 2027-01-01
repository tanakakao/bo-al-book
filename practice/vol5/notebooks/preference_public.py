"""Small, executed public-API examples for preference models, PBO, and BOPE."""
import torch
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.acquisition.objective import LearnedObjective
from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption, qExpectedUtilityOfBestOption
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.deterministic import PosteriorMeanModel
from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

import preference_common as lab

T=torch.double


def fit_pref(x,comparisons,library='BoTorch'):
    if library=='robotorchan':
        from robotorchan.models import PairwiseGP as RobotPairwiseGP
        model=RobotPairwiseGP(x,comparisons)
        model.fit(optimizer_kwargs={'options':{'maxiter':40}})
    else:
        model=PairwiseGP(x,comparisons)
        mll=PairwiseLaplaceMarginalLogLikelihood(model.likelihood,model)
        fit_gpytorch_mll(mll,optimizer_kwargs={'options':{'maxiter':45}})
    return model


def posterior_prob(model,pair):
    post=model.posterior(pair)
    mean=post.mean[...,0]
    K=post.covariance_matrix
    sd=(2+K[...,0,0]+K[...,1,1]-2*K[...,0,1]).sqrt()
    return torch.special.ndtr((mean[...,0]-mean[...,1])/sd)


def model_demo():
    torch.manual_seed(23)
    u,_,labels,_,_=lab.task22(0,'connected')
    x=torch.as_tensor(lab.X22,dtype=T)
    c=torch.as_tensor(labels[:30],dtype=torch.long)
    query=torch.tensor([0,11])
    result=[]
    for library in ('BoTorch','robotorchan'):
        try:
            model=fit_pref(x,c,library)
        except ModuleNotFoundError as err:
            if library=='robotorchan' and err.name=='robotorchan':
                continue
            raise
        guess=posterior_prob(model,x[query]).item()
        rev=posterior_prob(model,x[query.flip(0)]).item()
        assert abs(guess+rev-1)<1e-10
        response=lab.observe(query.tolist(),u,.31,.20)
        changed=torch.cat((c,torch.tensor([response])))
        updated=fit_pref(x,changed,library)
        result.append(dict(model=library,before=guess,after=posterior_prob(updated,x[query]).item(),
                           comparisons=len(changed),observed_winner=response[0]))
    return result


def pbo_demo():
    torch.manual_seed(24)
    x,_,u,pairs,_,init,scale=lab.task23(1,'line')
    x=torch.as_tensor(x,dtype=T)
    pairs=torch.as_tensor(pairs)
    init=init[:6]
    comps=torch.tensor([lab.observe(p.tolist(),u,.45,scale) for p in pairs[init]])
    used=init.tolist()
    result=[]
    for i in range(2):
        model=fit_pref(x,comps)
        acquisition=AnalyticExpectedUtilityOfBestOption(model)
        with torch.no_grad():
            value=acquisition(x[pairs])
        value[used]=-torch.inf
        index=value.argmax().item()
        chosen=pairs[index].tolist()
        comp=lab.observe(chosen,u,.27+i*.4,scale)
        comps=torch.cat((comps,torch.tensor([comp])))
        used.append(index)
        result.append(dict(pair=chosen,winner=comp[0],eubo=value[index].item(),comparison_rows=len(comps)))
    model=fit_pref(x,comps)
    sampler=SobolQMCNormalSampler(torch.Size([64]),seed=23)
    menu=qExpectedUtilityOfBestOption(model,sampler=sampler)
    with torch.no_grad():
        value=menu(x[torch.tensor([2,9,18])].unsqueeze(0))
    assert torch.isfinite(value).all() and torch.isfinite(model.posterior(x).mean).all()
    return dict(steps=result,q3_menu_value=value.item(),recommendation=int(model.posterior(x).mean.argmax()))


def train_outcome(x,y):
    model=SingleTaskGP(x,y,train_Yvar=torch.full_like(y,.0003))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),optimizer_kwargs={'options':{'maxiter':35}})
    return model


def bope_demo():
    torch.manual_seed(25)
    grid=torch.linspace(0,1,17,dtype=T)[:,None]
    true_y=torch.as_tensor(lab.outcomes(grid.numpy().ravel(),.64),dtype=T)
    chosen=torch.tensor([0,3,7,10,13,16])
    x,y=grid[chosen],true_y[chosen]
    outcome=train_outcome(x,y)
    fixed=PosteriorMeanModel(outcome)
    task_utility=lambda data:lab.utility(data.detach().numpy(),.53)
    samples=torch.tensor([[.12,.69],[.36,.62],[.48,.48],[.66,.31],[.85,.23]],dtype=T)
    comparisons=torch.tensor([lab.observe(pair,task_utility(samples),.4,lab.SCALE24)
                              for pair in ([0,1],[1,2],[2,3],[3,4],[1,4],[0,2])])
    model=fit_pref(samples,comparisons)
    pair_ids=torch.combinations(torch.arange(len(grid)),r=2)
    eubo=AnalyticExpectedUtilityOfBestOption(model,outcome_model=fixed)
    with torch.no_grad():
        qid=eubo(grid[pair_ids]).argmax()
        new_y=fixed(grid[pair_ids[qid]])
    if torch.allclose(new_y[0],new_y[1]):
        raise RuntimeError('Cannot compare identical predicted outcomes.')
    observed=lab.observe([0,1],task_utility(new_y),.42,lab.SCALE24)
    added=[len(samples)+i for i in observed]
    updated_samples=torch.cat((samples,new_y))
    updated_comps=torch.cat((comparisons,torch.tensor([added])))
    model=fit_pref(updated_samples,updated_comps)
    # Nested samples: outcome uncertainty, followed by preference uncertainty.
    decoded=LearnedObjective(model,sample_shape=torch.Size([8]),seed=25)
    acq=qLogNoisyExpectedImprovement(outcome,x,sampler=SobolQMCNormalSampler(torch.Size([32]),seed=26),
                                     objective=decoded,prune_baseline=False,cache_root=False)
    with torch.no_grad():
        values=acq(grid.unsqueeze(1))
    assert values.shape==(len(grid),) and torch.isfinite(values).all()
    values[chosen]=-torch.inf
    k=int(values.argmax())
    updated_outcome=train_outcome(torch.cat((x,grid[k:k+1])),torch.cat((y,true_y[k:k+1])))
    with torch.no_grad():
        preference=model.posterior(updated_outcome.posterior(grid).mean).mean
    assert torch.isfinite(preference).all()
    return dict(display_designs=grid[pair_ids[qid]].flatten().tolist(),displayed=new_y.tolist(),
                winner=int(observed[0]),comparison_rows=len(updated_comps),next_experiment=grid[k].item(),
                observed_outcomes=true_y[k].tolist(),experiment_rows=len(x)+1)
