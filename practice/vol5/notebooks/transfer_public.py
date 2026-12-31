"""Public library loops complementing the finite-grid Part VI comparisons."""
import numpy as np
import torch

from botorch.acquisition import LogExpectedImprovement
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.fixed_feature import FixedFeatureAcquisitionFunction
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, MultiTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from evaluation_botorch import fit
from transfer_common import X, function, meta_fit

T=torch.double
BOUNDS=torch.tensor([[0.],[1.]],dtype=T)
GRID=torch.linspace(0,1,51,dtype=T)[:,None]


def reward(x,center=.36):
    return torch.as_tensor(function(x.detach().numpy(),center),dtype=T)


def warm_demo():
    try:
        from robotorchan.optim.transfer.warm_start import select_warm_start_points
    except ModuleNotFoundError as err:
        if err.name!='robotorchan':
            raise
        return {'optional_robotorchan':'not installed'}
    anchors=GRID[::5]
    sources=[(anchors,reward(anchors,c)) for c in (.31,.42,.55)]
    initial=select_warm_start_points(BOUNDS,4,source_datasets=sources,seed=4)
    y=reward(initial)
    model=fit(initial,y)
    acq=LogExpectedImprovement(model,best_f=y.max())
    candidate,score=optimize_acqf(acq,BOUNDS,q=1,num_restarts=3,raw_samples=24)
    updated=fit(torch.cat((initial,candidate)),torch.cat((y,reward(candidate))))
    assert len(initial.unique())==4 and torch.isfinite(updated.posterior(GRID).mean).all()
    return {'initial_x':initial.squeeze(-1).tolist(),'after_update_rows':5,'x':candidate.item(),'log_ei':score.item()}


def fit_multitask(x,y,kind='BoTorch'):
    if kind=='BoTorch':
        factory=MultiTaskGP
    else:
        from robotorchan.models import MultiTaskGP as factory
    model=factory(x,y,task_feature=1,train_Yvar=torch.full_like(y,.003),output_tasks=[0],rank=2)
    mll=ExactMarginalLogLikelihood(model.likelihood,model)
    fit_gpytorch_mll(mll,optimizer_kwargs={'options':{'maxiter':45}})
    return model


def multitask_demo():
    torch.manual_seed(19)
    source=GRID[::4]
    target=GRID[[5,17,26,34,46]]
    x=torch.cat((torch.cat((source,torch.ones_like(source)),dim=1),
                 torch.cat((target,torch.zeros_like(target)),dim=1)))
    y=torch.cat((reward(source,.40),reward(target,.33)))
    results=[]
    for kind in ('BoTorch','robotorchan'):
        try:
            model=fit_multitask(x,y,kind)
        except ModuleNotFoundError as err:
            if kind=='robotorchan' and err.name=='robotorchan':
                continue
            raise
        aq=LogExpectedImprovement(model,best_f=y[-len(target):].max())
        fixed=FixedFeatureAcquisitionFunction(aq,d=2,columns=[1],values=[0.])
        candidate,score=optimize_acqf(fixed,BOUNDS,q=1,num_restarts=3,raw_samples=30)
        actual=torch.cat((candidate,torch.zeros_like(candidate)),dim=-1)
        updated=fit_multitask(torch.cat((x,actual)),torch.cat((y,reward(candidate,.33))),kind)
        grid=torch.cat((GRID,torch.zeros_like(GRID)),dim=-1)
        assert updated.posterior(grid).mean.shape==(51,1) and torch.isfinite(score).all()
        results.append(dict(model=kind,x=candidate.item(),task=0,new_rows=len(x)+1,score=score.item()))
    return results


def ensemble_demo():
    try:
        from robotorchan.optim.transfer.rgpe_sequential import propose_rgpe_candidate
    except ModuleNotFoundError as err:
        if err.name!='robotorchan':
            raise
        return {'optional_robotorchan':'not installed'}
    torch.manual_seed(20)
    base=GRID[::5]
    source=[fit(base,reward(base,.39)),fit(base,-reward(base,.39))]
    xs=GRID[[4,12,23,34,45]]
    ys=reward(xs,.34)
    log=[]
    for n in range(2):
        candidate,w=propose_rgpe_candidate(source,xs,ys,BOUNDS,n_bootstrap=48,
                                           raw_samples=24,num_restarts=3,seed=8+n)
        assert candidate.shape==(1,1) and torch.isclose(w.sum(),w.new_tensor(1.))
        xs=torch.cat((xs,candidate))
        ys=torch.cat((ys,reward(candidate,.34)))
        log.append(dict(x=candidate.item(),weights=w.tolist(),target_rows=len(xs)))
    return log


def taf_demo():
    try:
        from robotorchan.optim.transfer.taf_joint import qTransferAcquisitionFunction
        from robotorchan.optim.transfer.taf_sequential import propose_taf_candidate
    except ModuleNotFoundError as err:
        if err.name!='robotorchan':
            raise
        return {'optional_robotorchan':'not installed'}
    torch.manual_seed(21)
    levels=torch.tensor([0.,1.],dtype=T)
    bounds=torch.tensor([[0.,0.],[1.,1.]],dtype=T)
    assignments=[{1:0.},{1:1.}]
    def answer(x,shift=0.):
        return reward(x[:,:1],.34+shift)+(x[:,1:2]-.5)*(x[:,:1]-.25)*.3
    base=torch.cartesian_prod(GRID[::10].ravel(),levels)
    src=MixedSingleTaskGP(base,answer(base,.04),cat_dims=[1],train_Yvar=torch.full((len(base),1),.002,dtype=T))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(src.likelihood,src),optimizer_kwargs={'options':{'maxiter':45}})
    x=base[[0,3,4,7,8,11]]
    y=answer(x)
    results=[]
    for strategy,q in [('sequential',1),('sequential',2),('joint',2)]:
        weights=torch.tensor([.35,.65],dtype=T)
        if strategy=='joint':
            # Enumerate joint mixed batches on a grid. BoTorch's q>1
            # optimize_acqf_mixed uses pending points and greedy optimization.
            target=MixedSingleTaskGP(x,y,cat_dims=[1],train_Yvar=torch.full_like(y,.002))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(target.likelihood,target),
                             optimizer_kwargs={'options':{'maxiter':45}})
            joint=qTransferAcquisitionFunction([src],target,weights,best_f=y.max().item(),mc_samples=32)
            lattice=torch.cartesian_prod(GRID[::5].ravel(),levels)
            pairs=lattice[torch.combinations(torch.arange(len(lattice)),r=2)]
            with torch.no_grad():
                values=joint(pairs)
            assert values.shape==(len(pairs),) and torch.isfinite(values).all()
            candidate=pairs[values.argmax()]
        else:
            candidate=propose_taf_candidate([src],x,y,bounds,weights,raw_samples=24,
                         num_restarts=2,seed=12,q=q,batch_strategy=strategy,
                         mc_samples=32,cat_dims=[1],fixed_features_list=assignments)
        assert candidate.shape==(q,2) and torch.isfinite(candidate).all()
        assert ((candidate[:,0]>=0)&(candidate[:,0]<=1)).all() and torch.isin(candidate[:,1],levels).all()
        x=torch.cat((x,candidate))
        y=torch.cat((y,answer(candidate)))
        results.append(dict(strategy=strategy if strategy!='joint' else 'joint finite enumeration',q=q,candidates=candidate.tolist(),target_rows=len(x)))
    return results


class WeightedLogEI(AcquisitionFunction):
    def __init__(self,model,incumbent,locations,strength):
        super().__init__(model)
        self.log_ei=LogExpectedImprovement(model,best_f=incumbent)
        self.register_buffer('locations',locations)
        self.strength=strength

    def forward(self,x):
        distance=(x[...,0,0,None]-self.locations)/.075
        prior=torch.exp(-.5*distance.square()).mean(dim=-1)+.025
        return self.log_ei(x)+self.strength*prior.log()


def meta_demo():
    torch.manual_seed(22)
    _,prior,_=meta_fit()
    # Smooth draws from the finite learned location prior for continuous candidate optimization.
    prior_tensor=torch.as_tensor(prior,dtype=T)
    locations=GRID[torch.multinomial(prior_tensor,64,replacement=True),0]
    x=GRID[[3,14,31,44]]
    y=reward(x)
    log=[]
    for t in range(2):
        model=fit(x,y)
        acq=WeightedLogEI(model,y.max(),locations,.75/(t+1))
        candidate,value=optimize_acqf(acq,BOUNDS,q=1,num_restarts=3,raw_samples=24)
        assert torch.isfinite(value).all()
        x=torch.cat((x,candidate))
        y=torch.cat((y,reward(candidate)))
        log.append(dict(x=candidate.item(),score=value.item(),target_rows=len(x)))
    return log
