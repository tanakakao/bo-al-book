"""Small end-to-end examples using public BoTorch and optional robotorchan interfaces."""
import numpy as np
import torch
from botorch.acquisition.analytic import LogExpectedImprovement, UpperConfidenceBound
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.acquisition.utils import project_to_target_fidelity
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP, SingleTaskMultiFidelityGP
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

import contextual_common as lab

DTYPE = torch.double
BOUNDS = torch.tensor([[0.,0.],[1.,1.]], dtype=DTYPE)


def tensor(z):
    return torch.as_tensor(z, dtype=DTYPE)


def fit(X, Y, fidelity=False):
    model = (SingleTaskMultiFidelityGP(X,Y,data_fidelities=[2]) if fidelity
             else SingleTaskGP(X,Y,train_Yvar=torch.full_like(Y,.0025)))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),optimizer_kwargs={'options':{'maxiter':45}})
    return model


def observed(X):
    return tensor(lab.truth(X.detach().numpy())).unsqueeze(-1)


def initial():
    X=tensor(lab.grid([.12,.45,.78],[.10,.45,.85]))
    return X,observed(X)


def check(candidates, contexts):
    assert candidates.shape==(len(contexts),2)
    torch.testing.assert_close(candidates[:,1],tensor(contexts))
    assert candidates[:,0].ge(0).all() and candidates[:,0].le(1).all()


def single_demo():
    torch.manual_seed(25)
    X,Y=initial()
    rows=[]
    for c in (.22,.67):
        model=fit(X,Y)
        acq=UpperConfidenceBound(model,beta=1.65**2)
        x,v=optimize_acqf(acq,BOUNDS,q=1,num_restarts=4,raw_samples=32,fixed_features={1:c})
        check(x,[c])
        y=observed(x)
        X,Y=torch.cat([X,x]),torch.cat([Y,y])
        rows.append({'context':c,'x':x[0,0].item(),'response':y.item(),'acq':v.item(),'count':len(X)})
    assert torch.isfinite(fit(X,Y).posterior(X[-2:]).mean).all()
    return rows


def batch_demo():
    torch.manual_seed(26)
    X,Y=initial()
    c=.58
    gp=fit(X,Y)
    with torch.no_grad():
        best=gp.posterior(tensor(lab.grid(lab.A,[c]))).mean.max().item()
    acq=qLogExpectedImprovement(gp,best_f=best,sampler=SobolQMCNormalSampler(torch.Size([48]),seed=27))
    joint,v=optimize_acqf(acq,BOUNDS,q=3,num_restarts=4,raw_samples=32,fixed_features={1:c})
    check(joint,[c]*3)
    X,Y=torch.cat([X,joint]),torch.cat([Y,observed(joint)])
    gp=fit(X,Y)
    contexts=[.14,.63,.94]
    separate=torch.cat([optimize_acqf(UpperConfidenceBound(gp,beta=2),BOUNDS,q=1,
                                      num_restarts=3,raw_samples=24,fixed_features={1:c})[0]
                        for c in contexts])
    check(separate,contexts)
    X,Y=torch.cat([X,separate]),torch.cat([Y,observed(separate)])
    assert torch.isfinite(fit(X,Y).posterior(separate).mean).all()
    return dict(joint=joint.detach().tolist(),joint_value=v.item(),separate=separate.detach().tolist(),count=len(X))


def robot_demo():
    from robotorchan.optim import ContextualOptimizer
    from robotorchan.optim.contextual_policy import expected_policy_value
    torch.manual_seed(28)
    X,Y=initial()
    gp=fit(X,Y)
    opp=ContextualOptimizer(decision_indices=[0],context_indices=[1],bounds=BOUNDS)
    c=.54
    with torch.no_grad():
        best=gp.posterior(tensor(lab.grid(lab.A,[c]))).mean.max().item()
    x,v=opp.optimize(acq_function=LogExpectedImprovement(gp,best_f=best),context=tensor([c]),
                     q=1,num_restarts=3,raw_samples=24)
    check(x,[c])
    torch.testing.assert_close(opp.extract_decisions(x),x[:,:1])
    X,Y=torch.cat([X,x]),torch.cat([Y,observed(x)])
    assert torch.isfinite(fit(X,Y).posterior(x).mean).all()
    values=tensor([[.9,.4],[.7,.7]])
    result=expected_policy_value(values,tensor([.8,.2]))
    torch.testing.assert_close(result,tensor([.8,.7]))
    return dict(context=c,decision=x[0,0].item(),value=v.item(),count=len(X),weighted=result.tolist())


def mf_demo():
    torch.manual_seed(29)
    phase,initial_x,initial_y,*_=lab.task27(0)
    low=np.array([[.2,.05,0.],[.45,.50,0.],[.70,.95,0.]])
    X=tensor(np.vstack([initial_x,low]))
    Y=tensor(np.r_[initial_y,lab.objective27(low,phase)]).unsqueeze(-1)
    gp=fit(X,Y,fidelity=True)
    c=.50
    Z=tensor(np.array([(x,c,s) for s in (0,1) for x in lab.A27]))
    target=project_to_target_fidelity(Z[:len(lab.A27)],d=3,target_fidelities={2:1.})
    torch.testing.assert_close(target[:,1],torch.full_like(target[:,1],c))
    torch.testing.assert_close(target[:,2],torch.ones_like(target[:,2]))
    with torch.no_grad():
        joint=gp.posterior(torch.cat([target,Z]))
        k=len(target)
        m=joint.mean.squeeze(-1)
        K=joint.mvn.covariance_matrix
        noisier=gp.posterior(Z,observation_noise=True).variance.squeeze(-1)
        direction=K[:k,k:]/noisier.sqrt()
        hypothetical=m[:k,None,None]+direction[:,:,None]*tensor(np.sqrt(2)*lab.GH_X)
        gain=hypothetical.max(dim=0).values @ tensor(lab.GH_W/np.sqrt(np.pi))-m[:k].max()
        index=int((gain/tensor(lab.SELECTION_COST)[Z[:,2].long()]).argmax())
    x=Z[index:index+1]
    assert x[0,1].item()==c
    y=tensor(lab.objective27(x.numpy(),phase)).reshape(1,1)
    X,Y=torch.cat([X,x]),torch.cat([Y,y])
    updated=fit(X,Y,fidelity=True)
    with torch.no_grad():
        after=updated.posterior(target).mean.squeeze(-1)
    assert torch.isfinite(after).all()
    return dict(context=c,candidate=x[0].tolist(),high_recommendation=target[after.argmax()].tolist(),
                count=len(X),gain=gain[index].item())
