"""Library examples for the Part V exercises."""
import torch
from botorch.acquisition.monte_carlo import qSimpleRegret
from botorch.acquisition.risk_measures import CVaR
from botorch.fit import fit_gpytorch_mll
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.input import InputPerturbation
from botorch.sampling import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood

from evaluation_botorch import fit
from safety_robust_common import DRO_X, P0, dro_truth, safe_truth, tv_extreme

T=torch.double


def screening_demo():
    try:
        from robotorchan.optim import propose_safe_expansion
        from robotorchan.semantics import ContinuousConstraint
        from robotorchan.semantics import ConstraintDirection
        from robotorchan.semantics import safety_confidence_bounds
    except ModuleNotFoundError as err:
        if err.name!='robotorchan':
            raise
        return {'optional_robotorchan':'not installed'}
    X=torch.tensor([[.06],[.12],[.19],[.29]],dtype=T)
    losses=torch.as_tensor(safe_truth(X.ravel().numpy())[1:].T,dtype=T)
    model=ModelListGP(*[fit(X,losses[:,j:j+1]) for j in range(2)])
    constraints=[ContinuousConstraint(j,0.,ConstraintDirection.GREATER_THAN_OR_EQUAL) for j in range(2)]
    candidate,score=propose_safe_expansion(model,torch.tensor([[0.],[1.]],dtype=T),constraints,
                                           beta=9.,num_samples=256,seed=5)
    margins,flag=safety_confidence_bounds(model,candidate,constraints,beta=9.)
    assert flag.all() and torch.isfinite(score).all()
    outcome=safe_truth(candidate.ravel().numpy())[1:].T
    revised_x=torch.cat((X,candidate))
    revised_y=torch.cat((losses,torch.as_tensor(outcome,dtype=T)))
    updated=ModelListGP(*[fit(revised_x,revised_y[:,j:j+1]) for j in range(2)])
    assert torch.isfinite(updated.posterior(revised_x).mean).all()
    return {'candidate':candidate.item(),'model_margins':margins.flatten().tolist(),
            'synthetic_truth':outcome.ravel().tolist(),'training_rows_after':len(revised_x)}


def risk_contract():
    values=torch.tensor([0.,2.,2.,5.,5.],dtype=T)
    result={'botorch':CVaR(alpha=.8,n_w=5)(values[:,None]).item()}
    try:
        from robotorchan.objectives import CVaR as EmpiricalCVaR
    except ModuleNotFoundError as err:
        if err.name!='robotorchan':
            raise
    else:
        result['robotorchan']=EmpiricalCVaR(alpha=.8)(values).item()
    return result


def perturbation_demo():
    torch.manual_seed(17)
    from safety_robust_common import robust_truth
    def response(X):
        return torch.as_tensor(robust_truth(X.detach().cpu().numpy()),dtype=T)
    perturbations=torch.tensor([-.10,-.05,-.05,0.,0.,0.,0.,.05,.05,.10],dtype=T)[:,None]
    x=torch.tensor([[.08],[.19],[.33],[.51],[.66],[.74],[.87],[.95]],dtype=T)
    y=response(x)
    candidates=torch.linspace(.10,.9,33,dtype=T)[:,None,None]
    rng=torch.Generator().manual_seed(14)
    history=[]
    for step in range(3):
        transform=InputPerturbation(perturbations,transform_on_train=False)
        model=SingleTaskGP(x,y,train_Yvar=torch.full_like(y,.000625),input_transform=transform)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),optimizer_kwargs={'options':{'maxiter':55}})
        posterior=model.posterior(candidates[:2])
        assert posterior.mean.shape==(2,10,1)
        if step==2:
            break
        objective=CVaR(alpha=.81,n_w=10)
        sampler=SobolQMCNormalSampler(torch.Size([128]),seed=21+step)
        acquisition=qSimpleRegret(model,sampler=sampler,objective=objective)
        with torch.no_grad():
            utility=acquisition(candidates)
        assert utility.shape==(33,) and torch.isfinite(utility).all()
        index=utility.argmax().item()
        nominal=candidates[index]
        offset=perturbations[torch.randint(10,(),generator=rng)]
        realized=nominal+offset
        x=torch.cat((x,realized))
        y=torch.cat((y,response(realized)))
        history.append({'design':nominal.item(),'realized':realized.item(),'score':utility[index].item()})
    return {'candidates':history,'updated_training_rows':len(x),'n_scenarios':10,
            'tail_samples':10-objective.alpha_idx}


def environment_demo():
    # Ordered environment intensity is encoded on [0,1] for this separate public GP example.
    torch.manual_seed(18)
    truth,margin=dro_truth()
    n,m=truth.shape
    levels=torch.linspace(0,1,m,dtype=T)
    all_x=torch.cartesian_prod(torch.as_tensor(DRO_X,dtype=T),levels)
    initial=torch.arange(0,n*m,8)
    y=torch.as_tensor(truth.ravel(),dtype=T)[:,None]
    model=fit(all_x[initial],y[initial])
    with torch.no_grad():
        posterior=model.posterior(all_x)
        values=posterior.mean.reshape(n,m).numpy()
    chosen=int(tv_extreme(values,P0,.16).argmax())
    # Evaluate a single realized environment and fit again. This example uses only the objective.
    observed=chosen*m+2
    indices=torch.cat((initial,torch.tensor([observed])))
    updated=fit(all_x[indices],y[indices])
    assert torch.isfinite(updated.posterior(all_x).mean).all()
    return {'x':float(DRO_X[chosen]),'environment_index':2,'updated_rows':int(len(indices))}
