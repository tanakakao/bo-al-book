"""BoTorch and optionally robotorchan public API demonstrations (CPU, double)."""
import itertools, numpy as np, torch
from botorch.models import MixedSingleTaskGP, SingleTaskGP
from botorch.models.transforms import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.optim import optimize_acqf, optimize_acqf_mixed, optimize_acqf_mixed_alternating, optimize_acqf_discrete
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from mixed_common import *
torch.set_num_threads(1)
def ten(x):return torch.tensor(x,dtype=torch.double)
def fit(X,Y,cat=None,model_cls=None):
    model_cls=model_cls or (MixedSingleTaskGP if cat is not None else SingleTaskGP)
    kw={} if cat is None else {'cat_dims':cat}
    gp=model_cls(X,Y,train_Yvar=torch.full_like(Y,1e-5),outcome_transform=Standardize(m=1),**kw)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood,gp),optimizer_kwargs={'options':{'maxiter':60}})
    return gp
def initial(stage,n0,seed):
    data,truth,*_=setup(stage)
    ids=np.random.default_rng(seed).choice(len(data),n0,replace=False)
    return ten(data[ids]),ten(truth[ids,None])
def update(X,Y,x,obj):
    y=ten(obj(x.detach().cpu().numpy())).reshape(-1,1)
    return torch.cat([X,x.detach()]),torch.cat([Y,y])
def same_row(x,X):
    return bool(torch.any(torch.all(torch.isclose(x[:,None,:],X[None,:,:],atol=1e-8,rtol=0),dim=-1)))
def categorical_demo(seed=0,steps=3):
    torch.manual_seed(seed);X,Y=initial('N06',8,seed)
    bounds=ten([[0,0,0],[1,1,2]]);configs=[{1:float(i),2:float(c)} for i,c in itertools.product(np.linspace(0,1,4),range(3))]
    hist=[{'t':0,'best':float(Y.max())}]
    for t in range(steps):
        gp=fit(X,Y,[2]);acq=LogExpectedImprovement(gp,best_f=Y.max())
        x,val=optimize_acqf_mixed(acq,bounds,q=1,num_restarts=3,raw_samples=48,fixed_features_list=configs,options={'maxiter':50})
        assert any(abs(float(x[0,1])-j)<1e-8 for j in np.linspace(0,1,4)) and float(x[0,2]).is_integer()
        X,Y=update(X,Y,x,cat_objective);hist.append({'t':t+1,'best':float(Y.max()),'candidate':x.tolist(),'log_ei':float(val)})
    return hist
def mixed_demo(seed=1):
    torch.manual_seed(seed);X,Y=initial('N08',12,seed)
    b=ten([[0,0,0,0],[1,1,1,2]])
    cons=[(torch.tensor([0,1]),ten([-1,-1]),-1.4)]
    cfg=[{2:float(j),3:float(c)} for j,c in itertools.product([0,.5,1],range(3))]
    gp=fit(X,Y,[3]);a=LogExpectedImprovement(gp,best_f=Y.max())
    x,v=optimize_acqf_mixed(a,b,q=1,num_restarts=3,raw_samples=32,fixed_features_list=cfg,inequality_constraints=cons,options={'maxiter':40})
    x2,v2=optimize_acqf_mixed_alternating(a,b,discrete_dims={2:[0,.5,1]},cat_dims={3:[0,1,2]},q=1,num_restarts=3,raw_samples=48,inequality_constraints=cons,options={'maxiter_alternating':8,'maxiter_discrete':8,'maxiter_continuous':25})
    # q=3 mixed enumeration runs greedy conditional acquisition, not joint category assignment enumeration
    aq=qLogExpectedImprovement(gp,best_f=Y.max(),sampler=SobolQMCNormalSampler(torch.Size([64]),seed=seed))
    x3,v3=optimize_acqf_mixed(aq,b,q=3,num_restarts=2,raw_samples=24,fixed_features_list=cfg,inequality_constraints=cons,options={'maxiter':40})
    # On the same finite shortlist, independently compare greedy set construction and joint enumeration.
    data,truth,*_=setup('N08');C=ten(data)
    with torch.no_grad():sc=a(C[:,None,:]); top=C[sc.topk(8).indices]
    with torch.no_grad():
        sets=torch.stack([top[list(i)] for i in itertools.combinations(range(8),3)])
        vs=aq(sets);joint=sets[vs.argmax()]
        ids=[]
        for _ in range(3):
            possible=[[*(ids),i] for i in range(8) if i not in ids]
            scores=aq(torch.stack([top[k] for k in possible]));ids=possible[int(scores.argmax())]
        greedy=top[ids];gv=float(aq(greedy.unsqueeze(0)));jv=float(vs.max())
    assert jv>=gv-1e-7
    candidates={'enum_cont':x,'alternating_cont':x2,'greedy_q3_cont':x3,'joint_shortlist_q3':joint,'greedy_shortlist_q3':greedy}
    h={}
    for name,cand in candidates.items():
        zz=cand.detach().numpy()
        assert np.all(zz[:,0]+zz[:,1]<=1.4+1e-6) and np.all(np.isin(zz[:,2],[0,.5,1])) and np.all(np.isin(zz[:,3],[0,1,2]))
        h[name]={'candidate':zz.tolist(),'observed':mixed_objective(zz).tolist(),'best_after':float(max(float(Y.max()),mixed_objective(zz).max())),'unique':int(len(np.unique(np.round(zz,10),axis=0)))}
    h['acq']={'enum':float(v),'alternating':float(v2),'joint_shortlist':jv,'greedy_shortlist':gv}
    # Evaluate/append each sequentially proposed batch point and refit once.
    Xn,Yn=update(X,Y,x3,mixed_objective);fitted=fit(Xn,Yn,[3]);h['updated_n']=len(Xn)
    h['updated_prediction']=float(fitted.posterior(x3[:1]).mean.detach().item())
    return h
def simplex_demo(seed=2,steps=3):
    torch.manual_seed(seed);X,Y=initial('N09a',10,seed)
    b=ten([[0]*3,[1]*3]);eq=[(torch.arange(3),ten([1]*3),1.)];hist=[{'t':0,'best':float(Y.max())}]
    for t in range(steps):
        gp=fit(X,Y);a=LogExpectedImprovement(gp,best_f=Y.max())
        x,v=optimize_acqf(a,b,q=1,num_restarts=3,raw_samples=48,equality_constraints=eq,options={'maxiter':60})
        assert torch.all(x>=-1e-7) and abs(float(x.sum())-1)<1e-6
        X,Y=update(X,Y,x,simplex_obj);hist.append({'t':t+1,'candidate':x.tolist(),'best':float(Y.max()),'log_ei':float(v),'sum_error':abs(float(x.sum())-1)})
    return hist
def encode(X):
    return torch.cat([X,(X[:,:6]>1e-8).to(X)],dim=1)
def material_demo(seed=3,steps=2):
    torch.manual_seed(seed);X,Y=initial('N09b',12,seed)
    hist=[{'t':0,'best':float(Y.max())}]
    for t in range(steps):
        model=fit(encode(X),Y,list(range(7,13)));a=LogExpectedImprovement(model,best_f=Y.max())
        trials=[]
        for k in (2,3):
            for support in itertools.combinations(range(6),k):
                lo=np.zeros(13);hi=np.ones(13)
                lo[list(support)]=.2;hi[list(support)]=.8
                b=ten(np.stack([lo,hi]))
                fix={i:0. for i in range(6) if i not in support}
                fix.update({7+i:float(i in support) for i in range(6)})
                eq=[(torch.tensor(list(support)),ten(np.ones(k)),1.)]
                cand,val=optimize_acqf(a,b,q=1,num_restarts=2,raw_samples=20,fixed_features=fix,equality_constraints=eq,options={'maxiter':40,'batch_limit':2})
                c=cand.detach().numpy()[0];assert validate_material(c[None,:7])[0],c
                assert np.array_equal(c[7:],(c[:6]>1e-8).astype(float))
                trials.append({'support':list(support),'candidate':c.tolist(),'log_ei':float(val),'sum_error':float(abs(c[:6].sum()-1))})
        winner=max(trials,key=lambda r:r['log_ei']);xx=ten(winner['candidate'][:7]).reshape(1,7)
        X,Y=update(X,Y,xx,composition_obj)
        hist.append({'t':t+1,'best':float(Y.max()),'winner':winner,'supports':trials,'evaluated_y':float(Y[-1])})
    return hist
def robotorchan_demo(stage,seed=4,steps=3):
    # Module names documented in the existing repository; no modification of the library.
    from robotorchan.models.standard import BOCSSurrogate, COMBOSurrogate
    from robotorchan.models import MixedSingleTaskGP as RMixed
    import robotorchan
    torch.manual_seed(seed);data,truth,*_=setup(stage);X,Y=initial(stage,8,seed);C=ten(data)
    h=[]
    for t in range(steps):
        if stage=='N07a':model=BOCSSurrogate(X,Y,prior_precision=2.,noise_variance=1e-5);model.fit()
        elif stage=='N07b':
            model=COMBOSurrogate(X,Y,train_Yvar=torch.full_like(Y,1e-5))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),optimizer_kwargs={'options':{'maxiter':40}})
        else:model=fit(X,Y,[2],model_cls=RMixed)
        a=LogExpectedImprovement(model,best_f=Y.max())
        x,v=optimize_acqf_discrete(a,q=1,choices=C,X_avoid=X)
        k=int(torch.argmin(torch.sum((C-x)**2,dim=1)));assert torch.allclose(C[k],x.flatten())
        assert not same_row(x,X)
        X=torch.cat([X,x]);Y=torch.cat([Y,ten([[truth[k]]])])
        h.append({'t':t+1,'candidate':x.tolist(),'log_ei':float(v),'best':float(Y.max())})
    return h
