"""Two-dimensional probit reference: quadrature, EP, VI and MCMC."""
import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cholesky
from scipy.optimize import minimize
from scipy.special import log_ndtr, logsumexp, ndtr

from non_gaussian import LatentFit, bernoulli_terms, binary_probability, laplace, marginal_latent, positive_solve


GRAM=np.array([[4.,2.8],[2.8,4.]])
LABELS=np.array([1,0])
CROSS=np.array([[2.1],[1.1]])
TEST_VARIANCE=4.


def reference(order=80):
    nodes, weights = hermgauss(order)
    sites=np.array(np.meshgrid(nodes,nodes,indexing="ij")).reshape(2,-1).T
    draws=np.sqrt(2.)*sites @ cholesky(GRAM,lower=True).T
    log_w=np.log(np.outer(weights,weights).ravel()/np.pi)+log_ndtr(draws*[1.,-1.]).sum(axis=1)
    log_z=logsumexp(log_w)
    weight=np.exp(log_w-log_z)
    covariate=positive_solve(GRAM,CROSS)[:,0]
    conditional=TEST_VARIANCE-float(CROSS[:,0]@covariate)
    prob=float(weight@ndtr((draws@covariate)/np.sqrt(1.+conditional)))
    mean=weight@draws
    covariance=(draws-mean).T @ ((draws-mean)*weight[:,None])
    return mean,covariance,prob,float(log_z)


def expectation_propagation(gram,y):
    precision=positive_solve(gram,np.eye(len(gram)))
    tau,nu=np.zeros(len(y)),np.zeros(len(y))
    for sweep in range(1,151):
        prev=np.r_[tau,nu].copy()
        for i,target in enumerate(y):
            cov=positive_solve(precision+np.diag(tau),np.eye(len(y)))
            mu=cov@nu
            v=1./(1./cov[i,i]-tau[i])
            centre=v*(mu[i]/cov[i,i]-nu[i])
            sign=2*target-1
            z=sign*centre/np.sqrt(1.+v)
            ratio=np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_ndtr(z))
            tilted_mean=centre+sign*v/np.sqrt(1.+v)*ratio
            tilted_var=v-v*v/(1.+v)*ratio*(ratio+z)
            tau[i]=.5*tau[i]+.5*(1./tilted_var-1./v)
            nu[i]=.5*nu[i]+.5*(tilted_mean/tilted_var-centre/v)
        if np.max(abs(np.r_[tau,nu]-prev))<1e-9:
            cov=positive_solve(precision+np.diag(tau),np.eye(len(y)))
            return LatentFit(cov@nu,cov,sweep)
    raise RuntimeError("EP sites did not settle")


def gaussian_vi(gram,y,order=48):
    precision=positive_solve(gram,np.eye(2))
    prior_det=np.linalg.slogdet(gram)[1]
    nodes,w=hermgauss(order)
    weights=w/np.sqrt(np.pi)

    def unpack(z):
        return z[:2],np.array([[np.exp(z[2]),0.],[z[3],np.exp(z[4])]])

    def negative_elbo(z):
        mean,lower=unpack(z)
        cov=lower@lower.T
        marginal=mean[:,None]+np.sqrt(2.*cov.diagonal())[:,None]*nodes
        expected=(log_ndtr((2*y[:,None]-1)*marginal)@weights).sum()
        kl=.5*(np.trace(precision@cov)+mean@precision@mean-2+prior_det-2*(z[2]+z[4]))
        return kl-expected

    fit=minimize(negative_elbo,np.zeros(5),method="L-BFGS-B",
                 bounds=[(None,None),(None,None),(-7,4),(None,None),(-7,4)],
                 options={"ftol":1e-13,"gtol":1e-6})
    if not fit.success:
        raise RuntimeError(fit.message)
    mean,lower=unpack(fit.x)
    return LatentFit(mean,lower@lower.T,fit.nit),float(-fit.fun)


def elliptical_chains(draws=4000,burn=500):
    prior=cholesky(GRAM,lower=True)
    chains=[]
    for seed in (311,312,313,314):
        rng=np.random.default_rng(seed)
        current=prior@rng.standard_normal(2)
        output=[]
        for t in range(draws+burn):
            threshold=log_ndtr(current*[1.,-1.]).sum()+np.log(rng.uniform())
            direction=prior@rng.standard_normal(2)
            angle=rng.uniform(0.,2*np.pi)
            left,right=angle-2*np.pi,angle
            for _ in range(4096):
                proposal=current*np.cos(angle)+direction*np.sin(angle)
                if log_ndtr(proposal*[1.,-1.]).sum()>threshold:
                    current=proposal
                    break
                if angle<0:
                    left=angle
                else:
                    right=angle
                angle=rng.uniform(left,right)
            else:
                raise RuntimeError("elliptical slice bracket did not accept")
            if t>=burn:
                output.append(current.copy())
        chains.append(output)
    return np.asarray(chains)


def run_reference():
    mean,cov,prob,log_evidence=reference()
    fine=reference(104)
    assert np.max(abs(mean-fine[0]))<5e-6 and abs(prob-fine[2])<5e-6
    vi,elbo=gaussian_vi(GRAM,LABELS)
    approximations={"Laplace":laplace(GRAM,lambda f:bernoulli_terms(f,LABELS)),
                    "EP":expectation_propagation(GRAM,LABELS),"VI":vi}
    rows=[]
    for name,fit in approximations.items():
        m,v=marginal_latent(GRAM,CROSS,np.array([TEST_VARIANCE]),fit)
        rows.append({"method":name,"f1_mean":float(fit.mean[0]),"f1_variance":float(fit.covariance[0,0]),
                     "probability":float(binary_probability(m,v)[0]),"iterations":fit.iterations})
    chains=elliptical_chains()
    flattened=chains.reshape(-1,2)
    cond=positive_solve(GRAM,CROSS)[:,0]
    samples=ndtr((flattened@cond)/np.sqrt(1.+TEST_VARIANCE-CROSS[:,0]@cond))
    from inference import diagnostics
    checks=[diagnostics(chains[:,:,axis]) for axis in (0,1)]
    rows.extend([{"method":"MCMC","f1_mean":float(flattened[:,0].mean()),"f1_variance":float(flattened[:,0].var()),
                  "probability":float(samples.mean()),"iterations":chains.shape[0]*chains.shape[1]},
                 {"method":"Quadrature","f1_mean":float(mean[0]),"f1_variance":float(cov[0,0]),
                  "probability":prob,"iterations":80**2}])
    assert abs(samples.mean()-prob)<.015 and elbo<=log_evidence+1e-8
    return rows,{"quadrature_log_evidence":log_evidence,"vi_elbo":elbo,
                 "quadrature_order_check_max_prob_abs":abs(prob-fine[2]),
                 "chains":checks,"draws_per_chain":chains.shape[1],"burn_in":500},approximations
