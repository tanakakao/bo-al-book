"""Dense, small-data examples for non-Gaussian GP likelihoods."""
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_solve, cholesky
from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_ndtr, logsumexp, ndtr, ndtri, softmax
from scipy.stats import qmc

from gp_basics import rbf


@dataclass(frozen=True)
class LatentFit:
    mean: np.ndarray
    covariance: np.ndarray
    iterations: int


def positive_solve(matrix, rhs):
    return cho_solve((cholesky(matrix, lower=True), True), rhs)


def bernoulli_terms(latent, y, link="probit"):
    sign = 2*y-1
    z = sign*latent
    if link == "logit":
        miss = expit(-z)
        return -np.logaddexp(0.,-z), sign*miss, miss*expit(z)
    if link != "probit":
        raise ValueError(link)
    logp = log_ndtr(z)
    ratio = np.exp(-.5*z**2-.5*np.log(2*np.pi)-logp)
    return logp, sign*ratio, ratio*(ratio+z)


def normal_log_interval(lower, upper):
    # Reflect right-tail intervals so the difference is between smaller CDFs.
    reflect = lower > 0
    hi = np.where(reflect, -lower, upper)
    lo = np.where(reflect, -upper, lower)
    upper_log, lower_log = log_ndtr(hi), log_ndtr(lo)
    return upper_log + np.log(-np.expm1(lower_log-upper_log))


def ordinal_terms(latent, y, thresholds):
    edges = np.r_[-np.inf, thresholds, np.inf]
    lo, hi = edges[y]-latent, edges[y+1]-latent
    value = normal_log_interval(lo, hi)
    common = .5*np.log(2*np.pi)
    a = np.exp(-.5*lo**2-common-value)
    b = np.exp(-.5*hi**2-common-value)
    score = a-b
    lower = np.where(np.isfinite(lo), lo, 0.)
    upper = np.where(np.isfinite(hi), hi, 0.)
    curvature = score**2 - (lower*a-upper*b)
    return value, score, np.maximum(curvature, 0.)


def ordinal_probability(mean, variance, thresholds):
    edges = np.r_[-np.inf, thresholds, np.inf]
    z = (edges[None,:]-mean[:,None])/np.sqrt(1.+variance[:,None])
    return np.exp(normal_log_interval(z[:,:-1], z[:,1:]))


def count_terms(f, y, exposure, dispersion=None):
    log_mu = f + np.log(exposure)
    if dispersion is None:
        mu = np.exp(log_mu)
        return y*log_mu-mu-gammaln(y+1), y-mu, mu
    r = dispersion
    z = log_mu-np.log(r)
    p = expit(z)
    logp = (gammaln(y+r)-gammaln(r)-gammaln(y+1)
            -r*np.logaddexp(0.,z)-y*np.logaddexp(0.,-z))
    return logp, y-(y+r)*p, (y+r)*p*expit(-z)


def laplace(gram, likelihood, attempts=50):
    """Damped Newton, accepting either diagonal or full likelihood curvature."""
    n = len(gram)
    eye = np.eye(n)
    lower = cholesky(gram, lower=True)
    whitened = np.zeros(n)
    for iteration in range(1, attempts+1):
        f = lower@whitened
        lp, d, w = likelihood(f)
        total = np.sum(lp)-.5*whitened@whitened
        gradient = lower.T@d-whitened
        product = w[:,None]*lower if w.ndim == 1 else w@lower
        hessian = eye+lower.T@product
        step = positive_solve(hessian,gradient)
        if max(abs(step)) < 2e-8:
            return LatentFit(f, lower@positive_solve(hessian,lower.T), iteration)
        scale = 1.
        while scale >= 2.**-22:
            proposal = whitened+scale*step
            candidate = np.sum(likelihood(lower@proposal)[0])-.5*proposal@proposal
            if np.isfinite(candidate) and candidate >= total-1e-12:
                whitened = proposal
                break
            scale *= .5
        else:
            raise RuntimeError("Newton line search did not improve")
    raise RuntimeError("Newton iteration limit")


def marginal_latent(gram, cross, diagonal, fit):
    weights = positive_solve(gram, cross)
    mean = weights.T @ fit.mean
    variance = diagonal-np.sum(weights*cross,axis=0)+np.sum(weights*(fit.covariance@weights),axis=0)
    if np.min(variance)<-1e-8:
        raise ValueError("negative predictive variance beyond rounding error")
    return mean, np.maximum(variance,0.)


def binary_probability(mean, variance, link="probit", order=32):
    if link=="probit":
        return ndtr(mean/np.sqrt(1.+variance))
    if link!="logit":
        raise ValueError(link)
    nodes, weights = hermgauss(order)
    return expit(mean[:,None]+np.sqrt(2.*variance[:,None])*nodes) @ (weights/np.sqrt(np.pi))


def gp_marginals(x, y, query, mode, thresholds=None, exposure=None, dispersion=None, length=.28, scale=1.7):
    gram = rbf(x,x,length,scale)+1e-7*np.eye(len(x))
    cross = rbf(x,query,length,scale)
    if mode in ("logit","probit"):
        def terms(f):
            return bernoulli_terms(f,y,mode)
    elif mode=="ordinal":
        def terms(f):
            return ordinal_terms(f,y,thresholds)
    elif mode=="count":
        def terms(f):
            return count_terms(f,y,exposure,dispersion)
    else:
        raise ValueError(mode)
    fit = laplace(gram,terms)
    mean,var = marginal_latent(gram,cross,np.full(len(query),scale**2),fit)
    return mean,var,fit.iterations


def softmax_terms(f, y, dimension):
    logits = np.column_stack([f.reshape(len(y),dimension),np.zeros(len(y))])
    logp = logits-logsumexp(logits,axis=1,keepdims=True)
    p = np.exp(logp[:,:dimension])
    d = (y[:,None]==np.arange(dimension))-p
    blocks = np.eye(dimension)[None,:,:]*p[:,:,None]-p[:,:,None]*p[:,None,:]
    w = np.zeros((len(f),len(f)))
    for i,block in enumerate(blocks):
        offset = i*dimension
        w[offset:offset+dimension,offset:offset+dimension] = block
    return logp[np.arange(len(y)),y], d.ravel(), w


def softmax_integral(mean, covariance, power=9, seed=118):
    d = mean.shape[1]
    normals = ndtri(qmc.Sobol(d,scramble=True,seed=seed).random_base2(power))
    lower = np.linalg.cholesky(covariance+1e-10*np.eye(d)[None,:,:])
    values = mean[None,:,:]+np.einsum("mij,sj->smi",lower,normals)
    padded = np.concatenate((values,np.zeros((*values.shape[:2],1))),axis=2)
    return softmax(padded,axis=2).mean(axis=0)


def softmax_gp(x,y,query,classes=3,length=.26,scale=1.65,power=9):
    d = classes-1
    input_gram = rbf(x,x,length,scale)+1e-7*np.eye(len(x))
    contrasts = np.eye(d)+np.ones((d,d))
    gram = np.kron(input_gram,contrasts)
    fit = laplace(gram,lambda f:softmax_terms(f,y,d))
    cross = rbf(x,query,length,scale)
    weights = positive_solve(input_gram,cross)
    mean = weights.T @ fit.mean.reshape(len(x),d)
    conditional = scale**2 - np.sum(weights*cross,axis=0)
    blocks = fit.covariance.reshape(len(x),d,len(x),d)
    cov = conditional[:,None,None]*contrasts[None,:,:]+np.einsum("nm,naob,om->mab",weights,blocks,weights)
    cov = .5*(cov+cov.swapaxes(-1,-2))
    return softmax_integral(mean,cov,power),mean,cov,fit.iterations


def noisy_binary_probability(clean, false_pos, false_neg):
    return false_pos+(1.-false_pos-false_neg)*clean
