"""CPU executions of public BoTorch models used in N16–N18."""
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import MultiTaskGP, KroneckerMultiTaskGP, SingleTaskMultiFidelityGP
from botorch.models.latent_kronecker_gp import LatentKroneckerGP
from gpytorch import settings
from gpytorch.mlls import ExactMarginalLogLikelihood


def tensor(a):
    return torch.as_tensor(a,dtype=torch.double)


def fit(model, iterations=70):
    mll = ExactMarginalLogLikelihood(model.likelihood,model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options":{"maxiter":iterations}})
    return model.eval()


def long_example(data):
    train = np.column_stack((data.x,data.task))
    model = fit(MultiTaskGP(tensor(train), tensor(data.y[:,None]), task_feature=1,
                            train_Yvar=tensor(data.train_variance[:,None]), output_tasks=[0,1]))
    with torch.no_grad():
        posterior = model.posterior(tensor([[.13],[.52],[.84]]))
        samples = posterior.rsample(torch.Size([4]))
    return posterior.mean,posterior.variance,samples


def aligned_example(data):
    q = tensor([[.24],[.75]])
    model = fit(KroneckerMultiTaskGP(tensor(data["x"][:,None]), tensor(data["y"]),rank=2))
    with torch.no_grad():
        posterior = model.posterior(q)
        samples = posterior.rsample(torch.Size([4]))
    return posterior.mean,posterior.variance,samples


def masked_example(data):
    axis = (data["wavelengths"]-950.)/300
    values = np.where(data["band"],data["y"],np.nan)
    model = LatentKroneckerGP(tensor(data["x"][:,None]),tensor(axis[:,None]),tensor(values))
    # A CPU dense solve for a very small masked model. Use iterative solves
    # separately to verify the public context manager after fitting.
    fit(model, iterations=50)
    with torch.no_grad():
        query = tensor([[.24],[.75]])
        with settings.fast_computations(covar_root_decomposition=False, log_prob=False, solves=False):
            reference = model.posterior(query).mean.clone()
        model.train()
        model.eval()
        with (model.use_iterative_methods(tol=2e-5, max_iter=2000),
              settings.max_cholesky_size(0), settings.eval_cg_tolerance(2e-5)):
            posterior = model.posterior(query)
            raw_mean = posterior.mean
            variance = posterior.variance
            samples = posterior.rsample(torch.Size([4]))
    difference = float(torch.max(abs(reference-raw_mean)))
    shape = (len(query), len(axis))
    return raw_mean.reshape(shape), variance.reshape(shape), samples, difference


def fidelity_example(data):
    train = np.column_stack((data.x,data.task))
    model = fit(SingleTaskMultiFidelityGP(tensor(train),tensor(data.y[:,None]),
                                          train_Yvar=tensor(data.train_variance[:,None]),
                                          data_fidelities=[1]))
    with torch.no_grad():
        posterior = model.posterior(tensor([[.20,1.],[.42,1.],[.76,1.]]))
        samples = posterior.rsample(torch.Size([4]))
    return posterior.mean,posterior.variance,samples
