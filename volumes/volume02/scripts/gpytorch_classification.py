"""Public GPyTorch variational probability examples for N19 and N20."""
import numpy as np
import torch
import gpytorch
from gpytorch.distributions import MultivariateNormal
from gpytorch.models import ApproximateGP
from gpytorch.variational import (CholeskyVariationalDistribution,
                                   IndependentMultitaskVariationalStrategy, VariationalStrategy)


class VariationalClassifier(ApproximateGP):
    def __init__(self, inducing, classes=None):
        batch_shape=torch.Size([classes]) if classes else torch.Size()
        if classes:
            inducing=inducing.unsqueeze(0).expand(classes,-1,-1).clone()
        distribution=CholeskyVariationalDistribution(inducing.shape[-2],batch_shape=batch_shape)
        strategy=VariationalStrategy(self,inducing,distribution,learn_inducing_locations=False)
        if classes:
            strategy=IndependentMultitaskVariationalStrategy(strategy,num_tasks=classes)
        super().__init__(strategy)
        self.mean_module=gpytorch.means.ConstantMean(batch_shape=batch_shape)
        self.covar_module=gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel(batch_shape=batch_shape),batch_shape=batch_shape)
        self.covar_module.base_kernel.lengthscale=.30

    def forward(self,x):
        return MultivariateNormal(self.mean_module(x),self.covar_module(x))


def fit_variational(train,y,query,classes=None,epochs=105):
    torch.manual_seed(271)
    torch.set_num_threads(1)
    train=torch.as_tensor(train,dtype=torch.double)
    targets=torch.as_tensor(y,dtype=torch.long if classes else torch.double)
    query=torch.as_tensor(query,dtype=torch.double)
    centers=torch.linspace(0,1,4,dtype=torch.double)
    inducing=torch.cartesian_prod(centers,centers)
    model=VariationalClassifier(inducing,classes).double()
    likelihood=(gpytorch.likelihoods.SoftmaxLikelihood(num_classes=classes,mixing_weights=False)
                if classes else gpytorch.likelihoods.BernoulliLikelihood()).double()
    model.train()
    likelihood.train()
    objective=gpytorch.mlls.VariationalELBO(likelihood,model,num_data=len(train))
    optimizer=torch.optim.Adam(model.parameters(),lr=.035)
    trace=[]
    with gpytorch.settings.num_likelihood_samples(32):
        for _ in range(epochs):
            optimizer.zero_grad()
            loss=-objective(model(train),targets)
            loss.backward()
            optimizer.step()
            trace.append(float(loss.detach()))
    model.eval()
    likelihood.eval()
    with torch.no_grad(),gpytorch.settings.num_likelihood_samples(192):
        latent=model(query)
        pred=likelihood(latent)
        if classes:
            p=pred.probs.mean(0)
        else:
            p=torch.stack((1-pred.probs,pred.probs),dim=1)
    assert p.shape==(len(query),classes or 2)
    assert torch.allclose(p.sum(dim=1),torch.ones(len(query),dtype=p.dtype))
    assert np.isfinite(trace).all()
    return p.numpy(), np.asarray(trace), tuple(latent.mean.shape)
