"""Dense feature GP and a two-layer variational GP using public APIs."""
from dataclasses import dataclass
from time import perf_counter

import gpytorch
import numpy as np
import torch
from torch import nn


@dataclass
class GaussianComponents:
    """Rows are equal-weight components and columns are evaluation points."""

    means: np.ndarray
    variances: np.ndarray

    def __post_init__(self):
        if self.means.ndim != 2 or self.means.shape != self.variances.shape:
            raise ValueError("expected equal component-by-point shapes")
        if not np.isfinite(self.means).all() or not np.isfinite(self.variances).all():
            raise FloatingPointError("nonfinite predictive components")
        if (self.variances <= 0).any():
            raise ValueError("variances must be positive")

    @property
    def mean(self):
        return self.means.mean(axis=0)

    @property
    def variance(self):
        return self.variances.mean(axis=0) + self.means.var(axis=0)


def as_tensor(x):
    return torch.as_tensor(x, dtype=torch.double)


class DenseFeatureGP(nn.Module):
    def __init__(self, dimension, method):
        super().__init__()
        if method not in ("rbf-gp", "fixed-feature-gp", "dkl"):
            raise ValueError(method)
        self.method = method
        self.log_length = nn.Parameter(as_tensor(-1.2))
        self.log_sd = nn.Parameter(as_tensor(0.))
        self.level = nn.Parameter(as_tensor(0.))
        if method != "rbf-gp":
            self.map = nn.Sequential(nn.Linear(dimension, 12, dtype=torch.double),
                                     nn.Tanh(),
                                     nn.Linear(12, dimension, dtype=torch.double))
            with torch.no_grad():
                self.map[-1].weight.mul_(.25)
                self.map[-1].bias.zero_()
            if method == "fixed-feature-gp":
                self.map.requires_grad_(False)

    def features(self, x):
        return x if self.method == "rbf-gp" else x + self.map(2*x-1)

    def kernel(self, x, z):
        length = self.log_length.clamp(-4, 1.5).exp()
        variance = (2*self.log_sd.clamp(-3, 2)).exp()
        diff = self.features(x)[:, None, :] - self.features(z)[None, :, :]
        return variance * torch.exp(-.5 * diff.square().sum(-1) / length.square())

    def noise_factor(self, x, noise_sd):
        return torch.linalg.cholesky(
            self.kernel(x, x) + (noise_sd**2 + 1e-8)*torch.eye(len(x), dtype=x.dtype))

    def loss(self, x, y, noise_sd):
        factor = self.noise_factor(x, noise_sd)
        residual = (y-self.level).unsqueeze(-1)
        solved = torch.linalg.solve_triangular(factor, residual, upper=False)
        return (.5*solved.square().sum() + factor.diagonal().log().sum()
                + .5*len(x)*np.log(2*np.pi)) / len(x)


def fit_feature_gp(x, y, query, noise_sd, method="dkl", steps=100, seed=900):
    torch.manual_seed(seed)
    x, y, query = map(as_tensor, (x, y, query))
    start = perf_counter()
    model = DenseFeatureGP(x.shape[1], method)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.035)
    trace = []
    for _ in range(steps):
        opt.zero_grad()
        loss = model.loss(x, y, noise_sd)
        loss.backward()
        opt.step()
        trace.append(float(loss.detach()))
    with torch.no_grad():
        trace.append(float(model.loss(x, y, noise_sd)))
        train_time = perf_counter()-start
        start = perf_counter()
        factor = model.noise_factor(x, noise_sd)
        cross = model.kernel(x, query)
        coef = torch.cholesky_solve((y-model.level)[:, None], factor)
        mean = model.level + (cross.T @ coef).ravel()
        projection = torch.linalg.solve_triangular(factor, cross, upper=False)
        variance = (2*model.log_sd.clamp(-3, 2)).exp()-projection.square().sum(0)
        if variance.min() < -1e-8:
            raise FloatingPointError("negative latent variance")
        variance = variance.clamp_min(0.) + noise_sd**2
        pred = GaussianComponents(mean.numpy()[None, :], variance.numpy()[None, :])
    return pred, np.asarray(trace), model, train_time, perf_counter()-start


class DeepLayer(gpytorch.models.deep_gps.DeepGPLayer):
    def __init__(self, inducing, input_dim, linear_mean, length):
        distribution = gpytorch.variational.CholeskyVariationalDistribution(len(inducing))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing, distribution, learn_inducing_locations=True, jitter_val=1e-5)
        super().__init__(strategy, input_dim, output_dims=None)
        self.mean_module = (gpytorch.means.LinearMean(input_dim) if linear_mean
                            else gpytorch.means.ConstantMean())
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        self.covar_module.base_kernel.lengthscale = length
        self.covar_module.outputscale = .22 if linear_mean else 1.
        if linear_mean:
            with torch.no_grad():
                self.mean_module.weights.zero_()
                self.mean_module.weights[0, 0] = 1.
                self.mean_module.bias.zero_()

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


class TwoLayerGP(gpytorch.models.deep_gps.DeepGP):
    def __init__(self, train, noise_sd, inducing_n):
        super().__init__()
        ranks = torch.linspace(0, len(train)-1, inducing_n).long()
        ids = torch.argsort(train[:, 0])[ranks]
        self.hidden = DeepLayer(train[ids].clone(), train.shape[-1], True, .34)
        high = torch.linspace(-.10, 1.10, inducing_n, dtype=train.dtype).unsqueeze(-1)
        self.output = DeepLayer(high, 1, False, .24)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.likelihood.noise = noise_sd**2
        self.likelihood.requires_grad_(False)

    def forward(self, x):
        # We draw jointly, so training must compute off-diagonal updates as well.
        latent = self.hidden(x, are_samples=True, diag=False)
        stable = gpytorch.distributions.MultivariateNormal(
            latent.mean, latent.lazy_covariance_matrix.add_jitter(1e-5))
        count = gpytorch.settings.num_likelihood_samples.value()
        hidden = stable.rsample(torch.Size([count])).unsqueeze(-1)
        return self.output(hidden, are_samples=True)


def deep_prediction(model, query, samples=48, seed=1220):
    model.eval()
    torch.manual_seed(seed)
    with torch.no_grad(), gpytorch.settings.num_likelihood_samples(samples):
        observation = model.likelihood(model(as_tensor(query)))
        if observation.mean.shape != (samples, len(query)):
            raise ValueError("invalid sample-by-point shape")
        return GaussianComponents(observation.mean.numpy(), observation.variance.numpy())


def fit_deep_gp(x, y, query, noise_sd, steps=115, seed=900, inducing_n=12, samples=48):
    torch.manual_seed(seed)
    x, y = map(as_tensor, (x, y))
    start = perf_counter()
    model = TwoLayerGP(x, noise_sd, inducing_n).double()
    model.train()
    objective = gpytorch.mlls.DeepApproximateMLL(
        gpytorch.mlls.VariationalELBO(model.likelihood, model, num_data=len(y)))
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.027)
    trace = []
    with gpytorch.settings.num_likelihood_samples(7):
        for _ in range(steps):
            opt.zero_grad()
            loss = -objective(model(x), y)
            loss.backward()
            opt.step()
            trace.append(float(loss.detach()))
    train_time = perf_counter()-start
    start = perf_counter()
    pred = deep_prediction(model, query, samples, seed+50000)
    return pred, np.asarray(trace), model, train_time, perf_counter()-start
