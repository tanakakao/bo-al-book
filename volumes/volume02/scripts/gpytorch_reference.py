"""Public GPyTorch API for an independent fixed-parameter reference."""

import gpytorch
import torch


class RbfExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, lengthscale, signal_sd, mean_fn):
        super().__init__(x, y, likelihood)
        self.mean_fn = mean_fn
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        self.double()
        self.covar_module.base_kernel.lengthscale = x.new_tensor(lengthscale)
        self.covar_module.outputscale = x.new_tensor(signal_sd**2)

    def forward(self, inputs):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_fn(inputs), self.covar_module(inputs)
        )


def fixed_reference(x, y, query, lengthscale, signal_sd, mean_fn, train_var, query_var):
    x, y, query = (
        torch.as_tensor(value, dtype=torch.float64) for value in (x, y, query)
    )
    train_var = torch.as_tensor(train_var, dtype=x.dtype).expand_as(y)
    query_var = torch.as_tensor(query_var, dtype=x.dtype).expand(len(query))
    likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=train_var)
    model = RbfExactGP(x, y, likelihood, lengthscale, signal_sd, mean_fn)
    score = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    model.train()
    likelihood.train()
    with torch.no_grad(), gpytorch.settings.fast_computations(
        covar_root_decomposition=False, log_prob=False, solves=False
    ):
        # GPyTorch divides ExactMarginalLogLikelihood by the event count.
        total_log_density = float(score(model(x), y) * len(y))
        model.eval()
        likelihood.eval()
        latent = model(query)
        observation = likelihood(latent, noise=query_var)
        return (
            latent.mean.numpy(), latent.covariance_matrix.numpy(),
            observation.covariance_matrix.numpy(), total_log_density,
        )


def torch_log_marginal_and_grad(parameters, x, y):
    theta = torch.tensor(parameters, dtype=torch.float64, requires_grad=True)
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    distance_squared = torch.sum((x[:, None, :] - x[None, :, :]).square(), dim=-1)
    ell, signal_sd, noise_sd = theta[:3].exp()
    cov = signal_sd.square() * torch.exp(-0.5 * distance_squared / ell.square())
    cov = cov + noise_sd.square() * torch.eye(len(x), dtype=x.dtype)
    distribution = torch.distributions.MultivariateNormal(theta[3].expand_as(y), cov)
    score = distribution.log_prob(y)
    score.backward()
    return float(score.detach()), theta.grad.numpy()


def botorch_fixed_reference(x, y, query, lengthscale, signal_sd, mean, train_var, query_var):
    """BoTorch posterior with explicit kernel, mean, transforms, and noise."""
    from botorch.models import SingleTaskGP

    x, y, query = (torch.as_tensor(value, dtype=torch.float64) for value in (x, y, query))
    noise = torch.as_tensor(train_var, dtype=x.dtype).reshape(-1, 1).expand(len(y), 1)
    extra_noise = torch.as_tensor(query_var, dtype=x.dtype).reshape(-1, 1).expand(len(query), 1)
    model = SingleTaskGP(
        x, y[:, None], train_Yvar=noise, outcome_transform=None,
        mean_module=gpytorch.means.ConstantMean(),
        covar_module=gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel()),
    )
    model.mean_module.constant = x.new_tensor(mean)
    model.covar_module.base_kernel.lengthscale = x.new_tensor(lengthscale)
    model.covar_module.outputscale = x.new_tensor(signal_sd**2)
    model.eval()
    with torch.no_grad():
        latent = model.posterior(query)
        observation = model.posterior(query, observation_noise=extra_noise)
        return (
            latent.mean.squeeze(-1).numpy(), latent.distribution.covariance_matrix.numpy(),
            observation.distribution.covariance_matrix.numpy(),
        )
