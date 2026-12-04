"""A fixed-kernel minibatch SVGP using GPyTorch's public API."""

import numpy as np
import gpytorch
import torch


class VariationalRegression(gpytorch.models.ApproximateGP):
    def __init__(self, inducing, lengthscale, signal_sd):
        distribution = gpytorch.variational.CholeskyVariationalDistribution(len(inducing))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing, distribution, learn_inducing_locations=False, jitter_val=1e-7,
        )
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
        self.double()
        self.covar_module.base_kernel.lengthscale = inducing.new_tensor(lengthscale)
        self.covar_module.outputscale = inducing.new_tensor(signal_sd**2)
        self.covar_module.requires_grad_(False)

    def forward(self, inputs):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(inputs), self.covar_module(inputs)
        )


def train_svgp(x, y, inducing, query, lengthscale=.075, signal_sd=1., noise_var=.01,
               epochs=55, batch_size=24, seed=2026):
    torch.manual_seed(seed)
    tx, ty, tz, tq = (torch.as_tensor(v, dtype=torch.float64) for v in (x, y, inducing, query))
    model = VariationalRegression(tz, lengthscale, signal_sd)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().double()
    likelihood.noise = ty.new_tensor(noise_var)
    likelihood.requires_grad_(False)
    objective = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=len(ty))
    optimizer = torch.optim.Adam(model.variational_parameters(), lr=.035)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    likelihood.train()
    trace = []
    for epoch in range(epochs):
        order = torch.randperm(len(tx), generator=generator)
        for block in order.split(batch_size):
            optimizer.zero_grad()
            loss = -objective(model(tx[block]), ty[block])
            loss.backward()
            optimizer.step()
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            with torch.no_grad():
                trace.append([epoch + 1, float(objective(model(tx), ty))])
    model.eval()
    likelihood.eval()
    with torch.no_grad():
        latent = model(tq)
        observed = likelihood(latent)
        return {
            "elbo_per_observation": np.asarray(trace),
            "mean": latent.mean.numpy(),
            "latent_var": latent.variance.numpy(),
            "observation_var": observed.variance.numpy(),
        }
