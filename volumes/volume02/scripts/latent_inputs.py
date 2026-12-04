"""CPU autoencoder, variational autoencoder and a GP-LVM example."""
import numpy as np
import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, dimension, stochastic=False):
        super().__init__()
        self.stochastic = stochastic
        self.encoder = nn.Sequential(nn.Linear(dimension, 24), nn.Tanh(), nn.Linear(24, 2 if stochastic else 1))
        self.decoder = nn.Sequential(nn.Linear(1, 24), nn.Tanh(), nn.Linear(24, dimension))

    def moments(self, x):
        values = self.encoder(x)
        mean = values[:, :1]
        return (mean, values[:, 1:].clamp(-8., 4.)) if self.stochastic else (mean, torch.zeros_like(mean))

    def forward(self, x, generator):
        mean, log_var = self.moments(x)
        if not self.stochastic:
            return self.decoder(mean), torch.zeros((), dtype=x.dtype)
        eps = torch.randn(mean.shape, dtype=x.dtype, generator=generator)
        kl = .5 * (mean.square() + log_var.exp() - log_var - 1).sum(dim=1).mean()
        return self.decoder(mean + torch.exp(.5 * log_var) * eps), kl


def fit_encoder(x, seed, stochastic=False, steps=340, decoder_noise=.16):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    data = torch.as_tensor(x, dtype=torch.double)
    model = Autoencoder(data.shape[1], stochastic).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=.018)
    history = []
    for step in range(steps):
        reconstructed, kl = model(data, generator)
        nll = (reconstructed - data).square().sum(dim=1).mean() / (2 * decoder_noise**2)
        loss = nll + kl
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == steps - 1:
            history.append([step + 1, loss.item(), nll.item(), kl.item()])
    return model.eval(), np.asarray(history)


def decode_means(model, x):
    with torch.no_grad():
        mean, log_var = model.moments(torch.as_tensor(x, dtype=torch.double))
        return mean.numpy(), model.decoder(mean).numpy(), np.exp(log_var.numpy())


def fit_gplvm(inputs, steps=120, lengthscale=.7, noise_var=.05):
    y = torch.as_tensor(inputs, dtype=torch.double)
    y = y - y.mean(dim=0)
    left, _, _ = torch.linalg.svd(y, full_matrices=False)
    scores = left[:, :1]
    z = nn.Parameter((scores / scores.std()).detach().clone())
    optimizer = torch.optim.Adam([z], lr=.025)
    identity = torch.eye(len(y), dtype=y.dtype)
    trace = []
    for step in range(steps):
        distance = z - z.T
        factor = torch.linalg.cholesky(torch.exp(-.5 * (distance / lengthscale).square()) + noise_var * identity)
        white = torch.linalg.solve_triangular(factor, y, upper=False)
        loss = .5 * white.square().sum() + y.shape[1] * factor.diag().log().sum() + .5*z.square().sum()
        trace.append(loss.item())
        if step + 1 < steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return z.detach().numpy(), np.asarray(trace)
