"""Fixed-hyperparameter BoTorch GP for the numerical experiments."""

import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.means import ConstantMean


def fixed_gp(x, y, noise, means, amplitudes, lengthscale):
    """Build independent outputs when supplied an outcome matrix."""
    outputs = y.shape[-1]
    batch_shape = torch.Size([outputs]) if outputs > 1 else torch.Size()
    covar = ScaleKernel(
        MaternKernel(nu=1.5, ard_num_dims=x.shape[-1], batch_shape=batch_shape),
        batch_shape=batch_shape,
    ).to(x)
    covar.base_kernel.lengthscale = lengthscale
    covar.outputscale = x.new_tensor(amplitudes).square()
    mean = ConstantMean(batch_shape=batch_shape).to(x)
    mean.constant = x.new_tensor(means).reshape(batch_shape)
    model = SingleTaskGP(
        x, y, train_Yvar=torch.ones_like(y) * torch.as_tensor(noise, dtype=x.dtype, device=x.device),
        mean_module=mean, covar_module=covar, outcome_transform=None,
    )
    return model.eval()
