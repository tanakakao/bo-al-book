"""BoTorch public model examples with fixed measurement noise."""
import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP
from botorch.models.map_saas import get_map_saas_model
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood


def botorch_prediction(x, y, query, obs_sd, mode):
    x = torch.as_tensor(x, dtype=torch.double)
    y = torch.as_tensor(y[:, None], dtype=torch.double)
    query = torch.as_tensor(query, dtype=torch.double)
    settings = {"train_X": x, "train_Y": y, "train_Yvar": torch.full_like(y, obs_sd**2),
                "outcome_transform": Standardize(m=1)}
    if mode == "mixed":
        model = MixedSingleTaskGP(**settings, cat_dims=[2])
    elif mode == "saas":
        model = get_map_saas_model(**settings, tau=.2)
    else:
        raise ValueError(mode)
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    model.eval()
    with torch.no_grad():
        result = model.posterior(query)
        cov = result.distribution.covariance_matrix.numpy()
        mean = result.mean.squeeze(-1).numpy()
    return mean, cov, np.diag(cov) + obs_sd**2
