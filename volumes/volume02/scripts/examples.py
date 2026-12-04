"""Reproducible inputs used in the first six chapters."""

import numpy as np

# Printed values from Volume 1 v1.0.1, chapter 4 metrics in the materials ZIP.
# The example was simulated. These rows are not laboratory measurements.
MATERIAL_X = np.array([0.05, 0.25, 0.43, 0.62, 0.86, 0.96])[:, None]
MATERIAL_Y = np.array([
    77.92536345054386, 83.06292043343063, 80.2427772717856,
    65.72926652679010, 62.27232319841271, 74.10807719569486,
])
MATERIAL_NOISE_VAR = 4.0  # MPa squared
SEED = 2026


def material_truth(x):
    coordinate = x[:, 0]
    return 70 + 12 * np.sin(2 * np.pi * coordinate) + 4 * np.cos(4 * np.pi * coordinate) + 5 * coordinate


def constant_material_mean(x):
    return np.full(len(x), 72.5)


def linear_material_mean(x):
    return 70 + 5 * x[:, 0]


def material_kernel(x, z):
    from gp_basics import rbf

    return rbf(x, z, lengthscale=0.22, signal_sd=10.0)


def learning_setup():
    starts = np.array([
        [np.log(0.06), np.log(5), np.log(2), 72.5],
        [np.log(0.30), np.log(10), np.log(3), 72.5],
        [np.log(1.50), np.log(4), np.log(8), 72.5],
        [np.log(0.12), np.log(18), np.log(0.4), 75.0],
    ])
    bounds = [
        (np.log(0.025), np.log(3)),
        (np.log(0.2), np.log(30)),
        (np.log(0.12), np.log(15)),
        (45, 100),
    ]
    prior = (
        np.array([np.log(0.25), np.log(10), np.log(2), 72.5]),
        np.array([0.65, 0.7, 0.55, 8.0]),
    )
    return starts, bounds, prior


def material_hyperparameter_mixture():
    """Exact integration over a two-point prior on the lengthscale."""
    from scipy.special import logsumexp
    from gp_basics import log_marginal_and_grad, predict_gp, rbf

    lengths = np.array([0.10, 0.33])
    query = np.array([[0.50]])
    log_prior = np.log([0.5, 0.5])
    scores, means, variances = [], [], []
    for lengthscale in lengths:
        params = np.array([np.log(lengthscale), np.log(10.), np.log(2.), 72.5])
        score, _ = log_marginal_and_grad(params, MATERIAL_X, MATERIAL_Y)

        def kernel(x, z):
            return rbf(x, z, lengthscale, 10.)

        prediction = predict_gp(
            MATERIAL_X, MATERIAL_Y, query, kernel, constant_material_mean,
            MATERIAL_NOISE_VAR, MATERIAL_NOISE_VAR,
        )
        scores.append(score)
        means.append(prediction.mean[0])
        variances.append(prediction.observation_cov[0, 0])
    log_weights = log_prior + np.asarray(scores)
    weights = np.exp(log_weights - logsumexp(log_weights))
    means, variances = np.asarray(means), np.asarray(variances)
    mixture_mean = weights @ means
    within = weights @ variances
    between = weights @ (means - mixture_mean)**2
    return lengths, weights, means, variances, float(mixture_mean), float(within), float(between)
