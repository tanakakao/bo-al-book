"""Small, explicit algorithms for optimization, MCMC and variational inference."""

from functools import partial

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm, rankdata

from examples import MATERIAL_X, MATERIAL_Y, constant_material_mean, learning_setup
from gp_basics import log_marginal_and_grad, predict_gp, rbf


def optimization_example(steps=120, learning_rate=.045):
    starts, bounds, _ = learning_setup()
    low, high = np.asarray(bounds).T
    results = []
    for number, start in enumerate(starts, 1):
        evaluations = []

        def negative_objective(theta):
            score, gradient = log_marginal_and_grad(theta, MATERIAL_X, MATERIAL_Y)
            evaluations.append(float(-score))
            return -score, -gradient

        final = minimize(negative_objective, start, jac=True, bounds=bounds,
                         method="L-BFGS-B", options={"maxfun": steps, "maxiter": steps})
        results.append({"start": number, "method": "L-BFGS-B", "calls": len(evaluations),
                        "success": bool(final.success), "status": str(final.message),
                        "final_loss": float(final.fun), "trajectory": evaluations,
                        "parameters": final.x.tolist()})
        evaluations = []
        theta = start.copy()
        first = np.zeros_like(theta)
        second = np.zeros_like(theta)
        for step in range(1, steps):
            _, gradient = negative_objective(theta)
            first = .9 * first + .1 * gradient
            second = .999 * second + .001 * gradient**2
            direction = (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
            theta = np.clip(theta - learning_rate * direction, low, high)
        score, _ = negative_objective(theta)
        results.append({"start": number, "method": "Adam", "calls": len(evaluations),
                        "success": None, "status": "fixed budget",
                        "final_loss": float(score), "trajectory": evaluations,
                        "parameters": theta.tolist()})
    return results


def material_log_posterior(log_length):
    covariance = rbf(MATERIAL_X, MATERIAL_X, np.exp(log_length), 10.) + 4 * np.eye(len(MATERIAL_X))
    lower = cholesky(covariance, lower=True)
    residual = solve_triangular(lower, MATERIAL_Y - 72.5, lower=True)
    likelihood = -.5 * residual @ residual - np.log(lower.diagonal()).sum()
    likelihood -= .5 * len(MATERIAL_X) * np.log(2 * np.pi)
    return float(likelihood + norm.logpdf(log_length, np.log(.25), .65))


def conditional_material_prediction(log_length):
    kernel = partial(rbf, lengthscale=np.exp(log_length), signal_sd=10.)
    result = predict_gp(MATERIAL_X, MATERIAL_Y, np.array([[.50]]),
                        kernel, constant_material_mean, 4., 4.)
    return float(result.mean[0]), float(result.observation_cov[0, 0])


def integrate_lengthscale(size=1201, bounds=(-6.5, 1.5)):
    grid = np.linspace(*bounds, size)
    log_weights = np.array([material_log_posterior(point) for point in grid])
    log_weights[[0, -1]] += np.log(.5)
    weights = np.exp(log_weights - logsumexp(log_weights))
    pred = np.array([conditional_material_prediction(point) for point in grid])
    mean = float(weights @ pred[:, 0])
    within = float(weights @ pred[:, 1])
    between = float(weights @ (pred[:, 0] - mean)**2)
    return grid, weights, {"log_length_mean": float(weights @ grid),
                          "length_mean": float(weights @ np.exp(grid)),
                          "predictive_mean": mean, "within": within,
                          "between": between, "predictive_variance": within + between}


def random_walk_metropolis(log_density, start, rng, draws, warmup, proposal_sd):
    current = float(start)
    log_current = log_density(current)
    chain = np.empty(draws)
    accepts = 0
    for i in range(draws + warmup):
        proposed = current + rng.normal(0, proposal_sd)
        log_proposed = log_density(proposed)
        accepted = np.log(rng.uniform()) < min(0., log_proposed - log_current)
        if accepted:
            current, log_current = proposed, log_proposed
        if i >= warmup:
            chain[i - warmup] = current
            accepts += int(accepted)
    return chain, accepts / draws


def leapfrog(position, momentum, gradient_potential, step, steps):
    """Leapfrog with identity mass, returning the final position and momentum."""
    q, p = np.array(position, dtype=float, copy=True), np.array(momentum, dtype=float, copy=True)
    for _ in range(steps):
        p -= .5 * step * gradient_potential(q)
        q += step * p
        p -= .5 * step * gradient_potential(q)
    return q, p


def split_chains(chains):
    half = chains.shape[1] // 2
    return np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)


def rank_normalize(values):
    ranks = rankdata(values, method="average").reshape(values.shape)
    return norm.ppf((ranks - 3 / 8) / (values.size + 1 / 4))


def split_rhat(split):
    size = split.shape[1]
    within = split.var(axis=1, ddof=1).mean()
    variance = (size - 1) * within / size + split.mean(axis=1).var(ddof=1)
    return float(np.sqrt(variance / within)) if within > 0 else float("nan")


def effective_sample_size(split):
    steps = split.shape[1]
    centered = split - split.mean(axis=1, keepdims=True)
    transform = np.fft.rfft(centered, n=2 * steps, axis=1)
    autocov = np.fft.irfft(np.abs(transform)**2, n=2 * steps, axis=1)[:, :steps] / steps
    within = autocov[:, 0].mean() * steps / (steps - 1)
    variance = within * (steps - 1) / steps + split.mean(axis=1).var(ddof=1)
    if variance <= 0:
        return float("nan")
    correlation = 1 - (within - autocov.mean(axis=0)) / variance
    correlation[0] = 1.
    summed = 0.
    last = np.inf
    for offset in range(0, steps - 1, 2):
        pair = correlation[offset] + correlation[offset + 1]
        if pair <= 0:
            break
        last = min(last, pair)
        summed += last
    return float(split.size / max(-1. + 2. * summed, 1. / np.log10(split.size)))


def diagnostics(chains):
    split = split_chains(chains)
    ranks = rank_normalize(split)
    folded = rank_normalize(np.abs(split - np.median(split)))
    low, high = np.quantile(chains, [.05, .95])
    return {"rank_split_rhat": max(split_rhat(ranks), split_rhat(folded)),
            "bulk_ess": effective_sample_size(ranks),
            "tail_ess": min(effective_sample_size((split <= low).astype(float)),
                            effective_sample_size((split >= high).astype(float)))}


def mcmc_example(draws=2000, warmup=500, proposal_sd=.43):
    grid, weights, exact = integrate_lengthscale()
    _, _, coarse = integrate_lengthscale(601)
    starts = [-3.0, -2.0, -.9, .1]
    outputs = [random_walk_metropolis(material_log_posterior, start,
                                    np.random.default_rng(2030 + i),
                                    draws, warmup, proposal_sd)
               for i, start in enumerate(starts)]
    chains = np.stack([result[0] for result in outputs])
    # Rao–Blackwellization for the marginal prediction moments.
    predictions = np.array([conditional_material_prediction(point) for point in chains.ravel()])
    mean = float(predictions[:, 0].mean())
    within = float(predictions[:, 1].mean())
    between = float(predictions[:, 0].var())
    mean_values = predictions[:, 0].reshape(chains.shape)
    variance_values = (predictions[:, 1] + (predictions[:, 0] - mean)**2).reshape(chains.shape)

    def mcse(values):
        ess = effective_sample_size(split_chains(values))
        return float(values.std(ddof=1) / np.sqrt(ess))

    result = {"grid_moments": exact, "coarse_moments": coarse,
              "mcse": {"predictive_mean": mcse(mean_values), "predictive_variance": mcse(variance_values)},
              "sample_moments": {"log_length_mean": float(chains.mean()),
                                 "length_mean": float(np.exp(chains).mean()),
                                 "predictive_mean": mean, "within": within,
                                 "between": between, "predictive_variance": within + between},
              "diagnostics": diagnostics(chains),
              "acceptance": [value[1] for value in outputs],
              "draws_per_chain": draws, "warmup_per_chain": warmup, "proposal_sd": proposal_sd}
    return grid, weights, chains, result


def gaussian_kl(mean, sd, target_mean, target_sd):
    return np.log(target_sd / sd) + (sd**2 + (mean - target_mean)**2) / (2 * target_sd**2) - .5


def mean_field_for_gaussian(target_mean, target_covariance):
    """KL(q || p) optimizer for diagonal Gaussian q and a Gaussian target."""
    precision = np.linalg.solve(target_covariance, np.eye(len(target_mean)))
    return target_mean.copy(), 1 / precision.diagonal()
