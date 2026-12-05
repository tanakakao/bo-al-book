"""Finite Gaussian lookahead calculations for Volume III, chapters 18–20."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr

from bo_examples import log_ei


def expected_max_gain(mean, slopes):
    """Exact E[max(mean + slopes * Z)] - max(mean), Z standard normal."""
    mean = np.asarray(mean, dtype=float)
    slopes = np.asarray(slopes, dtype=float)
    if mean.ndim != 1 or not len(mean) or mean.shape != slopes.shape:
        raise ValueError("The mean and slopes must be nonempty vectors of the same shape.")
    # Subtract a common affine function for numerical stability.
    current = int(np.argmax(mean))
    a = mean - mean[current]
    b = slopes - slopes[current]
    hull = []
    for i in np.lexsort((-a, b)):
        if hull and b[i] == b[hull[-1][0]]:
            continue
        start = -np.inf
        while hull:
            j, previous_start = hull[-1]
            start = (a[j] - a[i]) / (b[i] - b[j])
            if start > previous_start:
                break
            hull.pop()
        hull.append((i, start if hull else -np.inf))
    if len(hull) == 1:
        return 0.0
    active, starts = map(np.asarray, zip(*hull))
    increments = np.diff(b[active.astype(int)])
    # Integrate improvement relative to the segment that contains Z=0.
    # Positive joins contribute (Z-t)_+, negative joins contribute (t-Z)_+.
    gap = -np.abs(starts[1:])
    hinge = np.exp(log_ei(gap, np.ones_like(gap), 0.0))
    return float(increments @ hinge)


def kg_scores(mean, covariance, targets, actions, noise_var):
    """Exact one-observation KG per action; target and measurement sets can differ."""
    targets = np.asarray(targets, dtype=int)
    actions = np.asarray(actions, dtype=int)
    predictive_var = covariance[actions, actions] + noise_var[actions]
    if (predictive_var < 0).any():
        raise ValueError("Predictive variances must be nonnegative.")
    cross = covariance[np.ix_(targets, actions)]
    std = np.sqrt(predictive_var)
    slopes = np.divide(cross, std, out=np.zeros_like(cross), where=std > 0)
    return np.array([expected_max_gain(mean[targets], b) for b in slopes.T])


def condition_one(mean, covariance, action, observation, noise_var):
    """Condition a jointly Gaussian state on a new noisy observation."""
    var = covariance[action, action] + noise_var
    if var <= 0:
        raise ValueError("Conditioning requires positive predictive variance.")
    cross = covariance[:, action]
    updated = mean + cross * ((observation - mean[action]) / var)
    cov = covariance - np.outer(cross, cross) / var
    return updated, (cov + cov.T) / 2


def condition_many(mean, covariance, actions, observations, noise_var):
    block = covariance[np.ix_(actions, actions)] + np.diag(noise_var[actions])
    chol = cho_factor(block, lower=True)
    cross = covariance[:, actions]
    y = observations - mean[actions]
    updated = mean + cross @ cho_solve(chol, y)
    cov = covariance - cross @ cho_solve(chol, cross.T)
    return updated, (cov + cov.T) / 2


def gaussian_bins(mean, std, edges):
    """P(a < Y <= b) for the consecutive bins, with known Gaussian noise."""
    if std <= 0:
        raise ValueError("The observation noise standard deviation must be positive.")
    z = (np.asarray(edges) - np.asarray(mean)[:, None]) / std
    ordinary = np.diff(ndtr(z), axis=1)
    right_tail = -np.diff(ndtr(-z), axis=1)
    return np.where(z[:, :-1] > 0, right_tail, ordinary)


def discrete_information(target, likelihood):
    """Estimate MI in nats for integer target labels and a soft observation bin."""
    joint = np.zeros((int(target.max())+1, likelihood.shape[-1]))
    np.add.at(joint, target, likelihood / len(target))
    independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    supported = joint > 0
    return float(np.sum(joint[supported] * np.log(joint[supported] / independent[supported])))


def mf_prior(grid, rho):
    """Prior of low fidelity followed by target fidelity (in MPa)."""
    distance = np.abs(grid[:, None] - grid[None, :])
    kh = 5.0**2 * np.exp(-0.5*(distance/.17)**2)
    discrepancy = 2.7**2 * np.exp(-0.5*(distance/.35)**2)
    kl = rho**2 * kh + discrepancy
    mean = np.r_[np.full(len(grid), 72.0), np.full(len(grid), 73.0)]
    covariance = np.block([[kl, rho*kh], [rho*kh, kh]])
    return mean, covariance


def mf_experiment(grid, seed, method, budget=16, rho=.83, bias=3.0):
    """One BO run under a common post-initialization measurement budget."""
    n = len(grid)
    target = np.arange(n, 2*n)
    ids = np.arange(2*n)
    costs = np.repeat([1, 4], n)
    noise = np.repeat([2.0**2, 1.1**2], n)
    # The oracle is revealed one outcome at a time, while scoring sees target truth.
    high = 69 + 10*np.exp(-((grid-.31)/.18)**2) + 13*np.exp(-((grid-.76)/.11)**2)
    low = 72 + .83*(high-73) + bias*np.sin(2*np.pi*grid+.4)
    true = np.r_[low, high]
    rng = np.random.default_rng(seed)
    measurements = true + np.sqrt(noise)*rng.standard_normal(2*n)
    initial = np.array([4, 14, n+1, n+10, n+19])
    mean, covariance = mf_prior(grid, rho)
    mean, covariance = condition_many(mean, covariance, initial, measurements[initial], noise)
    if method == "Target KG":
        allowed = target
    elif method in ("MF-KG", "MF-KG independent"):
        allowed = ids
    else:
        raise ValueError(f"Unknown policy: {method}")
    measured = initial.tolist()
    spent = 0
    result = []
    action = None
    while True:
        recommendation = int(target[np.argmax(mean[target])])
        result.append(dict(
            method=method, seed=seed, bias=bias, spent=spent, query="" if action is None else int(action % n),
            fidelity="" if action is None else int(action >= n),
            recommendation=recommendation-n, recommendation_mean=float(mean[recommendation]),
            regret=float(high.max()-true[recommendation]),
        ))
        eligible = np.setdiff1d(allowed[costs[allowed] <= budget-spent], measured)
        if not len(eligible):
            break
        scores = kg_scores(mean, covariance, target, eligible, noise)
        if not np.any(scores > 1e-12):
            break
        action = int(eligible[(scores / costs[eligible]).argmax()])
        measured.append(action)
        spent += int(costs[action])
        mean, covariance = condition_one(mean, covariance, action, measurements[action], noise[action])
    return result
