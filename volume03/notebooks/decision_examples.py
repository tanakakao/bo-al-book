"""Reference computations for Volume III, chapters 12–17."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from bo_examples import analytic_scores

SQRT_2PI = np.sqrt(2 * np.pi)


def joint_feasibility(probabilities):
    """Joint probability for mutually independent constraint events."""
    return np.prod(probabilities, axis=-1)


def constrained_ei_bivariate(mean, std, gap_mean, gap_std, rho, threshold):
    """Joint EI for Gaussian objective F and signed constraint G <= 0."""
    if std <= 0 or gap_std <= 0 or abs(rho) >= 1:
        raise ValueError("Positive deviations and a nondegenerate correlation are required.")
    cut = (threshold - mean) / std
    conditional_scale = np.sqrt(1 - rho**2)

    def integrand(z):
        improvement = mean + std * z - threshold
        feasible = ndtr((-gap_mean / gap_std - rho * z) / conditional_scale)
        return improvement * feasible * np.exp(-0.5 * z**2) / SQRT_2PI

    # Split at the density's center if the cutoff is far into the lower tail.
    value = quad(integrand, max(0.0, cut), np.inf, epsabs=1e-11)[0]
    if cut < 0:
        value += quad(integrand, cut, 0.0, epsabs=1e-11)[0]
    return value


def sampled_constrained_improvement(samples, baseline_count, fallback):
    """Hard feasibility per draw; fallback is reserved for an empty baseline."""
    objective, gap = np.moveaxis(samples, -1, 0)
    feasible_values = np.where(gap <= 0, objective, -np.inf)
    baseline = feasible_values[..., :baseline_count].max(axis=-1)
    baseline = np.where(np.isneginf(baseline), fallback, baseline)
    candidate = feasible_values[..., baseline_count:].max(axis=-1)
    return np.maximum(candidate - baseline, 0.0)


def nondominated(points):
    """Return a mask for weak-coordinate, strict-somewhere Pareto dominance."""
    points = np.asarray(points)
    ge = (points[:, None, :] >= points[None, :, :]).all(axis=-1)
    gt = (points[:, None, :] > points[None, :, :]).any(axis=-1)
    return ~(ge & gt).any(axis=0)


def hypervolume_2d(points, reference):
    """Area of the union of reference-bounded rectangles for maximization."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    ref_x, ref_y = reference
    active = points[(points[:, 0] > ref_x) & (points[:, 1] > ref_y)]
    if len(active) == 0:
        return 0.0
    ordered = active[np.argsort(active[:, 0])]
    right_max = np.maximum.accumulate(ordered[::-1, 1])[::-1]
    widths = np.diff(np.r_[ref_x, ordered[:, 0]])
    return float(widths @ (right_max - ref_y))


def ehvi_independent(mean, std, cells):
    """Independent Gaussian EHVI from disjoint cells with corners (lo, hi)."""
    mean = np.asarray(mean, dtype=float)
    std = np.asarray(std, dtype=float)
    result = 0.0
    for lower, upper in cells:
        bottom = analytic_scores(mean, std, np.asarray(lower))[1]
        top = np.zeros_like(bottom)
        finite = np.isfinite(upper)
        top[finite] = analytic_scores(mean[finite], std[finite], np.asarray(upper)[finite])[1]
        result += np.prod(bottom - top)
    return float(result)


def sampled_hv_improvement(samples, baseline_count, reference, *, constrained):
    """Expected improvement from paired baseline and candidate posterior draws."""
    gains = np.empty(samples.shape[:-2], dtype=float)
    for index in np.ndindex(gains.shape):
        sample = samples[index]
        eligible = sample[:, 2] <= 0 if constrained else np.ones(len(sample), dtype=bool)
        old = hypervolume_2d(sample[:baseline_count][eligible[:baseline_count], :2], reference)
        new = hypervolume_2d(sample[eligible, :2], reference)
        gains[index] = max(new - old, 0.0)
    return gains
