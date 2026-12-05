"""Numerical exercises for Volume III, chapters 7–11."""

from heapq import heappop, heappush
from itertools import combinations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtri
from scipy.stats import qmc

from bo_examples import analytic_scores, posterior, synthetic_strength


def normal_base_samples(dimension, power, seed, *, sobol=True):
    """Construct 2**power base samples; shape [sample, coordinate]."""
    if not sobol:
        return np.random.default_rng(seed).standard_normal((2**power, dimension))
    uniform = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(power)
    epsilon = np.finfo(uniform.dtype).eps
    return ndtri(np.clip(uniform, epsilon, 1.0 - epsilon))


def joint_samples(mean, covariance, base):
    """Use a Cholesky root for a positive-definite covariance."""
    root = np.linalg.cholesky(covariance)
    return mean + base @ root.T


def sample_improvement(candidate_values, baseline_max):
    """Return utility per sample and candidate batch; final axis indexes points."""
    return np.maximum(candidate_values.max(axis=-1) - baseline_max, 0.0)


def conditional_ei(mean, covariance, baseline_count, base):
    """Average one-point EI conditional on draws at the baseline locations."""
    baseline_cov = covariance[:baseline_count, :baseline_count]
    cross_cov = covariance[:baseline_count, baseline_count:]
    weights = cho_solve(cho_factor(baseline_cov, lower=True), cross_cov)
    baseline_mean = mean[:baseline_count]
    sampled_baseline = joint_samples(baseline_mean, baseline_cov, base)
    means = mean[baseline_count:] + (sampled_baseline - baseline_mean) @ weights
    var = np.diag(covariance)[baseline_count:] - (cross_cov * weights).sum(axis=0)
    std = np.broadcast_to(np.sqrt(np.maximum(var, 0.0)), means.shape)
    return analytic_scores(means, std, sampled_baseline.max(axis=1, keepdims=True))[1].mean(axis=0)


def score_pairs(samples, candidate_ids, baseline_max):
    """Enumerate all unordered pairs for a small grid."""
    pairs = np.array(list(combinations(candidate_ids, 2)), dtype=int)
    scores = np.array([
        sample_improvement(samples[:, pair], baseline_max).mean() for pair in pairs
    ])
    return pairs, scores


def run_parallel(grid, initial, seed, strategy, budget=8, workers=2):
    """Replay a finite synthetic experiment, with budget counting new launches."""
    if strategy not in {"synchronous", "pending", "ignore_pending"}:
        raise ValueError(f"Unknown strategy: {strategy}")
    if workers < 1 or budget < 0 or budget > len(grid) - len(initial):
        raise ValueError("Worker count or budget is outside its supported range.")

    rng = np.random.default_rng(seed)
    truth = synthetic_strength(grid)
    noise_var = 4.0
    outcomes = truth + rng.normal(scale=np.sqrt(noise_var), size=len(grid))
    duration = 1 + np.floor(4 * grid).astype(int)
    initial = list(initial)
    completed = initial.copy()
    completed_y = outcomes[initial].tolist()
    active = []
    clock = 0
    launched = 0
    records = []

    def recommendation():
        mean, _ = posterior(grid[completed], np.asarray(completed_y), grid, noise_var)
        return int(mean.argmax())

    def record(event, candidate=None, end=None):
        recommended = recommendation()
        records.append({
            "seed": seed,
            "strategy": strategy,
            "event": event,
            "time": clock,
            "candidate": candidate,
            "scheduled_finish": end,
            "measurement": outcomes[candidate] if event == "finish" else None,
            "pending": " ".join(str(item[1]) for item in sorted(active)),
            "completed_added": len(completed) - len(initial),
            "recommendation": recommended,
            "recommendation_regret": truth.max() - truth[recommended],
        })

    record("initial")
    while launched < budget or active:
        if strategy == "synchronous" and active:
            next_time = max(active)[0]
        elif active:
            next_time = active[0][0]
        else:
            next_time = clock

        # The synchronous dispatcher waits for the entire round, while both
        # variants reveal each result at its own completion time.
        if active:
            while active and active[0][0] <= next_time:
                clock = active[0][0]
                settled = []
                while active and active[0][0] == clock:
                    _, candidate = heappop(active)
                    settled.append(candidate)
                for candidate in settled:
                    completed.append(candidate)
                    completed_y.append(float(outcomes[candidate]))
                for candidate in settled:
                    record("finish", candidate)
            clock = next_time

        while launched < budget and len(active) < workers:
            pending = sorted(item[1] for item in active)
            available = np.setdiff1d(np.arange(len(grid)), completed + pending)
            included = pending if strategy != "ignore_pending" else []
            reference = completed + included
            queries = np.r_[reference, available]
            mean, covariance = posterior(
                grid[completed], np.asarray(completed_y), grid[queries], noise_var
            )

            base = normal_base_samples(len(reference), 10, seed + launched)
            scores = conditional_ei(mean, covariance, len(reference), base)
            candidate = int(available[scores.argmax()])
            end = int(clock + duration[candidate])
            heappush(active, (end, candidate))
            launched += 1
            record("launch", candidate, end)
    return records
