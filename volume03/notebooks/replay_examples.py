"""Finite-candidate replay for Volume III, chapters 21–24."""

import csv
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr

from bo_examples import analytic_scores, log_ei
from decision_examples import hypervolume_2d, nondominated

INGREDIENTS = ("cement", "slag", "fly_ash", "water", "superplasticizer",
               "coarse_aggregate", "fine_aggregate")
SLUMP_INTERVAL = (10.0, 20.0)
HV_REF = np.array([800.0, -25.0])
HV_SCALE = np.array([100.0, 5.0])
SEEDS = tuple(range(12))


def load_case(case):
    files = {
        "strength": ("concrete_strength_28d.csv", INGREDIENTS, ["strength_mpa"]),
        "slump": ("concrete_slump.csv", INGREDIENTS, ["strength_mpa", "slump_cm"]),
        "titanium": ("titanium_lpbf.csv", ["power_w", "speed_mm_s"],
                     ["uts_mpa", "roughness_um"]),
    }
    file, inputs, outputs = files[case]
    tab = np.genfromtxt(Path(__file__).parent / "data" / file, delimiter=",", names=True)
    x = np.column_stack([tab[name] for name in inputs])
    y = np.column_stack([tab[name] for name in outputs])
    if case == "titanium":
        y[:, 1] *= -1
    span = np.ptp(x, axis=0)
    normalized = (x-x.min(axis=0)) / np.where(span > 0, span, 1.0)
    return tab["id"].astype(int), x, normalized, y


def matern32(x, z, ell=.45):
    r = np.sqrt(3) * cdist(x, z) / ell
    return (1 + r) * np.exp(-r)


def posterior(x, y, candidates):
    """Centered, fixed-kernel GP, independent outputs, latent predictive SD."""
    mean = y.mean(axis=0)
    scale = y.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    k = matern32(x, x) + .01*np.eye(len(x))
    cross = matern32(x, candidates)
    factor = cho_factor(k, lower=True)
    pred = mean + cross.T @ cho_solve(factor, y-mean)
    std = np.sqrt(np.maximum(1-(cross*cho_solve(factor, cross)).sum(axis=0), 0.0))
    return pred, std[:, None] * scale


def log_interval_probability(mean, std, interval):
    """Stable log probability that a Gaussian lies in [lo, hi]."""
    lo, hi = (interval[0]-mean)/std, (interval[1]-mean)/std
    upper = np.where(lo > 0, log_ndtr(-lo), log_ndtr(hi))
    lower = np.where(lo > 0, log_ndtr(-hi), log_ndtr(lo))
    return upper + np.log(-np.expm1(lower-upper))


def observed_feasible(values):
    return (values >= SLUMP_INTERVAL[0]) & (values <= SLUMP_INTERVAL[1])


def ehvi(mean, std, front, ref):
    """Independent two-output Gaussian EHVI for a fixed observed front."""
    active = front[(front > ref).all(axis=1)]
    active = np.unique(active[nondominated(active)], axis=0)
    front = active[np.argsort(active[:, 0])]
    left = np.r_[ref[0], front[:, 0]]
    right = np.r_[front[:, 0], np.inf]
    below = np.r_[front[:, 1], ref[1]]
    result = np.zeros(len(mean))
    for a, b, c in zip(left, right, below, strict=True):
        p1 = analytic_scores(mean[:, 0], std[:, 0], a)[1]
        if np.isfinite(b):
            p1 = p1-analytic_scores(mean[:, 0], std[:, 0], b)[1]
        p2 = analytic_scores(mean[:, 1], std[:, 1], c)[1]
        result += np.maximum(p1, 0.)*p2
    return result


def acquisition(case, method, pred, std, seen, random):
    """All strategies receive only the history and candidate predictions."""
    if method == "Random":
        return random.random(len(pred)), "Random"
    if case == "strength":
        if method == "Mean":
            return pred[:, 0], "Mean"
        return log_ei(pred[:, 0], std[:, 0], seen[:, 0].max()), "LogEI"
    if case == "slump":
        if method == "Unconstrained EI":
            return log_ei(pred[:, 0], std[:, 0], seen[:, 0].max()), "LogEI"
        good = observed_feasible(seen[:, 1])
        feas = log_interval_probability(pred[:, 1], std[:, 1], SLUMP_INTERVAL)
        if not good.any():
            return feas, "PoF"
        return feas + log_ei(pred[:, 0], std[:, 0], seen[good, 0].max()), "LogCEI"
    if method == "EHVI":
        return ehvi(pred, std, seen, HV_REF), "EHVI"
    weights = np.array([.5, .5])/HV_SCALE
    return log_ei(pred @ weights, np.sqrt((std**2) @ weights**2),
                  (seen @ weights).max()), "Scalarized LogEI"


def simulate(case, method, seed, extra=12, initial_count=6):
    ids, _, x, oracle = load_case(case)
    history = np.random.default_rng(seed).choice(len(ids), initial_count, replace=False).tolist()
    rng = np.random.default_rng(seed+12000)
    records = []
    rule = "Initial"
    next_index = None
    feasible_full = observed_feasible(oracle[:, 1]) if case == "slump" else None
    for t in range(extra+1):
        known = oracle[history]
        recommended = []
        value = np.nan
        regret = np.nan
        new_is_feasible = ""
        if case == "titanium":
            recommended = ids[history][nondominated(known)].tolist()
            value = hypervolume_2d(known, HV_REF)
            regret = 1-value/hypervolume_2d(oracle, HV_REF)
        else:
            good = observed_feasible(known[:, 1]) if case == "slump" else np.ones(len(known), bool)
            if good.any():
                local = np.flatnonzero(good)[known[good, 0].argmax()]
                recommended = [int(ids[history[local]])]
                value = float(known[local, 0])
                ceiling = oracle[feasible_full, 0].max() if case == "slump" else oracle[:, 0].max()
                regret = float(ceiling-value)
            if case == "slump" and next_index is not None:
                new_is_feasible = int(observed_feasible(oracle[next_index, 1]))
        records.append(dict(
            case=case, method=method, seed=seed, extra=t, measured=len(history), rule=rule,
            candidate="" if next_index is None else int(ids[next_index]),
            recommendation=" ".join(map(str, recommended)), score=value, regret=regret,
            new_is_feasible=new_is_feasible, initial=" ".join(map(str, ids[history[:initial_count]])),
        ))
        if t < extra:
            left = np.setdiff1d(np.arange(len(ids)), history)
            pred, std = posterior(x[history], known, x[left])
            scores, rule = acquisition(case, method, pred, std, known, rng)
            next_index = int(left[scores.argmax()])
            history.append(next_index)
    return records


def write_trace(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_mean_interval(method, baseline, seed=141, replications=20000):
    """Paired percentile bootstrap over initial-design seeds on one fixed table."""
    delta = np.asarray(method)-np.asarray(baseline)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(delta), size=(replications, len(delta)))
    return delta.mean(), np.quantile(delta[draws].mean(axis=1), [.025, .975])


class ReplayQueue:
    """Local lesson in ask/tell bookkeeping; the caller supplies ask scores."""

    def __init__(self, ids):
        self.ids = set(ids)
        self.pending = set()
        self.completed = {}

    def ask(self, scores):
        if scores.keys() != self.ids:
            raise ValueError("Supply one score per candidate.")
        available = self.ids - self.pending - self.completed.keys()
        if not available:
            return None
        candidate = max(sorted(available), key=scores.__getitem__)
        self.pending.add(candidate)
        return candidate

    def tell(self, candidate, result):
        measured = tuple(result)
        if not measured or not np.isfinite(measured).all():
            raise ValueError("A completed observation must be finite.")
        if candidate in self.completed:
            if measured != self.completed[candidate]:
                raise ValueError("Conflicting result for a completed ID.")
            return
        if candidate not in self.pending:
            raise ValueError("Candidate was never reserved.")
        self.completed[candidate] = measured
        self.pending.remove(candidate)
