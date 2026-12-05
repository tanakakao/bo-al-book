"""CPU examples for Volume III, chapters 1–6."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erfcx, ndtr
from scipy.stats import qmc

# Rounded values from Volume II, Table 4.1.
LEGACY_X = np.array([.05, .25, .43, .62, .86, .96])
LEGACY_Y = np.array([77.925, 83.063, 80.243, 65.729, 62.272, 74.108])

PRIOR_MEAN = 73.0
AMPLITUDE = 9.0
LENGTH_SCALE = 0.16
LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


def kernel(x, z):
    distance = np.sqrt(3.0) * np.abs(x[:, None] - z[None, :]) / LENGTH_SCALE
    return AMPLITUDE**2 * (1.0 + distance) * np.exp(-distance)


def posterior(x, y, query, noise_var):
    """Return mean and joint latent covariance on a one-dimensional grid."""
    train_covariance = kernel(x, x) + noise_var * np.eye(len(x))
    factor = cho_factor(train_covariance)
    cross = kernel(x, query)
    mean = PRIOR_MEAN + cross.T @ cho_solve(factor, y - PRIOR_MEAN)
    covariance = kernel(query, query) - cross.T @ cho_solve(factor, cross)
    return mean, 0.5 * (covariance + covariance.T)


def latent_std(covariance):
    return np.sqrt(np.maximum(np.diag(covariance), 0.0))


def analytic_scores(mean, std, threshold):
    """Return strict PI and EI for an arbitrary fixed threshold."""
    gap = mean - threshold
    positive_std = std > 0
    z = gap[positive_std] / std[positive_std]
    pi = (gap > 0).astype(float)
    ei = np.maximum(gap, 0.0)
    pi[positive_std] = ndtr(z)
    ei[positive_std] = gap[positive_std] * pi[positive_std] + std[positive_std] * np.exp(
        -0.5 * z**2 - LOG_SQRT_2PI
    )
    return pi, ei


def log_ei(mean, std, threshold):
    """Compute log EI, including the deterministic limit on a finite grid."""
    gap = mean - threshold
    result = np.full(gap.shape, -np.inf)
    deterministic_improver = (std == 0.0) & (gap > 0.0)
    result[deterministic_improver] = np.log(gap[deterministic_improver])

    uncertain = std > 0.0
    z = gap[uncertain] / std[uncertain]
    h_log = np.empty_like(z)
    central = z > -1.0
    h_log[central] = np.log(
        np.exp(-0.5 * z[central] ** 2 - LOG_SQRT_2PI) + z[central] * ndtr(z[central])
    )

    # For sufficiently large a = -z, the leading asymptotic term has
    # relative error O(a**-2) and avoids a rounded log_ratio of zero.
    tail = z <= -1.0
    far_tail = z < -1e6
    intermediate = tail & ~far_tail
    a = -z[intermediate]
    log_ratio = np.log(np.sqrt(np.pi / 2.0) * a * erfcx(a / np.sqrt(2.0)))
    h_log[intermediate] = -0.5 * a**2 - LOG_SQRT_2PI + np.log(-np.expm1(log_ratio))
    a = -z[far_tail]
    h_log[far_tail] = -0.5 * a**2 - LOG_SQRT_2PI - 2.0 * np.log(a)
    result[uncertain] = np.log(std[uncertain]) + h_log
    return result


def draw_joint(mean, covariance, rng, n_draws):
    """Sample jointly, retaining exact degeneracies up to roundoff."""
    values, vectors = np.linalg.eigh(covariance)
    tolerance = 100 * np.finfo(float).eps * len(values) * max(1.0, abs(values).max())
    if values.min() < -tolerance:
        raise ValueError("posterior covariance is not positive semidefinite")
    root = vectors * np.sqrt(np.where(values > tolerance, values, 0.0))
    return mean + rng.standard_normal((n_draws, len(mean))) @ root.T


def choose(scores, available):
    """Map a local score vector to a candidate ID, using ordered IDs for ties."""
    return int(available[np.argmax(scores)])


def synthetic_strength(grid):
    """Separate noiseless oracle for sequential comparisons, in MPa."""
    return (
        68.0
        + 12.0 * np.exp(-((grid - 0.29) / 0.16) ** 2)
        + 19.0 * np.exp(-((grid - 0.76) / 0.07) ** 2)
    )


def propose(grid, observed, y, method, rng, sobol_order):
    available = np.setdiff1d(np.arange(len(grid)), observed)
    if method == "random":
        return int(rng.choice(available))
    if method == "sobol":
        return next(candidate for candidate in sobol_order if candidate in available)
    mean, covariance = posterior(grid[observed], y, grid[available], noise_var=0.0)
    std = latent_std(covariance)
    if method == "ei":
        scores = log_ei(mean, std, y.max())
    elif method == "ucb":
        scores = mean + 2.0 * std
    elif method == "ts":
        scores = draw_joint(mean, covariance, rng, 1)[0]
    else:
        raise ValueError(f"unknown method: {method}")
    return choose(scores, available)


def run_trial(method, grid, initial, seed, budget, oracle=synthetic_strength):
    """Run a noiseless, no-repeat experiment. Budget counts added calls."""
    rng = np.random.default_rng(seed)
    sobol = qmc.Sobol(1, scramble=True, seed=seed).random_base2(8).ravel()
    nearest = np.abs(sobol[:, None] - grid).argmin(axis=1)
    # Fill any candidate gaps left by discretization.
    sobol_order = list(dict.fromkeys([*nearest, *range(len(grid))]))
    observed = list(initial)
    y = np.asarray(oracle(grid[observed]), dtype=float)
    records = []
    next_id = None

    for step in range(budget + 1):
        mean, _ = posterior(grid[observed], y, grid, noise_var=0.0)
        recommendation = int(mean.argmax())
        records.append((step, next_id, float(y.max()), recommendation))
        if step == budget:
            break
        next_id = propose(grid, observed, y, method, rng, sobol_order)
        observed.append(next_id)
        y = np.append(y, float(oracle(grid[next_id])))

    return records, observed


def regrets(records, grid):
    """Evaluate after the run, using the revealed synthetic reference curve."""
    truth = synthetic_strength(grid)
    best = truth.max()
    simple = np.array([best - best_observed for _, _, best_observed, _ in records])
    recommendation = np.array([best - truth[index] for _, _, _, index in records])
    added = [index for _, index, _, _ in records if index is not None]
    cumulative = np.r_[0.0, np.cumsum(best - truth[added])]
    return np.stack([simple, recommendation, cumulative])
