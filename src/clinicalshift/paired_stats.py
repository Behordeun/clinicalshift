"""Interval estimates that stay informative at 0% and 100% and for matched comparisons."""

from typing import Tuple

import numpy as np

Z_95 = 1.959963984540054

# Caps the resample matrix at about 4M entries so large cohorts do not exhaust memory.
BOOTSTRAP_BATCH_ENTRIES = 4_000_000


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Unlike a percentile bootstrap, the interval has non-zero width when every
    trial succeeds (or fails), which is how it reflects a small denominator.
    """
    if trials <= 0:
        return (float("nan"), float("nan"))
    if not 0 <= successes <= trials:
        raise ValueError(f"successes ({successes}) must be between 0 and trials ({trials}).")
    p_hat = successes / trials
    denominator = 1.0 + z**2 / trials
    centre = (p_hat + z**2 / (2 * trials)) / denominator
    half_width = z * np.sqrt(p_hat * (1 - p_hat) / trials + z**2 / (4 * trials**2)) / denominator
    return (float(max(0.0, centre - half_width)), float(min(1.0, centre + half_width)))


def paired_bootstrap_diff(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Mean of (a - b) over matched patients, with a percentile bootstrap interval.

    Resampling whole patient pairs keeps the within-patient pairing, so shared
    patient difficulty cancels out of the difference.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Paired samples must match in length, got {a.shape} and {b.shape}.")
    if a.size < 2:
        return (float("nan"), float("nan"), float("nan"))

    differences = a - b
    rng = np.random.default_rng(seed)
    rows_per_batch = max(1, BOOTSTRAP_BATCH_ENTRIES // differences.size)
    batches = []
    remaining = n_resamples
    while remaining > 0:
        rows = min(rows_per_batch, remaining)
        indices = rng.integers(0, differences.size, size=(rows, differences.size))
        batches.append(differences[indices].mean(axis=1))
        remaining -= rows
    boot_means = np.concatenate(batches)
    alpha = (1 - ci) / 2
    lower, upper = np.percentile(boot_means, [100 * alpha, 100 * (1 - alpha)])
    return (float(differences.mean()), float(lower), float(upper))
