"""Interval estimates that stay informative at 0% and 100% and for matched comparisons."""

from typing import Tuple

import numpy as np

Z_95 = 1.959963984540054


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Unlike a percentile bootstrap, the interval has non-zero width when every
    trial succeeds (or fails), which is how it reflects a small denominator.
    """
    if trials <= 0:
        return (float("nan"), float("nan"))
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
    indices = rng.integers(0, differences.size, size=(n_resamples, differences.size))
    boot_means = differences[indices].mean(axis=1)
    alpha = (1 - ci) / 2
    lower, upper = np.percentile(boot_means, [100 * alpha, 100 * (1 - alpha)])
    return (float(differences.mean()), float(lower), float(upper))
