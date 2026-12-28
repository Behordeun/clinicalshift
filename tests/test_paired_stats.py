import numpy as np
import pytest

from clinicalshift.paired_stats import paired_bootstrap_diff, wilson_interval


def test_wilson_interval_has_width_when_every_trial_succeeds():
    lower, upper = wilson_interval(28, 28)

    assert upper == pytest.approx(1.0)
    assert lower < 0.9, "28 of 28 must not look like a perfectly certain 100%"


def test_wilson_interval_narrows_as_trials_grow():
    small_lower, _ = wilson_interval(10, 10)
    large_lower, _ = wilson_interval(1000, 1000)

    assert large_lower > small_lower


def test_wilson_interval_with_no_trials_is_undefined():
    lower, upper = wilson_interval(0, 0)

    assert np.isnan(lower) and np.isnan(upper)


def test_wilson_interval_is_bounded_in_unit_range():
    for successes in (0, 1, 13, 28):
        lower, upper = wilson_interval(successes, 28)
        assert 0.0 <= lower <= upper <= 1.0


def test_paired_difference_reports_constant_gap_with_tight_interval():
    treatment = np.ones(200)
    reference = np.zeros(200)

    diff, lower, upper = paired_bootstrap_diff(treatment, reference)

    assert diff == pytest.approx(1.0)
    assert lower == pytest.approx(1.0) and upper == pytest.approx(1.0)


def test_paired_difference_interval_covers_zero_for_identical_noise():
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 2, size=300).astype(float)

    diff, lower, upper = paired_bootstrap_diff(scores, scores.copy())

    assert diff == 0.0
    assert lower <= 0.0 <= upper


def test_paired_difference_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_bootstrap_diff(np.ones(3), np.ones(4))


def test_paired_difference_is_reproducible_with_a_fixed_seed():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, size=100).astype(float)
    b = rng.integers(0, 2, size=100).astype(float)

    assert paired_bootstrap_diff(a, b, seed=7) == paired_bootstrap_diff(a, b, seed=7)
