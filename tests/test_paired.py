"""Two designs on the same draws."""

from __future__ import annotations

import numpy as np
import pytest

from mccert import paired as P

ALPHA = 0.05


def test_tabulate():
    baseline = [True, True, False, False, True]
    candidate = [True, False, True, False, True]
    table = P.tabulate(baseline, candidate)
    assert (table.both_pass, table.regression, table.fix, table.both_fail) == (2, 1, 1, 1)
    assert table.pairs == 5 and table.difference == 0.0
    with pytest.raises(ValueError):
        P.tabulate([True], [True, False])


def test_mcnemar_exact():
    assert P.mcnemar_exact(P.PairTable(299, 0, 0, 0)) == 1.0
    assert P.mcnemar_exact(P.PairTable(10, 5, 0, 0)) == pytest.approx(0.5**5)
    assert P.mcnemar_exact(P.PairTable(10, 0, 5, 0)) == 1.0
    assert P.mcnemar_exact(P.PairTable(10, 0, 5, 0), worse=False) == pytest.approx(0.5**5)
    assert P.mcnemar_exact(P.PairTable(10, 3, 3, 0)) == pytest.approx(42 / 64)


def test_no_regressions_in_299_pairs_bounds_the_regression_rate_at_one_percent():
    upper = P.regression_rate_upper(P.PairTable(299, 0, 0, 0))
    assert upper == pytest.approx(1 - ALPHA ** (1 / 299))
    assert 0.0099 < upper <= 0.01
    assert P.regression_rate_upper(P.PairTable(298, 0, 0, 0)) > 0.01
    assert P.regression_rate_upper(P.PairTable(290, 9, 0, 0)) > 0.04


def test_difference_sequence_on_identical_arms():
    same = np.ones(299, dtype=bool)
    lower = P.difference_lower_sequence(same, same)
    upper = P.difference_upper_sequence(same, same)
    assert np.all(np.diff(lower) >= -1e-12)
    assert -0.04 < lower[-1] < 0.0 < upper[-1] < 0.04
    assert upper[-1] == pytest.approx(-lower[-1])


def test_a_candidate_that_always_regresses_is_caught_early():
    baseline = np.ones(40, dtype=bool)
    candidate = np.zeros(40, dtype=bool)
    upper = P.difference_upper_sequence(baseline, candidate)
    first = int(np.argmax(upper < 0.0))
    assert upper[first] < 0.0 and first < 15


def test_difference_sequence_covers():
    rng = np.random.default_rng(3)
    replications, n = 2000, 150
    baseline = rng.random((replications, n)) < 0.9
    candidate = rng.random((replications, n)) < 0.9  # true difference is zero
    lower = P.difference_lower_sequence(baseline, candidate)
    too_high = np.mean(lower.max(axis=1) > 0.0)
    assert too_high <= ALPHA + 3 * np.sqrt(ALPHA * (1 - ALPHA) / replications)


def test_median_difference_interval():
    values = np.arange(1.0, 11.0)  # n = 10: the interval is [d_(2), d_(9)]
    estimate, low, high = P.median_difference_interval(values)
    assert (estimate, low, high) == (5.5, 2.0, 9.0)
    _, low, high = P.median_difference_interval([0.1, 0.2, 0.3])
    assert low == -np.inf and high == np.inf


def test_pairing_gain():
    rng = np.random.default_rng(5)
    shared = rng.normal(size=4000)
    a = shared + 0.1 * rng.normal(size=4000)
    b = shared + 0.1 * rng.normal(size=4000) + 0.5
    assert P.pairing_gain(a, b) == pytest.approx(101.0, rel=0.15)
    assert P.pairing_gain(a, rng.normal(size=4000)) == pytest.approx(1.0, rel=0.15)
    assert P.pairing_gain(a, a) == float("inf")
    assert P.pairing_gain(a, a + 1.0) > 1e6  # a constant shift pairs away completely
