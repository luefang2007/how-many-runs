"""Exact binomial bounds: closed forms, textbook values, and brute-force coverage."""

from __future__ import annotations

import math

import pytest
from scipy import stats

from mccert import binomial as B


def test_zero_failure_closed_form():
    for n in (1, 2, 30, 59, 299, 2218):
        assert B.lower_bound(n, n) == pytest.approx(0.05 ** (1 / n), rel=1e-12)
    assert B.lower_bound(0, 10) == 0.0
    assert B.upper_bound(10, 10) == 1.0
    assert B.upper_bound(0, 10) == pytest.approx(1 - 0.05 ** (1 / 10), rel=1e-12)


def test_known_sample_sizes():
    # the classic "success run" numbers at 95% confidence
    assert B.min_runs(0.95) == 59
    assert B.min_runs(0.99) == 299
    assert B.min_runs(0.99865) == 2218
    # 99.73% content at 90% confidence: the 852-run rule
    assert B.min_runs(0.9973, alpha=0.10) == 852
    # one and two failures at 95% / 95%
    assert B.min_runs(0.95, failures=1) == 93
    assert B.min_runs(0.95, failures=2) == 124
    assert B.min_runs(0.95, failures=3) == 153


def test_min_runs_is_the_boundary():
    for claim in (0.9, 0.95, 0.99):
        for failures in range(0, 6):
            n = B.min_runs(claim, failures=failures)
            assert B.certifies(failures, n, claim)
            assert not B.certifies(failures, n - 1, claim)
            assert B.lower_bound(n - failures, n) >= claim
            assert B.lower_bound(n - 1 - failures, n - 1) < claim


def test_max_failures_matches_lower_bound():
    for n in (10, 59, 60, 93, 124, 300, 1000):
        for claim in (0.8, 0.9, 0.95, 0.99):
            f = B.max_failures(n, claim)
            if f >= 0:
                assert B.lower_bound(n - f, n) >= claim
            if f + 1 <= n:
                assert B.lower_bound(n - f - 1, n) < claim


def test_bounds_invert_the_binomial_tail():
    # definition: P(X >= k | p = L) = alpha and P(X <= k | p = U) = alpha
    for n, k in [(30, 23), (30, 29), (100, 80), (400, 399)]:
        lo, hi = B.lower_bound(k, n), B.upper_bound(k, n)
        assert stats.binom.sf(k - 1, n, lo) == pytest.approx(0.05, rel=1e-8)
        assert stats.binom.cdf(k, n, hi) == pytest.approx(0.05, rel=1e-8)


def test_stock_campaign_interval():
    # 23 of 30: the stock campaign's own count
    lo, hi = B.interval(23, 30)
    assert lo == pytest.approx(0.5772, abs=5e-4)
    assert hi == pytest.approx(0.9007, abs=5e-4)


@pytest.mark.parametrize("n", [5, 30, 59])
def test_coverage_is_at_least_nominal(n):
    # exact coverage of the one-sided lower bound, by summing over all outcomes
    bounds = [B.lower_bound(k, n) for k in range(n + 1)]
    for p in [0.3, 0.5, 0.77, 0.9, 0.95, 0.949, 0.99, 0.999]:
        miss = sum(stats.binom.pmf(k, n, p) for k in range(n + 1) if bounds[k] > p)
        assert miss <= 0.05 + 1e-12


def test_power_and_plan():
    # a 99.9% system passes the 2,218-run zero-failure test for 99.865% about 11% of the time
    assert B.power(2218, 0.99865, 0.999) == pytest.approx(0.999**2218, rel=1e-9)
    assert B.power(2218, 0.99865, 0.999) == pytest.approx(0.109, abs=2e-3)
    n, f = B.plan(0.95, 0.99, target_power=0.9)
    assert (n, f) == (153, 3)
    assert B.power(n, 0.95, 0.99) >= 0.9
    # a perfect system needs only the zero-failure size
    assert B.plan(0.99, 1.0) == (299, 0)
    with pytest.raises(ValueError):
        B.plan(0.99, 0.99)


def test_runs_still_needed():
    assert B.runs_still_needed(0, 30, 0.95) == 29
    assert B.runs_still_needed(0, 59, 0.95) == 0
    assert B.runs_still_needed(1, 59, 0.95) == 93 - 59
    assert B.runs_still_needed(7, 30, 0.95) == B.min_runs(0.95, failures=7) - 30


def test_tolerance_rank_is_wilks():
    # Wilks: the largest of 59 values bounds 95% of the population at 95% confidence
    assert B.tolerance_rank(58, 0.95) == 0
    assert B.tolerance_rank(59, 0.95) == 1
    assert B.tolerance_rank(93, 0.95) == 2
    assert B.tolerance_rank(124, 0.95) == 3
    # brute force: P(k-th largest of n uniforms >= content quantile) >= 1 - alpha
    for n, content in [(59, 0.95), (200, 0.95), (500, 0.99)]:
        k = B.tolerance_rank(n, content)
        assert k >= 1
        # k-th largest >= quantile  <=>  at least k values exceed it
        assert stats.binom.sf(k - 1, n, 1 - content) >= 0.95
        assert stats.binom.sf(k, n, 1 - content) < 0.95


def test_input_validation():
    with pytest.raises(ValueError):
        B.lower_bound(5, 4)
    with pytest.raises(ValueError):
        B.lower_bound(1, 1, alpha=0.0)
    with pytest.raises(ValueError):
        B.certifies(0, 10, 1.0)
    assert math.isclose(B.lower_bound(1, 1), 0.05)
