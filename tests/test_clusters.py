"""Clustered runs: the frontier's limits, valid bounds, and a coverage check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mccert import binomial as B
from mccert import clusters as C

ALPHA = 0.05


def test_tabulate_keeps_first_appearance_order():
    outcomes = [True, False, True, True, True, False]
    labels = ["b", "a", "b", "c", "a", "c"]
    passes, sizes, order = C.tabulate(outcomes, labels)
    assert order == ["b", "a", "c"]
    assert passes.tolist() == [2, 1, 1]
    assert sizes.tolist() == [2, 2, 2]


def test_icc_extremes():
    # every cluster all-pass or all-fail: the cluster explains everything
    assert C.icc([10, 10, 0, 10, 0], [10] * 5) == pytest.approx(1.0)
    # every cluster has the same pass fraction: less between-cluster spread than chance
    assert C.icc([7, 7, 7, 7], [10] * 4) < 0.0
    with pytest.raises(ValueError):
        C.icc([3], [5])


def test_icc_is_near_zero_for_independent_runs():
    rng = np.random.default_rng(7)
    passes = rng.binomial(20, 0.8, size=400)
    assert abs(C.icc(passes, [20] * 400)) < 0.02


def test_frontier_limits():
    m, r = 30, 10
    assert C.frontier_claim(m, 1, 0.3) == pytest.approx(ALPHA ** (1 / m))
    assert C.frontier_claim(m, r, 1.0) == pytest.approx(ALPHA ** (1 / m))
    assert C.frontier_claim(m, r, 0.0) == pytest.approx(ALPHA ** (1 / (m * r)))
    values = [C.frontier_claim(m, r, rho) for rho in (0.0, 0.01, 0.1, 0.5, 1.0)]
    assert values == sorted(values, reverse=True)  # more correlation certifies less
    for rho in (0.01, 0.1, 0.5):
        assert C.frontier_claim(m, 10_000, rho) <= C.frontier_cap(m, rho) + 1e-12
        assert C.frontier_claim(m, r, rho) < C.frontier_cap(m, rho)


def test_clusters_needed_with_no_assumption_is_the_run_count():
    for claim in (0.95, 0.99):
        assert C.clusters_needed(claim, 1.0) == B.min_runs(claim, ALPHA)
    # a bound on the correlation buys clusters, never below one
    assert 1 <= C.clusters_needed(0.99, 0.1) < C.clusters_needed(0.99, 1.0)


def test_breakdown_icc():
    m, r = 30, 10
    easy = ALPHA ** (1 / m) - 1e-6
    hard = ALPHA ** (1 / (m * r)) + 1e-6
    assert C.breakdown_icc(m, r, easy) == 1.0
    assert C.breakdown_icc(m, r, hard) is None
    middle = C.breakdown_icc(m, r, 0.95)
    assert 0.0 < middle < 1.0
    assert C.frontier_claim(m, r, middle) == pytest.approx(0.95, abs=1e-6)


def test_assumed_icc_bound_orders_with_the_assumption():
    passes, sizes = [10] * 30, [10] * 30
    none = C.assumed_icc_bound(passes, sizes, "1")
    some = C.assumed_icc_bound(passes, sizes, "1/10")
    pooled = B.lower_bound(300, 300, ALPHA)
    assert none == pytest.approx(ALPHA ** (1 / 30), abs=1e-6)
    assert none < some < pooled


def test_one_per_cluster_is_the_binomial_interval():
    first = [True] * 23 + [False] * 7
    assert C.one_per_cluster(first) == B.interval(23, 30, ALPHA)


def test_pooled_interval_is_narrower_than_it_should_be():
    # 30 clusters, 7 of them fail every run: 300 runs but 30 units of information
    passes = [10] * 23 + [0] * 7
    pooled = C.pooled_interval(passes, [10] * 30)
    valid = C.one_per_cluster([True] * 23 + [False] * 7)
    assert pooled[0] > valid[0] and pooled[1] < valid[1]
    assert (valid[1] - valid[0]) / (pooled[1] - pooled[0]) > 2.5


def test_cluster_mean_sequence_is_monotone_and_below_the_exact_bound():
    m = 60
    sequence = C.cluster_mean_sequence([10] * m, [10] * m)
    assert np.all(np.diff(sequence) >= -1e-12)
    assert 0.0 <= sequence[0] and sequence[-1] < 1.0
    # staking everything is the best any no-assumption test can do on a clean record
    assert sequence[-1] <= ALPHA ** (1 / m)
    assert sequence[-1] > 0.9


def test_cluster_mean_sequence_covers_under_full_clustering():
    # cluster pass probability is 0 or 1 (intraclass correlation 1), mean 0.8
    rng = np.random.default_rng(11)
    replications, m, r, p = 2000, 40, 10, 0.8
    passes = rng.binomial(1, p, size=(replications, m)) * r
    sequence = C.cluster_mean_sequence(passes, np.full((replications, m), r))
    too_high = np.mean(sequence.max(axis=1) > p)
    assert too_high <= ALPHA + 3 * math.sqrt(ALPHA * (1 - ALPHA) / replications)


def test_design_effect_and_suite_ceiling():
    assert C.design_effect(10, 0.0) == 1.0
    assert C.design_effect(10, 1.0) == 10.0
    assert C.effective_runs(30, 10, 1.0) == pytest.approx(30.0)
    assert C.nights_of_one_suite(59) == pytest.approx(ALPHA ** (1 / 59))
    assert C.nights_of_one_suite(59) < 0.951
