"""When a run is not a draw: count the units that were sampled independently.

A campaign of N runs supports a binomial bound with n = N only if every run is its own
independent draw. Otherwise the runs come in clusters: the 30 runs of one Latin
hypercube, the 10 flights flown with one gain set, the nightly re-runs of one fixed
suite, the scenarios replayed on one flight computer. Runs inside a cluster share
whatever made the cluster, so they are correlated, and the number that carries the
confidence is m, the number of clusters, not m x r.

This is the setting of Fang (2026), "What can a handful of initial conditions
certify?": m clusters drawn at random, r runs each, cluster pass probabilities P_i
with mean p and intraclass correlation rho = Var(P) / (p (1 - p)). The functions
below are that paper's results, called from the vendored copy of its code:

    frontier          largest claim m x r clean runs can certify, given a bound on rho
    clusters_needed   fewest clusters for a claim, however many runs each
    breakdown_icc     how large rho may be before a clean record stops certifying
    assumed_icc_bound lower bound from the cluster counts under an assumed rho bound

and two bounds that assume nothing about rho:

    one_per_cluster   keep one run per cluster; exact binomial with n = m
    cluster_mean_sequence   anytime-valid bound from the m cluster means
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from . import binomial
from ._vendor import block_betting, frontier, route_a

ALPHA = 0.05


def tabulate(outcomes: Sequence[bool], clusters: Sequence[object]):
    """Per-cluster (passes, sizes, labels), clusters in order of first appearance."""
    if len(outcomes) != len(clusters):
        raise ValueError("one cluster label per outcome")
    order: dict[object, int] = {}
    passes: list[int] = []
    sizes: list[int] = []
    for outcome, label in zip(outcomes, clusters):
        if label not in order:
            order[label] = len(order)
            passes.append(0)
            sizes.append(0)
        passes[order[label]] += bool(outcome)
        sizes[order[label]] += 1
    return np.array(passes), np.array(sizes), list(order)


def icc(passes: Sequence[int], sizes: Sequence[int]) -> float:
    """One-way analysis-of-variance estimate of the intraclass correlation.

    An estimate, with its own sampling error: use it to describe a sample, never as
    the assumed bound in `frontier` or `assumed_icc_bound`.
    """
    y = np.asarray(passes, dtype=float)
    r = np.asarray(sizes, dtype=float)
    m, n = len(y), r.sum()
    if m < 2 or n <= m:
        raise ValueError("need at least two clusters and more runs than clusters")
    p = y.sum() / n
    between = float(((y / r - p) ** 2 * r).sum() / (m - 1))
    within = float((y * (1 - y / r)).sum() / (n - m))
    r0 = (n - (r**2).sum() / n) / (m - 1)
    denominator = between + (r0 - 1) * within
    return float("nan") if denominator == 0 else (between - within) / denominator


def pooled_interval(passes, sizes, alpha: float = ALPHA) -> tuple[float, float]:
    """The interval obtained by treating every run as independent.

    Valid only when the intraclass correlation is zero. Reported for comparison.
    """
    return binomial.interval(int(np.sum(passes)), int(np.sum(sizes)), alpha)


def one_per_cluster(first_outcomes: Sequence[bool], alpha: float = ALPHA):
    """Exact interval from one run per cluster, chosen without looking at outcomes.

    One run from each independently drawn cluster is an independent Bernoulli trial
    with the population pass rate, whatever the correlation inside clusters.
    """
    k = int(np.sum(np.asarray(first_outcomes, dtype=bool)))
    return binomial.interval(k, len(first_outcomes), alpha)


def cluster_mean_sequence(passes, sizes, alpha: float = ALPHA) -> np.ndarray:
    """Anytime-valid lower bounds for the population rate after each cluster.

    One bet per cluster on its pass fraction (Fang 2026, Proposition 9). No assumption
    on the correlation inside a cluster. The vendored sequence is written for values in
    [-1, 1], so a pass fraction x is passed in as 2x - 1 and the bound mapped back.
    """
    means = np.asarray(passes, dtype=float) / np.asarray(sizes, dtype=float)
    return 0.5 * (block_betting.lower_confidence_sequence(2.0 * means - 1.0, alpha) + 1.0)


def frontier_claim(m: int, r: int | float, rho0: float, alpha: float = ALPHA) -> float:
    """Largest pass rate that m clusters of r runs, all passing, can certify when the
    intraclass correlation is at most rho0 (Fang 2026, Theorem 1).

    rho0 = 1 assumes nothing and gives alpha ** (1 / m), the same as one run per
    cluster. rho0 = 0 is independence and gives alpha ** (1 / (m r)).
    """
    return float(frontier.c_star(m, r, rho0, alpha))


def frontier_cap(m: int, rho0: float, alpha: float = ALPHA) -> float:
    """The claim no number of runs per cluster can exceed with m clusters."""
    return float(frontier.c_star_cap(m, rho0, alpha))


def clusters_needed(claim: float, rho0: float, alpha: float = ALPHA) -> int:
    """Fewest clusters that can certify `claim`, however many runs each gets."""
    return int(frontier.m_min(claim, rho0, alpha))


def breakdown_icc(m: int, r: int, claim: float, alpha: float = ALPHA) -> float | None:
    """Largest intraclass correlation at which m x r clean runs still certify `claim`.

    1.0 means the claim holds with no assumption; None means it fails even under
    independence.
    """
    return frontier.rho_dagger_all_success(m, r, claim, alpha)


def assumed_icc_bound(passes, sizes, rho0: str, alpha: str = "1/20") -> float:
    """Lower bound for the population rate from cluster counts, valid when the
    intraclass correlation is at most rho0 (Fang 2026, Theorem 2(e); checked in exact
    arithmetic by the vendored code). rho0 and alpha are exact strings, e.g. "1/10".
    """
    result = route_a.lcb_route_a(list(map(int, passes)), list(map(int, sizes)), rho0, alpha)
    return float(result["L"])


def design_effect(r: float, rho: float) -> float:
    """Variance inflation of a pooled rate: 1 + (r - 1) rho (Kish)."""
    return 1.0 + (r - 1.0) * rho


def effective_runs(m: int, r: float, rho: float) -> float:
    """Runs' worth of information in m x r clustered runs, for estimating the rate.

    For an estimate's variance only. It is not a licence to put this number into a
    binomial bound: Fang (2026) shows that the effective-sample-size interval can
    overstate what new clusters will do.
    """
    return m * r / design_effect(r, rho)


def nights_of_one_suite(suite_size: int, alpha: float = ALPHA) -> float:
    """What any number of clean re-runs of one fixed suite can certify at most.

    A deterministic simulator gives the same answers every night, so the re-runs have
    intraclass correlation 1 and add nothing. If the suite was itself an independent
    random sample that nobody tuned against, the ceiling is alpha ** (1 / suite_size);
    if it was hand-picked or tuned on, the suite says nothing about new draws.
    """
    return math.exp(math.log(alpha) / suite_size)
