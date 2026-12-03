"""Exact statements about a pass rate from independent runs.

Everything here assumes one thing: the n outcomes are independent Bernoulli trials
with a common success probability p. That holds when every run is a fresh draw from
the dispersion population and the system under test is fixed. It does not hold for a
Latin hypercube, for repeated runs of one sample, or for nested loops; see
`mccert.lhs` and `mccert.clusters`.

Under that assumption the bounds are exact (Clopper and Pearson, 1934): the stated
confidence is a guaranteed minimum at every p, for every n, with no approximation.
"""

from __future__ import annotations

import math

from scipy import stats

ALPHA = 0.05


def _check(passes: int, runs: int, alpha: float) -> None:
    if not 0 <= passes <= runs:
        raise ValueError(f"need 0 <= passes <= runs, got {passes}/{runs}")
    if runs < 1:
        raise ValueError("need at least one run")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def lower_bound(passes: int, runs: int, alpha: float = ALPHA) -> float:
    """One-sided lower confidence bound for p at confidence 1 - alpha.

    The largest c such that seeing this many passes or more has probability at most
    alpha whenever p <= c. With no failures it is alpha ** (1 / runs).
    """
    _check(passes, runs, alpha)
    if passes == 0:
        return 0.0
    return float(stats.beta.ppf(alpha, passes, runs - passes + 1))


def upper_bound(passes: int, runs: int, alpha: float = ALPHA) -> float:
    """One-sided upper confidence bound for p at confidence 1 - alpha."""
    _check(passes, runs, alpha)
    if passes == runs:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, passes + 1, runs - passes))


def interval(passes: int, runs: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Two-sided interval at confidence 1 - alpha (alpha / 2 in each tail)."""
    return lower_bound(passes, runs, alpha / 2.0), upper_bound(passes, runs, alpha / 2.0)


def certifies(failures: int, runs: int, claim: float, alpha: float = ALPHA) -> bool:
    """Whether `failures` in `runs` supports "p >= claim" at confidence 1 - alpha.

    Exactly the event that the lower bound is at least the claim, evaluated through
    the binomial tail so that it is stable for claims very close to one:
    P(at most `failures` failures | p = claim) <= alpha.
    """
    if not 0.0 < claim < 1.0:
        raise ValueError(f"claim must be in (0, 1), got {claim}")
    _check(runs - failures, runs, alpha)
    return float(stats.binom.cdf(failures, runs, 1.0 - claim)) <= alpha


def max_failures(runs: int, claim: float, alpha: float = ALPHA) -> int:
    """Most failures a campaign of `runs` can show and still certify `claim`.

    Returns -1 when even a clean record is not enough.
    """
    if not certifies(0, runs, claim, alpha):
        return -1
    # P(F <= f) is increasing in f, so the allowed counts are 0..f_max.
    f = int(stats.binom.ppf(alpha, runs, 1.0 - claim))
    while f >= 0 and not certifies(f, runs, claim, alpha):
        f -= 1
    while f + 1 <= runs and certifies(f + 1, runs, claim, alpha):
        f += 1
    return f


def min_runs(claim: float, alpha: float = ALPHA, failures: int = 0) -> int:
    """Fewest runs that certify `claim` when exactly `failures` of them fail.

    With failures = 0 this is ceil(log(alpha) / log(claim)): 59, 299 and 2,218 runs
    for 95%, 99% and 99.865% at 95% confidence.
    """
    if failures < 0:
        raise ValueError("failures must be >= 0")
    if failures == 0:
        n = max(1, math.ceil(math.log(alpha) / math.log(claim) - 1e-12))
        while not certifies(0, n, claim, alpha):
            n += 1
        while n > 1 and certifies(0, n - 1, claim, alpha):
            n -= 1
        return n
    lo = min_runs(claim, alpha, failures - 1)
    hi = max(2 * lo, failures + 1)
    while not certifies(failures, hi, claim, alpha):
        hi *= 2
    while hi - lo > 1:  # certifies(failures, n) is monotone in n
        mid = (lo + hi) // 2
        if certifies(failures, mid, claim, alpha):
            hi = mid
        else:
            lo = mid
    return hi


def power(runs: int, claim: float, true_rate: float, alpha: float = ALPHA) -> float:
    """Probability that a campaign of `runs` certifies `claim` when p = true_rate."""
    allowed = max_failures(runs, claim, alpha)
    if allowed < 0:
        return 0.0
    return float(stats.binom.cdf(allowed, runs, 1.0 - true_rate))


def plan(
    claim: float,
    true_rate: float,
    alpha: float = ALPHA,
    target_power: float = 0.9,
    max_runs: int = 10_000_000,
) -> tuple[int, int]:
    """Smallest campaign that certifies `claim` with the target power.

    Returns (runs, allowed_failures). The design rate must exceed the claim: a system
    that is exactly as good as the claim passes a 95% test only 5% of the time, by
    construction. Sizes are the cheapest for each allowed failure count, so the
    result is the first of those that reaches the power.
    """
    if not claim < true_rate <= 1.0:
        raise ValueError("the anticipated rate must exceed the claim")
    failures = 0
    while True:
        n = min_runs(claim, alpha, failures)
        if n > max_runs:
            raise ValueError("no plan within max_runs")
        if float(stats.binom.cdf(failures, n, 1.0 - true_rate)) >= target_power:
            return n, failures
        failures += 1


def runs_still_needed(failures: int, runs: int, claim: float, alpha: float = ALPHA) -> int:
    """Further clean runs needed before `claim` is certified, if no more fail.

    Zero when the record already certifies the claim. This is a count under the
    stated condition, not a forecast.
    """
    if certifies(failures, runs, claim, alpha):
        return 0
    return min_runs(claim, alpha, failures) - runs


def tolerance_rank(runs: int, content: float, alpha: float = ALPHA) -> int:
    """Rank (1 = largest) of the order statistic that bounds `content` of flights.

    The k-th largest of n independent values is an upper tolerance bound for the
    stated content at confidence 1 - alpha (Wilks, 1941) when k - 1 is the number of
    failures the binomial certificate could have absorbed. Returns 0 when the sample
    is too small for any order statistic to qualify.

    This is the same theorem as `certifies`: "the k-th largest value is below the
    limit" and "fewer than k runs exceeded the limit" are the same event.
    """
    return max_failures(runs, content, alpha) + 1
