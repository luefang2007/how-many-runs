"""Two designs on the same draws: the regression question.

Most Monte Carlo campaigns are not flight-readiness reviews. They are a team asking
whether a change made things worse. Flying both versions on the same sampled descents
(common random numbers) turns two noisy rates into one sequence of paired outcomes,
and the pair, not the run, is the independent unit (Fang 2026, Section 6: one pair per
freshly drawn cluster).

For pass/fail outcomes a pair is one of four kinds; only the two discordant kinds
carry information about the difference:

    regression    the baseline passes, the candidate fails
    fix           the baseline fails, the candidate passes
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats

from . import binomial
from ._vendor import block_betting

ALPHA = 0.05


@dataclass(frozen=True)
class PairTable:
    both_pass: int
    regression: int  # baseline passes, candidate fails
    fix: int  # baseline fails, candidate passes
    both_fail: int

    @property
    def pairs(self) -> int:
        return self.both_pass + self.regression + self.fix + self.both_fail

    @property
    def difference(self) -> float:
        """Candidate pass rate minus baseline pass rate, on these draws."""
        return (self.fix - self.regression) / self.pairs


def tabulate(baseline: Sequence[bool], candidate: Sequence[bool]) -> PairTable:
    a = np.asarray(baseline, dtype=bool)
    b = np.asarray(candidate, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("the two arms must cover the same draws, in the same order")
    return PairTable(
        int(np.sum(a & b)), int(np.sum(a & ~b)), int(np.sum(~a & b)), int(np.sum(~a & ~b))
    )


def mcnemar_exact(table: PairTable, worse: bool = True) -> float:
    """Exact one-sided p-value from the discordant pairs (McNemar's test).

    worse=True tests "the candidate is no worse than the baseline" against "it is
    worse": the chance of this many regressions or more among the discordant pairs
    if a discordant pair were equally likely to go either way. worse=False tests for
    an improvement. With no discordant pairs the p-value is 1.
    """
    discordant = table.regression + table.fix
    if discordant == 0:
        return 1.0
    count = table.regression if worse else table.fix
    return float(stats.binom.sf(count - 1, discordant, 0.5))


def regression_rate_upper(table: PairTable, alpha: float = ALPHA) -> float:
    """Exact upper bound on P(candidate fails a descent the baseline lands).

    With no regressions in n pairs this is 1 - alpha ** (1 / n): the same law as the
    zero-failure sample size, applied to pairs. 299 clean pairs bound it at 1%.
    """
    return 1.0 - binomial.lower_bound(table.pairs - table.regression, table.pairs, alpha)


def difference_lower_sequence(baseline, candidate, alpha: float = ALPHA) -> np.ndarray:
    """Anytime-valid lower bounds on (candidate rate - baseline rate), pair by pair.

    One bet per pair on D = candidate - baseline in {-1, 0, 1} (Fang 2026,
    Proposition 9). The gate "no worse than a margin d" passes as soon as the bound
    exceeds -d, and may be checked after every pair.
    """
    d = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    return block_betting.lower_confidence_sequence(d, alpha)


def difference_upper_sequence(baseline, candidate, alpha: float = ALPHA) -> np.ndarray:
    """Anytime-valid upper bounds on (candidate rate - baseline rate).

    The candidate is shown to be worse as soon as this falls below zero.
    """
    return -difference_lower_sequence(candidate, baseline, alpha)


def median_difference_interval(differences: Sequence[float], alpha: float = ALPHA):
    """Exact distribution-free interval for the median paired difference of a
    continuous metric (candidate minus baseline), from order statistics.

    Returns (estimate, lower, upper) at two-sided confidence 1 - alpha. Infinite
    limits mean the sample is too small.
    """
    d = np.sort(np.asarray(differences, dtype=float))
    n = len(d)
    # largest k with P(Bin(n, 1/2) < k) <= alpha / 2; the interval is [d_(k), d_(n+1-k)]
    k = int(stats.binom.ppf(alpha / 2.0, n, 0.5))
    while k > 0 and stats.binom.cdf(k - 1, n, 0.5) > alpha / 2.0:
        k -= 1
    if k < 1:
        return float(np.median(d)), -np.inf, np.inf
    return float(np.median(d)), float(d[k - 1]), float(d[n - k])


def pairing_gain(baseline_metric, candidate_metric) -> float:
    """How many unpaired runs per arm one pair is worth, for a difference in means.

    Var(x_b - x_a) for independent arms divided by the variance of the paired
    difference: (s_a^2 + s_b^2) / s_d^2. A value of 10 means pairing does with 100
    pairs what independent samples need 1,000 runs per arm to do.
    """
    a = np.asarray(baseline_metric, dtype=float)
    b = np.asarray(candidate_metric, dtype=float)
    paired = np.var(b - a, ddof=1)
    if paired == 0:
        return float("inf")
    return float((np.var(a, ddof=1) + np.var(b, ddof=1)) / paired)
