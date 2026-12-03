"""Stopping a campaign early without spending the confidence twice.

A fixed-n bound is valid for the n that was planned. Recomputing it after every
batch and stopping at the first "certified" is a different procedure with a larger
error rate (`peeking_error` computes how much larger, exactly).

The test here can be checked after every run or every batch, for as long as the
campaign continues, and its error rate stays at alpha. It is a betting test: start
with wealth 1; before each run stake a fraction u of the wealth on "this run passes",
at the odds implied by the claim. If the true pass rate is at most the claim, the
wealth is a nonnegative supermartingale, so it reaches 1/alpha with probability at
most alpha at any time (Ville's inequality). Averaging over stakes u uniform on
(0, 1) removes the tuning parameter and gives the closed form

    W(c) = integral_0^1 (1 + u (1 - c) / c)^passes (1 - u)^failures du,

which is the likelihood ratio of a uniform prior on (c, 1) against p = c. Staking
everything (u = 1) is the zero-failure test: certify after log(1/alpha) / log(1/c)
clean runs, and never after a failure. The average survives failures at the price of
roughly half as many runs again on a clean record.

A mirror-image wealth, staking on failures, refutes the claim. A campaign therefore
ends in one of three states: certified, refuted, or inconclusive.

The unit of betting is one run that is a fresh, independent draw from the dispersion
population (Fang, "What can a handful of initial conditions certify?", Section 5:
one bet per freshly drawn cluster). Outcomes must be consumed in plan order, not in
completion order: failing runs can take longer than passing ones, and reading
whatever has finished first is a biased sample of the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import special, stats

from . import binomial

ALPHA = 0.05
CERTIFIED = "certified"
REFUTED = "refuted"
INCONCLUSIVE = "inconclusive"


def _check_claim(claim: float) -> None:
    if not 0.0 < claim < 1.0:
        raise ValueError(f"claim must be in (0, 1), got {claim}")


_DEEP_TAIL = -600.0  # below this the incomplete beta function has lost its precision


def _log_average_stake(wins: float, losses: float, odds: float) -> float:
    """log of integral_0^1 (1 + odds u)^wins (1 - u)^losses du, as a sum of positive
    terms: sum_k C(wins, k) odds^k B(k + 1, losses + 1). Slow but exact in the tails."""
    k = np.arange(0.0, wins + 1.0)
    terms = (
        special.gammaln(wins + 1.0)
        - special.gammaln(k + 1.0)
        - special.gammaln(wins - k + 1.0)
        + k * math.log(odds)
        + special.betaln(k + 1.0, losses + 1.0)
    )
    return float(special.logsumexp(terms))


def _mixture(wins, losses, odds: float, log_tail, log_scale: float, log_null):
    """Closed form where it is accurate, positive-term sum where it is not."""
    value = special.betaln(wins + 1.0, losses + 1.0) + log_tail - log_scale - log_null
    value = np.asarray(value, dtype=float)
    deep = ~np.isfinite(log_tail) | (log_tail < _DEEP_TAIL)
    if np.any(deep):
        shape = value.shape
        w, l, d, v = (np.ravel(a) for a in np.broadcast_arrays(wins, losses, deep, value))
        v = v.copy()
        for index in np.flatnonzero(d):
            v[index] = _log_average_stake(float(w[index]), float(l[index]), odds)
        value = v.reshape(shape)
    return value


def log_wealth_certify(passes, failures, claim: float, alternative: float | None = None):
    """Log wealth of the test of "p <= claim". Large values certify p > claim.

    alternative=None averages over stakes (uniform prior on (claim, 1)).
    alternative=p1 > claim stakes for one anticipated pass rate (Wald's ratio).
    """
    _check_claim(claim)
    s = np.asarray(passes, dtype=float)
    f = np.asarray(failures, dtype=float)
    null = s * math.log(claim) + f * math.log1p(-claim)
    if alternative is not None:
        if not claim < alternative < 1.0:
            raise ValueError("alternative must lie strictly between the claim and 1")
        return s * math.log(alternative) + f * math.log1p(-alternative) - null
    tail = stats.beta.logsf(claim, s + 1.0, f + 1.0)
    return _mixture(s, f, (1.0 - claim) / claim, tail, math.log1p(-claim), null)


def log_wealth_refute(passes, failures, claim: float, alternative: float | None = None):
    """Log wealth of the test of "p >= claim". Large values refute the claim."""
    _check_claim(claim)
    s = np.asarray(passes, dtype=float)
    f = np.asarray(failures, dtype=float)
    null = s * math.log(claim) + f * math.log1p(-claim)
    if alternative is not None:
        if not 0.0 < alternative < claim:
            raise ValueError("alternative must lie strictly between 0 and the claim")
        return s * math.log(alternative) + f * math.log1p(-alternative) - null
    tail = stats.beta.logcdf(claim, s + 1.0, f + 1.0)
    return _mixture(f, s, claim / (1.0 - claim), tail, math.log(claim), null)


def _root(function, lo: float, hi: float, iterations: int = 200) -> float:
    """Bisection for the sign change of a monotone function on (lo, hi)."""
    f_lo = function(lo)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if (function(mid) > 0.0) == (f_lo > 0.0):
            lo = mid
        else:
            hi = mid
    return lo, hi


def lower_bound(passes: int, failures: int, alpha: float = ALPHA) -> float:
    """Anytime-valid lower confidence bound for p after these outcomes.

    The largest c with every claim below it rejected. W(c) is decreasing in c, so the
    rejected claims form an interval. Simultaneously over all times, the bound lies
    above the true rate with probability at most alpha.
    """
    level = math.log(1.0 / alpha)
    eps = 1e-12

    def excess(c: float) -> float:
        return float(log_wealth_certify(passes, failures, c)) - level

    if excess(eps) <= 0.0:
        return 0.0
    if excess(1.0 - eps) > 0.0:
        return 1.0 - eps
    lo, _ = _root(excess, eps, 1.0 - eps)
    return lo


def upper_bound(passes: int, failures: int, alpha: float = ALPHA) -> float:
    """Anytime-valid upper confidence bound for p after these outcomes."""
    level = math.log(1.0 / alpha)
    eps = 1e-12

    def excess(c: float) -> float:
        return float(log_wealth_refute(passes, failures, c)) - level

    if excess(1.0 - eps) <= 0.0:
        return 1.0
    if excess(eps) > 0.0:
        return eps
    _, hi = _root(excess, eps, 1.0 - eps)
    return hi


@dataclass(frozen=True)
class Look:
    runs: int
    passes: int
    failures: int
    log_wealth_certify: float
    log_wealth_refute: float
    verdict: str


def monitor(
    outcomes: Sequence[bool],
    claim: float,
    alpha: float = ALPHA,
    batch: int = 1,
    alternative: float | None = None,
    refute_alternative: float | None = None,
    stop: bool = True,
) -> list[Look]:
    """Replay a campaign in plan order, looking after every `batch` outcomes.

    Returns every look up to and including the first decisive one (every look when
    stop=False). Each of the two conclusions has its own error rate alpha: a claim
    that is false is certified with probability at most alpha, and a claim that is
    true is refuted with probability at most alpha, however many looks are taken.
    """
    if batch < 1:
        raise ValueError("batch must be >= 1")
    level = math.log(1.0 / alpha)
    looks: list[Look] = []
    passes = failures = 0
    total = len(outcomes)
    for index, outcome in enumerate(outcomes, start=1):
        if outcome:
            passes += 1
        else:
            failures += 1
        if index % batch and index != total:
            continue
        up = float(log_wealth_certify(passes, failures, claim, alternative))
        down = float(log_wealth_refute(passes, failures, claim, refute_alternative))
        verdict = CERTIFIED if up >= level else REFUTED if down >= level else INCONCLUSIVE
        looks.append(Look(index, passes, failures, up, down, verdict))
        if stop and verdict != INCONCLUSIVE:
            break
    return looks


def clean_stop(claim: float, alpha: float = ALPHA, alternative: float | None = None) -> int:
    """Runs the betting test needs to certify `claim` when no run fails.

    About 1.5 times the fixed-size minimum for the stake-averaged test: the price of
    being allowed to look after every run and to survive a failure.
    """
    level = math.log(1.0 / alpha)

    def done(n: int) -> bool:
        return float(log_wealth_certify(n, 0, claim, alternative)) >= level

    hi = max(1, binomial.min_runs(claim, alpha))
    while not done(hi):
        hi *= 2
    lo = 0
    while hi - lo > 1:  # the wealth of a clean record increases with every run
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if done(mid) else (mid, hi)
    return hi


@dataclass(frozen=True)
class Decision:
    verdict: str
    runs: int  # runs consumed when the verdict was reached (all of them if inconclusive)
    log_wealth_certify: float  # at that look
    log_wealth_refute: float


def first_decision(
    outcomes: Sequence[bool],
    claim: float,
    alpha: float = ALPHA,
    batch: int = 1,
    outcomes_if_refuting: Sequence[bool] | None = None,
) -> Decision:
    """The verdict of the betting test on a record replayed in plan order.

    `outcomes_if_refuting` lets the two conclusions read doubtful runs differently:
    a run that produced no valid result counts as a failure when certifying and as a
    pass when refuting, so that neither conclusion can rest on it.
    """
    closed = np.asarray(outcomes, dtype=bool)
    opened = closed if outcomes_if_refuting is None else np.asarray(outcomes_if_refuting, bool)
    if closed.shape != opened.shape:
        raise ValueError("both readings must cover the same runs")
    if len(closed) == 0:
        return Decision(INCONCLUSIVE, 0, 0.0, 0.0)
    looks = _looks(len(closed), batch)
    level = math.log(1.0 / alpha)
    passes = np.cumsum(closed)[looks - 1]
    up = log_wealth_certify(passes, looks - passes, claim)
    passes = np.cumsum(opened)[looks - 1]
    down = log_wealth_refute(passes, looks - passes, claim)
    hit_up = np.flatnonzero(up >= level)
    hit_down = np.flatnonzero(down >= level)
    first_up = hit_up[0] if len(hit_up) else len(looks)
    first_down = hit_down[0] if len(hit_down) else len(looks)
    if first_up == first_down == len(looks):
        return Decision(INCONCLUSIVE, int(looks[-1]), float(up[-1]), float(down[-1]))
    i = int(min(first_up, first_down))
    verdict = CERTIFIED if first_up <= first_down else REFUTED
    return Decision(verdict, int(looks[i]), float(up[i]), float(down[i]))


# --------------------------------------------------------------------------------------
# Exact operating characteristics by dynamic programming over (runs, failures)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Boundary:
    """A stopping rule: at look n, certify if failures <= certify[n], refute if
    failures >= refute[n]. Entries are -1 (cannot certify) and n + 1 (cannot refute)."""

    looks: np.ndarray
    certify: np.ndarray
    refute: np.ndarray


def _looks(max_runs: int, batch: int) -> np.ndarray:
    looks = np.arange(batch, max_runs + 1, batch)
    if len(looks) == 0 or looks[-1] != max_runs:
        looks = np.append(looks, max_runs)
    return looks


def betting_boundary(
    claim: float,
    max_runs: int,
    alpha: float = ALPHA,
    batch: int = 1,
    alternative: float | None = None,
    refute_alternative: float | None = None,
    refute: bool = True,
) -> Boundary:
    """Stopping boundary of the betting test for looks every `batch` runs."""
    level = math.log(1.0 / alpha)
    looks = _looks(max_runs, batch)
    certify = np.full(len(looks), -1, dtype=np.int64)
    refuted = looks + 1
    for i, n in enumerate(looks):
        n = int(n)
        # Both boundaries sit near n (1 - claim). The certifying wealth decreases in
        # the failure count and is below 1 once failures exceed that; the refuting
        # wealth increases in it. So scan a window past it, widening if needed.
        cap = min(n, int(n * (1 - claim) + 12 * math.sqrt(n * claim * (1 - claim)) + 60))
        while True:
            failures = np.arange(0, cap + 1)
            up = log_wealth_certify(n - failures, failures, claim, alternative)
            ok = np.nonzero(up >= level)[0]
            if len(ok):
                certify[i] = ok[-1]
            if not refute:
                break
            down = log_wealth_refute(n - failures, failures, claim, refute_alternative)
            bad = np.nonzero(down >= level)[0]
            if len(bad):
                refuted[i] = bad[0]
                break
            if cap == n:
                break
            cap = min(n, 2 * cap + 1)
    return Boundary(looks, certify, refuted)


def peeking_boundary(claim: float, max_runs: int, alpha: float = ALPHA, batch: int = 1) -> Boundary:
    """The naive rule: recompute the fixed-n bound at every look, stop at the first
    look where it reaches the claim."""
    looks = _looks(max_runs, batch)
    certify = np.array([binomial.max_failures(int(n), claim, alpha) for n in looks])
    return Boundary(looks, certify, looks + 1)


def fixed_boundary(claim: float, runs: int, alpha: float = ALPHA) -> Boundary:
    """The honest fixed-n rule: one look, at the planned size."""
    looks = np.array([runs])
    return Boundary(looks, np.array([binomial.max_failures(runs, claim, alpha)]), looks + 1)


@dataclass(frozen=True)
class Characteristics:
    p_certify: float
    p_refute: float
    p_inconclusive: float
    expected_runs: float
    stop_runs: np.ndarray  # look sizes
    stop_certify: np.ndarray  # probability of certifying at each look
    stop_refute: np.ndarray  # probability of refuting at each look

    def quantile_runs(self, q: float) -> float:
        """Smallest look by which the campaign has stopped with probability q."""
        cumulative = np.cumsum(self.stop_certify + self.stop_refute)
        hit = np.nonzero(cumulative >= q)[0]
        return float(self.stop_runs[hit[0]]) if len(hit) else math.inf


def characteristics(boundary: Boundary, true_rate: float) -> Characteristics:
    """Exact probabilities and expected size of a stopping rule when p = true_rate.

    Independent runs; forward recursion over the number of failures among the runs
    still in play. Nothing is simulated.
    """
    if not 0.0 <= true_rate <= 1.0:
        raise ValueError("true_rate must be in [0, 1]")
    q = 1.0 - true_rate
    alive = np.array([1.0])  # alive[f] = P(no stop yet, f failures so far)
    n = 0
    stop_c = np.zeros(len(boundary.looks))
    stop_r = np.zeros(len(boundary.looks))
    for i, look in enumerate(boundary.looks):
        while n < look:
            step = np.zeros(len(alive) + 1)
            step[:-1] += alive * true_rate
            step[1:] += alive * q
            alive = step
            n += 1
        f = np.arange(len(alive))
        certified = f <= boundary.certify[i]
        refuted = f >= boundary.refute[i]
        stop_c[i] = alive[certified].sum()
        stop_r[i] = alive[refuted & ~certified].sum()
        alive = np.where(certified | refuted, 0.0, alive)
    p_c, p_r = float(stop_c.sum()), float(stop_r.sum())
    left = float(alive.sum())
    expected = float(((stop_c + stop_r) * boundary.looks).sum() + left * boundary.looks[-1])
    return Characteristics(p_c, p_r, left, expected, boundary.looks.copy(), stop_c, stop_r)


def peeking_error(claim: float, max_runs: int, alpha: float = ALPHA, batch: int = 1) -> float:
    """Chance that "stop when the fixed-n bound says certified" certifies a system
    whose true rate is exactly the claim, within `max_runs`. The nominal value is
    alpha; the excess is the cost of unplanned looks."""
    return characteristics(peeking_boundary(claim, max_runs, alpha, batch), claim).p_certify
