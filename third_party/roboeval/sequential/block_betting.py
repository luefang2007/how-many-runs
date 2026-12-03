"""Block-level betting: the cluster is the sequential unit.

Proposition 9(a)-(b) of the paper (numbered as in paper/macros.tex; proof in Section S5).
Reference write-up: ``research/theory/thm6_sequential.md`` section 3 (the note numbers this
result 7).

One factor per cluster (bundle) b on the mean pair difference

    D_b = (S_Bb - S_Ab) / r_b  in [-1, 1],

    K_n = prod_{b <= n} (1 + lam_b (D_b - m0)),   lam_b predictable, in [0, cap/(1 + m0)].

Validity [known/cited: Waudby-Smith and Ramdas, arXiv 2010.09686; Gao et al.,
arXiv 2609.32248, Theorem 1]: if E[D_b | past] <= m0 for every b, K is a nonnegative
supermartingale and P(sup_n K_n >= 1/alpha) <= alpha (Ville).  This holds under the
superpopulation null E_G[P_B - P_A] <= m0 with i.i.d. clusters, and under the
design-based weak null with drift, slot effects, any r_b (predictable bundle sizes
allowed) and ANY within-bundle dependence.

Bets: the aGRAPA rule of probe P3 and of the T-5 checks,

    lam_t = clip( mu_{t-1} / (s2_{t-1} + mu_{t-1}^2), 0, cap ),
    mu_{t-1}  = sum_{i<t} Y_i / t                       (pseudo-observation at 0),
    s2_{t-1}  = (s0 + sum_{i<t} (Y_i - mu_{i-1})^2) / t,

with Y = D - m0, cap = 0.75 and s0 = 0.25 by default.

Also here:
* ``NaiveRolloutBettor``: the same rule applied to individual rollout pairs as if they
  were i.i.d. (the *naive* test of Theorem 8), updated after every pair ('pair') or with
  the bet frozen at the start of each bundle ('frozen'; corollary "Bets fixed at visit
  starts", Section S5).  It is provided for
  simulation studies (S-4) as the comparator; it is NOT valid under clustering.
* ``lower_confidence_sequence``: an anytime-valid lower confidence sequence for the
  mean cluster effect (bets independent of the candidate mean, so the e-process is
  monotone in the mean and the bound is an exact root).
* ``min_bundles_constant_D`` / ``growth_floor``: the floor of Proposition 9(b)
  E[tau] >= log(1/alpha) / E log(1 + D^+) for dependence-robust block e-processes
  [corollary of Clerico 2412.02640 / Larsson-Ramdas-Ruf 2504.02974, Theorem 3.1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

ALPHA = 0.05
CAP = 0.75
S0 = 0.25

__all__ = [
    "block_differences", "agrapa_bets", "BlockBettingResult", "block_betting_test",
    "VecAGrapa", "NaiveRolloutBettor", "lower_confidence_sequence",
    "two_sided_confidence_sequence", "min_bundles_constant_D", "growth_floor",
]


# =============================================================================
# Data helpers
# =============================================================================
def block_differences(yA, yB) -> np.ndarray:
    """D_b = (S_B - S_A) / r_b for each bundle.

    yA, yB: arrays of shape (..., N, r) (equal bundle sizes; returns shape (..., N)) or
    sequences of N per-bundle outcome arrays (unequal sizes allowed; the two policies
    must have the same number of rollouts in each bundle)."""
    if isinstance(yA, np.ndarray) and isinstance(yB, np.ndarray) and yA.ndim >= 2:
        if yA.shape != yB.shape:
            raise ValueError("yA and yB must have the same shape")
        r = yA.shape[-1]
        return (np.asarray(yB, float).sum(-1) - np.asarray(yA, float).sum(-1)) / r
    out = []
    for a, b in zip(yA, yB):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if a.shape != b.shape or a.ndim != 1 or a.size == 0:
            raise ValueError("each bundle needs equal, nonzero rollout counts for A and B")
        out.append((b.sum() - a.sum()) / a.size)
    return np.asarray(out, float)


# =============================================================================
# aGRAPA bets for one sequence
# =============================================================================
def agrapa_bets(x: Sequence[float], cap: float = CAP, s0: float = S0, m0: float = 0.0) -> np.ndarray:
    """Predictable aGRAPA bets lam_1..lam_n for H0: E[X_t | past] <= m0, X_t in [-1, 1].

    lam_t uses X_1..X_{t-1} only.  Bets are capped at cap/(1 + m0) so that every factor
    1 + lam (X - m0) is >= 1 - cap > 0."""
    if not -1.0 < m0 < 1.0:
        raise ValueError("m0 must lie in (-1, 1)")
    y = np.asarray(x, float) - m0
    c = cap / (1.0 + m0)
    lam = np.empty(len(y))
    sx = ss = 0.0
    for t, yt in enumerate(y):
        mu = sx / (t + 1.0)
        s2 = (s0 + ss) / (t + 1.0)
        lam[t] = min(max(mu / (s2 + mu * mu), 0.0), c)
        ss += (yt - mu) ** 2
        sx += yt
    return lam


@dataclass
class BlockBettingResult:
    reject: bool
    stop: int | None          # 1-based index of the first bundle with K >= 1/alpha (None if none)
    log_wealth: np.ndarray    # log K_1..K_n
    bets: np.ndarray          # lam_1..lam_n
    alpha: float
    m0: float

    @property
    def wealth(self) -> np.ndarray:
        return np.exp(self.log_wealth)


def block_betting_test(D: Sequence[float], alpha: float = ALPHA, cap: float = CAP, s0: float = S0,
                       m0: float = 0.0, bets: Sequence[float] | None = None) -> BlockBettingResult:
    """One-sided anytime-valid test of H0: E[D_b | past] <= m0 against > m0.

    D: block differences in [-1, 1] (``block_differences``).  ``bets`` may supply any
    predictable bets in [0, 1/(1 + m0)) instead of aGRAPA.  Rejects at the first bundle
    with K_b >= 1/alpha."""
    D = np.asarray(D, float)
    if np.any(np.abs(D) > 1 + 1e-12):
        raise ValueError("block differences must lie in [-1, 1]")
    lam = agrapa_bets(D, cap, s0, m0) if bets is None else np.asarray(bets, float)
    if lam.shape != D.shape:
        raise ValueError("bets must match D")
    if np.any(lam < 0) or np.any(lam * (1.0 + m0) >= 1.0):
        raise ValueError("bets must lie in [0, 1/(1 + m0))")
    logK = np.cumsum(np.log1p(lam * (D - m0)))
    hit = np.nonzero(logK >= math.log(1.0 / alpha))[0]
    stop = int(hit[0]) + 1 if hit.size else None
    return BlockBettingResult(stop is not None, stop, logK, lam, alpha, m0)


# =============================================================================
# Vectorised state for simulations (R replicates)
# =============================================================================
class VecAGrapa:
    """aGRAPA betting state for R independent replicates (identical to probe P3's
    ``AGrapa`` and the T-5 checks' ``Agrapa``): one observation X in [-1, 1] per update."""

    def __init__(self, R: int, cap: float = CAP, s0: float = S0):
        self.logK = np.zeros(R)
        self.sx = np.zeros(R)
        self.ss = np.zeros(R)
        self.t = np.zeros(R)
        self.cap = cap
        self.s0 = s0

    def bet(self):
        """(lam, mu): the predictable bet for the next observation and the current mean."""
        mu = self.sx / (self.t + 1.0)
        s2 = (self.s0 + self.ss) / (self.t + 1.0)
        return np.clip(mu / (s2 + mu * mu), 0.0, self.cap), mu

    def update(self, X, mask=None, lam=None):
        """Bet, observe X, update.  lam overrides the bet (e.g. a frozen bundle bet); the
        running statistics are updated in every case.  Returns log-wealth."""
        lam_now, mu = self.bet()
        if lam is not None:
            lam_now = lam
        inc = np.log1p(lam_now * X)
        dss = (X - mu) ** 2
        if mask is None:
            self.logK += inc
            self.sx += X
            self.ss += dss
            self.t += 1.0
        else:
            self.logK += np.where(mask, inc, 0.0)
            self.sx += np.where(mask, X, 0.0)
            self.ss += np.where(mask, dss, 0.0)
            self.t += mask
        return self.logK


class NaiveRolloutBettor:
    """The naive rollout-level test (Theorem 8 comparator), vectorised over R replicates.

    variant 'pair'   : aGRAPA updated after every pair (the rule of probe P3 and of
                       Numerical result 6.5b; can exceed every fixed-bet bound).
    variant 'frozen' : the bet for all r pairs of a bundle is the rule's bet at the
                       bundle's first pair (predictable at the bundle level; corollary "Bets fixed at visit
                       starts", Section S5).
    ``update_bundle(d)`` takes the (R, r) pair differences of one bundle and returns
    (hit_pair, hit_end): whether log-wealth reached log(1/alpha) at some pair of the bundle,
    and at its end.  NOT a valid test under clustering."""

    def __init__(self, R: int, variant: str = "pair", alpha: float = ALPHA, cap: float = CAP,
                 s0: float = S0):
        if variant not in ("pair", "frozen"):
            raise ValueError("variant must be 'pair' or 'frozen'")
        self.state = VecAGrapa(R, cap, s0)
        self.variant = variant
        self.level = math.log(1.0 / alpha)

    def update_bundle(self, d):
        d = np.asarray(d, float)
        hit = np.zeros(d.shape[0], dtype=bool)
        lam_b = self.state.bet()[0] if self.variant == "frozen" else None
        for j in range(d.shape[1]):
            hit |= self.state.update(d[:, j], lam=lam_b) >= self.level
        return hit, self.state.logK >= self.level


# =============================================================================
# Confidence sequences
# =============================================================================
def lower_confidence_sequence(D: Sequence[float], alpha: float = ALPHA, cap: float = CAP,
                              s0: float = S0, tol: float = 1e-10) -> np.ndarray:
    """Anytime-valid lower confidence sequence L_1 <= L_2 <= ... for the mean of D_b in [-1, 1].

    Construction (elementary): bets lam_t in [0, cap/2] are predictable and do NOT depend
    on the candidate mean m; lam_t is the aGRAPA bet for the observations centred at the
    previous bound L_{t-1}.  Then K_t(m) = prod_{s<=t} (1 + lam_s (D_s - m)) > 0 is
    strictly decreasing in m on [-1, 1], and

        L_t = max(L_{t-1}, sup{m : K_t(m) >= 1/alpha}).

    If E[D_t | past] = mu for all t, K(mu) is a nonnegative martingale, so by Ville and
    monotonicity P(exists t: L_t > mu) <= alpha.  More generally, L_t > m certifies that
    E[D_t | past] <= m fails for some t.  L_0 = -1 (no information).

    D may be 1-D (one sequence) or 2-D (R sequences, vectorised).  The root is found by
    Newton's method from the right (the iterates of a concave decreasing function
    decrease monotonically to its root), then shifted down by ``tol`` and certified
    (log K_t >= log(1/alpha)), with a bisection fallback."""
    D = np.asarray(D, float)
    single = D.ndim == 1
    D2 = np.atleast_2d(D)
    if np.any(np.abs(D2) > 1 + 1e-12):
        raise ValueError("D must lie in [-1, 1]")
    R, n = D2.shape
    c = cap / 2.0
    level = math.log(1.0 / alpha)
    L = np.empty((R, n))
    lams = np.zeros((R, n))
    Lprev = np.full(R, -1.0)
    sx = np.zeros(R)
    ss = np.zeros(R)

    def f_and_df(m, t):
        z = 1.0 + lams[:, : t + 1] * (D2[:, : t + 1] - m[:, None])
        return (np.log(z).sum(axis=1) - level,
                -(lams[:, : t + 1] / z).sum(axis=1))

    for t in range(n):
        # aGRAPA bet on the observations centred at the current bound (predictable)
        mu = sx / (t + 1.0) - Lprev * t / (t + 1.0)          # mean of (D_i - L_prev), zero pseudo-obs
        s2 = (s0 + ss) / (t + 1.0)
        lams[:, t] = np.clip(mu / (s2 + mu * mu), 0.0, c)
        mean_t = sx / t if t > 0 else np.zeros(R)
        ss += (D2[:, t] - mean_t) ** 2
        sx += D2[:, t]
        # root of the concave decreasing f(m) = log K_t(m) - log(1/alpha) on [-1, 1]
        f_lo, _ = f_and_df(np.full(R, -1.0), t)
        f_hi, _ = f_and_df(np.full(R, 1.0), t)
        root = np.where(f_lo < 0.0, -1.0, 1.0)
        act = (f_lo >= 0.0) & (f_hi < 0.0)
        if act.any():
            m = np.ones(R)
            for _ in range(100):                    # Newton from the right: iterates decrease to the root
                fm, dfm = f_and_df(m, t)
                with np.errstate(divide="ignore", invalid="ignore"):
                    step = np.where(act, fm / np.where(act, dfm, -1.0), 0.0)
                m = np.maximum(m - step, -1.0)
                if np.all(np.abs(step[act]) < tol):
                    break
            cand = m - tol
            fc, _ = f_and_df(cand, t)
            bad = act & (fc < 0.0)
            if bad.any():                           # safeguard: bisection where Newton did not certify
                lo = np.full(R, -1.0)
                hi = cand.copy()
                for _ in range(80):
                    mid = 0.5 * (lo + hi)
                    fmid, _ = f_and_df(mid, t)
                    ok = fmid >= 0.0
                    lo = np.where(bad & ok, mid, lo)
                    hi = np.where(bad & ~ok, mid, hi)
                cand = np.where(bad, lo, cand)
            root = np.where(act, cand, root)
        Lprev = np.maximum(Lprev, root)
        L[:, t] = Lprev
    return L[0] if single else L


def two_sided_confidence_sequence(D: Sequence[float], alpha: float = ALPHA, cap: float = CAP,
                                  s0: float = S0) -> tuple[np.ndarray, np.ndarray]:
    """(lower, upper) running confidence sequence at level 1 - alpha (alpha/2 per side)."""
    D = np.asarray(D, float)
    lo = lower_confidence_sequence(D, alpha / 2.0, cap, s0)
    up = -lower_confidence_sequence(-D, alpha / 2.0, cap, s0)
    return lo, up


# =============================================================================
# Proposition 9(b): growth floor
# =============================================================================
def min_bundles_constant_D(D: float, alpha: float = ALPHA) -> int:
    """Smallest n with (1 + D)^n >= 1/alpha: the fewest clusters any dependence-robust
    block test can need when every bundle shows the same D > 0 (envelope of Proposition 9(b))."""
    if not 0.0 < D <= 1.0:
        raise ValueError("D must lie in (0, 1]")
    return int(math.ceil(math.log(1.0 / alpha) / math.log1p(D) - 1e-12))


def growth_floor(values: Sequence[float], probs: Sequence[float], alpha: float = ALPHA) -> float:
    """log(1/alpha) / E log(1 + D^+): lower bound on E[tau] (in clusters) for every
    non-randomised level-alpha test valid under arbitrary within-bundle dependence
    (Proposition 9(b) item 2(i)); D has the given finite distribution under the alternative."""
    v = np.asarray(values, float)
    p = np.asarray(probs, float)
    g = float(np.sum(p * np.log1p(np.maximum(v, 0.0))))
    return math.inf if g <= 0 else math.log(1.0 / alpha) / g
