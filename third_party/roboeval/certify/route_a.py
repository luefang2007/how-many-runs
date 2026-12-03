"""
roboeval.certify.route_a -- route (a): Chernoff-Bennett lower confidence bounds from cluster means
(Theorem 2(e), research/theory/thm2_certified_buehler.md sections 2(e) and 4.5).

Setting (Theorem 2(e)): cluster means Ybar_i = Y_i/r_i are independent, in [0, 1], with a COMMON
mean p and Var Ybar_i <= kappa_i p (1 - p).  Under M(rho0) with sizes r_i this holds with
kappa_i = (1 + (r_i - 1) rho0)/r_i (Theorem 2(e)(4)).  With fixed weights w_i >= 0, sum 1, not
depending on the outcomes, and S_w = sum_i w_i Ybar_i:

    P(S_w >= s) <= U_CB(s, p) = inf_{lam >= 0} e^{-lam s} prod_i M(lam w_i; p, kappa_i),
    M(theta; p, kappa) = w_k e^theta + (1 - w_k) e^{theta y_k},  y_k = p(1 - kappa),
                         w_k = kappa p / (1 - y_k)            (two-point MGF bound).

Status (PLAN section 15 labels):
  * U_CB and its validity: known/cited (Chernoff 1952; Bennett 1962; Hoeffding 1963) with an
    elementary application (ICC -> variance); proved in T-2.
  * Every LCB returned by lcb_route_a / certify_cb is CERTIFIED: the reported value p0 is checked
    in exact rational arithmetic by roboeval.certify.verify (verify_cb_cell, or
    verify_cb_general_cell for unequal sizes) at one stated lam, with rigorous upper bounds on
    the exponentials.  Any lam >= 0 gives a valid bound (Theorem 2(e)(1)), so validity does not
    depend on the optimiser.  If the exact check fails, the value is lowered (relative 1e-12,
    then geometrically larger steps; WP C-1b) until it passes; n_backoff reports the steps.
    WP C-1b fixed the exact check at large lam s (verify._ceil_dyadic): before the fix it
    rounded e^{-lam s} up to at least 2^-256, so route (a) returned a valid but vacuous 0 on
    large designs near the ceiling.
  * Scope (Theorem 2(e)(4),(6); T-2 finding 8): unequal cluster sizes are covered; drift or
    imperfect resets only when the position-averaged rates agree across clusters (e.g. equal
    r_i with a common drift profile).  With unequal sizes under drift the bound is valid for
    max_i E Ybar_i, or for the common mean after truncating every cluster to its first r_min
    rollouts; validity for the weighted estimand sum_i w_i E Ybar_i is OPEN.
  * bernstein_*: the Bernstein-inequality relaxation (comparator only; numerical, not
    exact-checked, dominated by Chernoff-Bennett as a tail bound).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import optimize

from . import verify as V

ALPHA = 0.05


def kappa_of(r, rho0):
    """kappa = (1 + (r - 1) rho0)/r: the variance factor of a cluster mean under M(rho0)."""
    return (1.0 + (r - 1.0) * float(rho0)) / r


def _two_point(p, kappa):
    y = p * (1.0 - kappa)
    w = kappa * p / (1.0 - y) if y < 1.0 else 1.0
    return y, w


def log_mgf_two_point(theta, p, kappa):
    """log M(theta; p, kappa) = log sup E exp(theta Ybar), theta >= 0 (stable form)."""
    y, w = _two_point(p, kappa)
    return theta + math.log(w + (1.0 - w) * math.exp(theta * (y - 1.0)))


def _kl_bern(u, w):
    out = 0.0
    if u > 0:
        out += u * math.log(u / w)
    if u < 1:
        out += (1 - u) * math.log((1 - u) / (1 - w))
    return out


# ----------------------------------------------------------------------------- equal sizes
def U_cb_equal(t, m, r, rho0, p0):
    """Equal sizes, weights 1/m: U_CB(t/(mr), p0) = exp(-m KL(u || w_kappa)) (Theorem 2(e)(5)),
    u = (s - y_kappa)/(1 - y_kappa); 1 for u <= w_kappa; w_kappa^m at s = 1.  Float."""
    kappa = kappa_of(r, rho0)
    s = t / (m * r)
    if p0 <= 0:
        return 0.0 if s > 0 else 1.0
    if p0 >= 1:
        return 1.0
    y, w = _two_point(p0, kappa)
    if w >= 1:
        return 1.0
    u = (s - y) / (1 - y)
    if u <= w:
        return 1.0
    if u >= 1:
        return w ** m
    return math.exp(-m * _kl_bern(u, w))


def cb_lambda_equal(t, m, r, rho0, p0):
    """Optimal lam of the equal-size bound at (t, p0): with theta = lam/m and
    u = (s - y)/(1 - y), e^{theta (1 - y)} = u (1 - w)/(w (1 - u)).  None at s = 1 (the bound
    is the limit w^m); 0 when u <= w."""
    kappa = kappa_of(r, rho0)
    s = t / (m * r)
    y, w = _two_point(p0, kappa)
    u = (s - y) / (1 - y)
    if u >= 1:
        return None
    if u <= w:
        return 0.0
    theta = math.log(u * (1 - w) / (w * (1 - u))) / (1 - y)
    return m * theta


def lcb_from_U(Ufun, alpha=ALPHA, tol=1e-12):
    """inf{p0 : U(p0) > alpha} for U nondecreasing in p0, by float bisection.  Returns the LOWER
    end of the final bracket (a point where U <= alpha, or 0)."""
    lo, hi = 0.0, 1.0
    if Ufun(1.0 - 1e-15) <= alpha:
        return 1.0 - 1e-15
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if Ufun(mid) <= alpha:
            lo = mid
        else:
            hi = mid
    return lo


def _backoff_factor(k):
    """Relative step of the k-th back-off (k = 0, 1, ...): 1e-12 * 2^k, capped at 1e-2.  The
    first step equals C-1's original 1e-12; later steps grow geometrically, so a check that
    fails by more than float noise still ends at a certified (lower) value instead of 0
    (WP C-1b; with the exact check fixed, verify._ceil_dyadic, no step beyond the first is
    expected, and n_backoff is reported so that any is visible)."""
    return min(1e-12 * 2.0 ** k, 1e-2)


def certify_cb(t, m, r, rho0, alpha="1/20", max_backoff=60):
    """Chernoff-Bennett table entry with an EXACT check (thm2 section 5.5, step 1): float
    bisection on the closed form, then verify.verify_cb_cell at the value with the closed-form
    optimal lam.  If the check fails the value is lowered (relative 1e-12, then geometrically
    larger steps, _backoff_factor) and lam re-optimised, at most max_backoff times.
    Returns (ell, lam, report); ell = 0.0 needs no check (Corollary B.2).  The report holds
    n_backoff, the number of back-off steps taken (0 when the first check passes).
    rho0 and alpha are exact strings (e.g. "0.1", "1/20").  r = 1 is allowed (kappa = 1: the
    Chernoff bound for Bin(m, p); exact Clopper-Pearson, buehler.certify_binomial, is sharper).
    C-1b fix: before 2026-10-01 (Wave B) the exact check overstated e^{-lam s} once lam s
    approached 177 (absolute 2^-256 rounding in verify.exp_upper) and this function returned 0
    on large designs near the ceiling (research/checks/wave_a_integration/
    route_a_vacuity_check.log)."""
    rho0_f = float(Fr(rho0))
    alpha_f = float(Fr(alpha))
    ell = lcb_from_U(lambda p0: U_cb_equal(t, m, r, rho0_f, p0), alpha_f)
    for k in range(max_backoff):
        if ell <= 0.0:
            return 0.0, None, None
        lam = cb_lambda_equal(t, m, r, rho0_f, ell)
        rep = V.verify_cb_cell(m, r, t, rho0, alpha, ell, lam)
        if rep["certified"]:
            rep["n_backoff"] = k
            return ell, lam, rep
        ell = ell * (1 - _backoff_factor(k))
    return 0.0, None, None


# ----------------------------------------------------------------------------- unequal sizes
def weights_for(sizes, rho0, scheme="inverse-variance"):
    """Fixed weights (exact Fractions summing to 1).  'inverse-variance': w_i ~ 1/kappa_i
    (thm2 Remark E.1); 'equal': 1/m; 'pooled': r_i/N (the pooled per-rollout rate).  Weights
    must not depend on the outcomes."""
    sizes = [int(s) for s in sizes]
    rho = Fr(rho0)
    if scheme == "equal":
        raw = [Fr(1)] * len(sizes)
    elif scheme == "pooled":
        raw = [Fr(s) for s in sizes]
    elif scheme == "inverse-variance":
        raw = [Fr(s) / (1 + (s - 1) * rho) for s in sizes]
    else:
        raise ValueError(f"unknown weight scheme {scheme!r}")
    tot = sum(raw)
    return [x / tot for x in raw]


def log_U_cb_general(s, p, sizes, weights, rho0, lam):
    """log of e^{-lam s} prod_i M(lam w_i; p, kappa_i) (float)."""
    out = -lam * s
    for ri, wi in zip(sizes, weights):
        out += log_mgf_two_point(lam * float(wi), p, kappa_of(ri, rho0))
    return out


def U_cb_general(s, p, sizes, weights, rho0):
    """Float U_CB(s, p) = inf_{lam >= 0} ... for unequal sizes; returns (U, lam_opt).
    lam_opt is None when the infimum is the s = 1 limit (lam -> infinity)."""
    if p <= 0:
        return (0.0 if s > 0 else 1.0), 0.0
    if p >= 1:
        return 1.0, 0.0
    if s >= 1.0:
        # the infimum is the limit prod_{w_i > 0} w_kappa_i (lam -> inf)
        out = 1.0
        for ri, wi in zip(sizes, weights):
            if float(wi) > 0:
                out *= _two_point(p, kappa_of(ri, rho0))[1]
        return out, None

    def f(ll):
        return log_U_cb_general(s, p, sizes, weights, rho0, math.exp(ll))
    # derivative at lam = 0 is E S_w - s = p - s; if s <= p the infimum is 1 at lam = 0
    if s <= p:
        return 1.0, 0.0
    res = optimize.minimize_scalar(f, bounds=(-30.0, 12.0), method="bounded",
                                   options={"xatol": 1e-12})
    val = min(res.fun, 0.0)
    lam = math.exp(res.x) if res.fun < 0 else 0.0
    return math.exp(val), lam


def lcb_route_a(y, r, rho0, alpha="1/20", weights="inverse-variance", tol=1e-12,
                max_backoff=60):
    """Certified route (a) LCB for possibly unequal sizes (Theorem 2(e)).

    y: per-cluster success counts; r: per-cluster sizes (int or list); rho0, alpha exact
    strings.  weights: a scheme name (weights_for) or an explicit list of exact rationals.
    The statistic is s = sum_i w_i y_i / r_i (exact).  The value is found by float bisection on
    U_CB(s, .) and then checked exactly by verify.verify_cb_general_cell at the lam that is
    optimal in floats; on failure it is lowered (_backoff_factor).  Returns a dict with L
    (certified), lam, the exact U, the weights, the statistic and n_backoff (C-1b; see
    certify_cb for the large-design fix)."""
    y = [int(v) for v in np.atleast_1d(y)]
    m = len(y)
    sizes = [int(r)] * m if np.ndim(r) == 0 else [int(v) for v in r]
    if len(sizes) != m:
        raise ValueError("y and r must have the same length")
    if any(not 0 <= yi <= ri for yi, ri in zip(y, sizes)):
        raise ValueError("need 0 <= y_i <= r_i")
    w = weights_for(sizes, rho0, weights) if isinstance(weights, str) else [Fr(x) for x in weights]
    if sum(w) != 1 or any(x < 0 for x in w):
        raise ValueError("weights must be >= 0 and sum to 1")
    s = sum(wi * Fr(yi, ri) for wi, yi, ri in zip(w, y, sizes))
    s_f = float(s)
    rho0_f = float(Fr(rho0))
    alpha_f = float(Fr(alpha))
    wf = [float(x) for x in w]

    def U(p):
        return U_cb_general(s_f, p, sizes, wf, rho0_f)[0]
    ell = lcb_from_U(U, alpha_f, tol)
    for k in range(max_backoff):
        if ell <= 0.0:
            return dict(L=0.0, lam=None, U=None, weights=w, s=s, status="zero")
        _, lam = U_cb_general(s_f, ell, sizes, wf, rho0_f)
        rep = V.verify_cb_general_cell(sizes, w, s, rho0, alpha, ell, lam)
        if rep["certified"]:
            return dict(L=ell, lam=lam, U=rep["U"], weights=w, s=s, status="cb_certified",
                        n_backoff=k)
        ell = ell * (1 - _backoff_factor(k))
    return dict(L=0.0, lam=None, U=None, weights=w, s=s, status="zero")


def lcb_cb_equal_table(m, r, rho0, alpha="1/20"):
    """Certified Chernoff-Bennett entries ell_CB(t), t = 0..mr (equal sizes).  Returns a list
    of (ell, lam) with ell = 0 where the bound is trivial."""
    return [certify_cb(t, m, r, rho0, alpha)[:2] for t in range(m * r + 1)]


# ----------------------------------------------------------------------------- Bernstein
def bernstein_upper(s, p, sizes, weights, rho0):
    """Bernstein tail bound for S_w - p >= s - p (comparator; numerical):
    exp(-eps^2 / (2 sum w_i^2 kappa_i p q + (2/3) b eps)), b = max_i w_i (1 - p)."""
    eps = s - p
    if eps <= 0:
        return 1.0
    q = 1.0 - p
    var = sum(float(wi) ** 2 * kappa_of(ri, rho0) * p * q for ri, wi in zip(sizes, weights))
    b = max(float(wi) for wi in weights) * q
    den = 2.0 * var + 2.0 * b * eps / 3.0
    if den <= 0:
        return 0.0
    return math.exp(-eps * eps / den)


def lcb_bernstein(y, r, rho0, alpha=ALPHA, weights="equal"):
    """Bernstein LCB (comparator; numerical float bisection, not exact-checked)."""
    y = [int(v) for v in np.atleast_1d(y)]
    m = len(y)
    sizes = [int(r)] * m if np.ndim(r) == 0 else [int(v) for v in r]
    w = weights_for(sizes, rho0, weights) if isinstance(weights, str) else [Fr(x) for x in weights]
    s = float(sum(wi * Fr(yi, ri) for wi, yi, ri in zip(w, y, sizes)))
    rho0_f = float(Fr(rho0)) if isinstance(rho0, str) else float(rho0)
    return lcb_from_U(lambda p: bernstein_upper(s, p, sizes, w, rho0_f), float(alpha), 1e-12)
