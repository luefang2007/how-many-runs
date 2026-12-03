"""
roboeval.certify.frontier -- closed forms of Theorem 1 (the certification frontier).

Specification: research/theory/thm1_frontier.md (WP T-1), PLAN section 6 "Theorem 1".
Model M(rho0): m iid clusters, P_i ~ F, Y_i | P_i ~ Bin(r, P_i), rho(F) = Var P/(p(1-p)) <= rho0.
Notation: q = 1 - p, y = p(1 - rho0), w = rho0 p/(q + rho0 p), a = alpha^(1/m),
x = log(1/alpha)/m.

Functions and their status (labels of PLAN section 15):
  pi_star(p, r, rho0)        sup{E_F P^r : p(F) = p, rho(F) <= rho0} = w + (1 - w) y^r
                             [Thm 1(a): known/cited extremal law; proved in T-1].  Float, in the
                             stable forms of T-1 section 5(6).  pi_star_exact: exact rational.
  c_star(m, r, rho0, alpha)  the frontier: root of pi_star(c)^m = alpha [Thm 1(c): new-modest;
                             proved].  Float root (brentq, |error| ~ 1e-16); NUMERICAL value of a
                             proved closed form.
  c_star_certified(...)      the largest float ell with pi_star(ell)^m <= alpha, checked in exact
                             rational arithmetic (roboeval.certify.verify) [CERTIFIED: it is a
                             valid table entry at t = mr; equals the largest float <= c*].
  c_star_cap(m, rho0, alpha) saturation cap a/(a + rho0 (1 - a)) = lim_{r->inf} c* [Thm 1(d);
                             corollary; proved; exact closed form].
  c_star_unequal(sizes, ...) root of prod_i pi_star_{r_i}(c) = alpha [T-1 Remark C.4; proved].
  m_inf, m_min               r-free minimum number of clusters, m > log(1/alpha)/log(1 +
                             (1 - c)/(rho0 c)) [Thm 1(e); new-modest in interpretation; proved;
                             identical in form to the freedom-from-disease herd count].
  m_min_r(c, r, rho0)        smallest m with c*(m, r, rho0) >= c at a given r (search over m).
  c_de(m, r, rho0, alpha)    effective-n Clopper-Pearson at all-success, alpha^(1/n_eff).
  overstatement_ratio        (1 - c*)/(1 - c_DE) at a finite design (exact evaluation).
  overstatement_constant(m)  (e^x - 1)/x: the LIMIT of the ratio when rho0 -> 0, rho0 r -> inf
                             [Thm 1(g); new-modest; proved as a limit only.  T-1 finding 1: at
                             practical designs the ratio can be below 1, e.g. 0.8955 at
                             (5, 10, 0.1); do not quote the constant as a finite-design bound].
  R_m(tau, m)                the general limit when rho0 r -> tau [Thm 1(g); proved; its shape
                             is numerical].
  rho_dagger_all_success     breakdown ICC at the all-success outcome: sup{rho0 : c*(m, r, rho0)
                             >= c} (c* is strictly decreasing in rho0 for r >= 2; T-1 section
                             5(2)).  Bisection in rho0 on the float c*; NUMERICAL to ~1e-12.
                             For outcomes with failures see buehler.rho_dagger_lower.
All functions use alpha = 0.05 by default.  Nothing here is Monte Carlo.
Inputs are validated (ValueError): m a positive integer, r a positive integer or math.inf,
0 <= rho0 <= 1, 0 < alpha < 1 (C-1 review round 1, issue 7).  r = 1 is allowed everywhere: then
pi*(p) = p for every rho0, c* = alpha^(1/m) and the breakdown ICC is 1 whenever c is certified.
"""
import math
from fractions import Fraction as Fr
from numbers import Real

from scipy import optimize

from . import verify as _V

ALPHA = 0.05


# ----------------------------------------------------------------------------- validation
def _check_m(m):
    if isinstance(m, bool) or not isinstance(m, Real) or not math.isfinite(m) or m < 1 \
            or int(m) != m:
        raise ValueError(f"m must be a positive integer, got {m!r}")
    return int(m)


def _check_r(r):
    if isinstance(r, bool) or not isinstance(r, Real):
        raise ValueError(f"r must be a positive integer or math.inf, got {r!r}")
    if math.isinf(r) and r > 0:
        return math.inf
    if not math.isfinite(r) or r < 1 or int(r) != r:
        raise ValueError(f"r must be a positive integer or math.inf, got {r!r}")
    return int(r)


def _check_rho0(rho0):
    try:
        v = float(rho0)
    except (TypeError, ValueError):
        raise ValueError(f"rho0 must be a number in [0, 1], got {rho0!r}")
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"rho0 must be in [0, 1], got {rho0!r}")
    return v


def _check_alpha(alpha):
    try:
        v = float(alpha)
    except (TypeError, ValueError):
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    if not 0.0 < v < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return v


# ----------------------------------------------------------------------------- pi_star
def pi_star(p, r, rho0):
    """sup E_F P^r over F in M(rho0) with mean p (Theorem 1(a)); float, stable near p = 1 and
    near pi* = 0 (T-1 section 5(6)).  r may be math.inf (then the limit w(p))."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    r = _check_r(r)
    rho0 = _check_rho0(rho0)
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    q = 1.0 - p
    y = p * (1.0 - rho0)
    den = q + rho0 * p                      # = 1 - y > 0 for p < 1
    w = rho0 * p / den
    if math.isinf(r):
        return w
    yr = y ** r if y > 0 else 0.0
    val = w + (1.0 - w) * yr
    if val > 0.5:
        # complement 1 - pi* = q (1 - y^r)/(1 - y), with 1 - y^r = -expm1(r log y)
        one_m_yr = -math.expm1(r * math.log(y)) if y > 0 else 1.0
        return 1.0 - q * one_m_yr / den
    return val


def one_minus_pi_star(p, r, rho0):
    """1 - pi*(p) = q (1 - y^r)/(1 - y), without cancellation near p = 1."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    r = _check_r(r)
    rho0 = _check_rho0(rho0)
    if p >= 1.0:
        return 0.0
    if p <= 0.0:
        return 1.0
    q = 1.0 - p
    y = p * (1.0 - rho0)
    den = q + rho0 * p
    if math.isinf(r):
        return q / den
    one_m_yr = -math.expm1(r * math.log(y)) if y > 0 else 1.0
    return q * one_m_yr / den


def pi_star_exact(p0, r, rho0):
    """Exact rational pi*(p0); p0 float/Fraction, rho0 exact (string/Fraction/int)."""
    p = Fr(p0) if not isinstance(p0, Fr) else p0
    return _V.pistar(p, r, Fr(rho0) if not isinstance(rho0, Fr) else rho0)


def two_point_law(p, rho0):
    """The extremal law F*_p = w delta_1 + (1 - w) delta_y: ([y, 1], [1 - w, w])."""
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p!r}")
    rho0 = _check_rho0(rho0)
    y = p * (1.0 - rho0)
    den = 1.0 - y
    w = rho0 * p / den if den > 0 else 1.0
    return [y, 1.0], [1.0 - w, w]


# ----------------------------------------------------------------------------- frontier
def c_star(m, r, rho0, alpha=ALPHA):
    """Theorem 1(c): unique root of pi*(c)^m = alpha.  r = math.inf gives the cap; r = 1 gives
    alpha^(1/m) for every rho0 (pi*(p) = p)."""
    m, r = _check_m(m), _check_r(r)
    rho0, alpha = _check_rho0(rho0), _check_alpha(alpha)
    a = alpha ** (1.0 / m)
    if math.isinf(r):
        return c_star_cap(m, rho0, alpha)
    if rho0 == 0.0:
        return alpha ** (1.0 / (m * r))
    if rho0 == 1.0 or r == 1:
        return a
    log_a = math.log(a)

    def f(c):
        return math.log(max(pi_star(c, r, rho0), 1e-300)) - log_a
    return optimize.brentq(f, 1e-300, 1.0, xtol=1e-17, rtol=8.9e-16, maxiter=400)


def c_star_cap(m, rho0, alpha=ALPHA):
    """Saturation cap lim_{r -> inf} c* = a/(a + rho0 (1 - a)) (Theorem 1(d)(3))."""
    m, rho0, alpha = _check_m(m), _check_rho0(rho0), _check_alpha(alpha)
    a = alpha ** (1.0 / m)
    return a / (a + rho0 * (1.0 - a))


def c_star_certified(m, r, rho0, alpha="1/20"):
    """Largest float ell with pi*(ell)^m <= alpha, checked exactly (verify_ceiling_cell).
    rho0 and alpha must be exact (decimal strings such as "0.1" and "1/20").  r = 1: the check
    is ell^m <= alpha (pi*(p) = p), i.e. the exact Clopper-Pearson value at m successes out of
    m, for every rho0."""
    m, r = _check_m(m), _check_r(r)
    if math.isinf(r):
        raise ValueError("c_star_certified needs a finite r")
    rho0_fr = _V._exact(rho0, "rho0")
    alpha_fr = _V._exact(alpha, "alpha")
    _check_rho0(rho0_fr)
    _check_alpha(alpha_fr)
    ell = c_star(m, r, float(rho0_fr), float(alpha_fr))

    def ok(x):
        return _V.verify_ceiling_cell(m, r, rho0_fr, alpha_fr, x)["certified"]
    while not ok(ell):
        ell = math.nextafter(ell, 0.0)
    while ell < 1.0:
        nxt = math.nextafter(ell, 2.0)
        if not ok(nxt):
            break
        ell = nxt
    return ell


def c_star_unequal(sizes, rho0, alpha=ALPHA):
    """All-success frontier with cluster sizes r_1..r_m: root of prod_i pi*_{r_i}(c) = alpha
    (T-1 Remark C.4)."""
    sizes = [_check_r(s) for s in sizes]
    if not sizes or any(math.isinf(s) for s in sizes):
        raise ValueError("sizes must be a non-empty list of positive integers")
    rho0, alpha = _check_rho0(rho0), _check_alpha(alpha)
    la = math.log(alpha)

    def f(c):
        return sum(math.log(max(pi_star(c, ri, rho0), 1e-300)) for ri in sizes) - la
    return optimize.brentq(f, 1e-300, 1.0, xtol=1e-17, rtol=8.9e-16, maxiter=400)


# ----------------------------------------------------------------------------- design
def m_inf(c, rho0, alpha=ALPHA):
    """m_inf(c) = log(1/alpha)/log(1 + (1 - c)/(rho0 c)) (Theorem 1(e)); rho0 in (0, 1]."""
    c, rho0, alpha = float(c), _check_rho0(rho0), _check_alpha(alpha)
    if not 0.0 < c < 1.0:
        raise ValueError("c must be in (0, 1)")
    if rho0 <= 0.0:
        raise ValueError("m_inf needs rho0 > 0 (at rho0 = 0 one cluster suffices; see m_min)")
    return math.log(1.0 / alpha) / math.log1p((1.0 - c) / (rho0 * c))


def m_min(c, rho0, alpha=ALPHA):
    """Smallest m that certifies c for some r (Theorem 1(e)), including the edge cases
    rho0 = 0 (m = 1 suffices for every c < 1) and rho0 = 1 (m >= log(1/alpha)/log(1/c))."""
    c = float(c)
    rho0, alpha = _check_rho0(rho0), _check_alpha(alpha)
    if not 0.0 < c < 1.0:
        raise ValueError("c must be in (0, 1)")
    if rho0 == 0.0:
        return 1
    if rho0 >= 1.0:
        return int(math.ceil(math.log(1.0 / alpha) / math.log(1.0 / c) - 1e-12))
    return int(math.floor(m_inf(c, rho0, alpha))) + 1


def m_min_r(c, r, rho0, alpha=ALPHA, m_max=10 ** 6):
    """Smallest m with c*(m, r, rho0) >= c at the given r (c* is increasing in m)."""
    c = float(c)
    if not 0.0 < c < 1.0:
        raise ValueError("c must be in (0, 1)")
    r, rho0, alpha = _check_r(r), _check_rho0(rho0), _check_alpha(alpha)
    lo, hi = 1, 1
    while c_star(hi, r, rho0, alpha) < c:
        hi *= 2
        if hi > m_max:
            return None
    while lo < hi:
        mid = (lo + hi) // 2
        if c_star(mid, r, rho0, alpha) >= c:
            hi = mid
        else:
            lo = mid + 1
    return lo


def c_de(m, r, rho0, alpha=ALPHA):
    """Effective-n Clopper-Pearson value at all-success: alpha^(1/n_eff),
    n_eff = m r/(1 + (r - 1) rho0)."""
    m, r = _check_m(m), _check_r(r)
    rho0, alpha = _check_rho0(rho0), _check_alpha(alpha)
    if math.isinf(r):
        raise ValueError("c_de needs a finite r")
    n_eff = m * r / (1.0 + (r - 1.0) * rho0)
    return alpha ** (1.0 / n_eff)


def overstatement_ratio(m, r, rho0, alpha=ALPHA):
    """(1 - c*)/(1 - c_DE) at a finite design (Theorem 1(g) studies its limits)."""
    cs = c_star(m, r, rho0, alpha)
    cd = c_de(m, r, rho0, alpha)
    return (1.0 - cs) / (1.0 - cd)


def overstatement_constant(m, alpha=ALPHA):
    """(e^x - 1)/x with x = log(1/alpha)/m: the limit of overstatement_ratio as rho0 -> 0 with
    rho0 r -> inf (Theorem 1(g)).  An asymptotic constant, not a finite-design bound."""
    m, alpha = _check_m(m), _check_alpha(alpha)
    x = math.log(1.0 / alpha) / m
    return math.expm1(x) / x


def efficiency_constant(m, alpha=ALPHA):
    """x/(e^x - 1) = 1/overstatement_constant (P1's R(m))."""
    return 1.0 / overstatement_constant(m, alpha)


def R_m(tau, m, alpha=ALPHA):
    """Limit of (1 - c*)/(1 - c_DE) when rho0 -> 0 and rho0 r -> tau in (0, inf) (Theorem 1(g)):
    tau s(tau)/(x (1 + tau)), s(tau) the positive root of s (a - e^{-tau (1 + s)}) = 1 - a."""
    m, alpha = _check_m(m), _check_alpha(alpha)
    tau = float(tau)
    if not 0.0 < tau < math.inf:
        raise ValueError("tau must be in (0, inf)")
    x = math.log(1.0 / alpha) / m
    a = math.exp(-x)

    def G(s):
        return s * (a - math.exp(-tau * (1.0 + s))) - (1.0 - a)
    s_lo = max(x / tau - 1.0, 0.0) + 1e-15        # left end of the set where a > e^{-tau(1+s)}
    s_hi = max(2.0 * s_lo, 1.0)
    while G(s_hi) < 0:
        s_hi *= 2.0
    s = optimize.brentq(G, s_lo, s_hi, xtol=1e-15, rtol=1e-15)
    return tau * s / (x * (1.0 + tau))


# ----------------------------------------------------------------------------- breakdown ICC
def rho_dagger_all_success(m, r, c, alpha=ALPHA, tol=1e-13):
    """Breakdown ICC at the all-success outcome: sup{rho0 in [0, 1] : c*(m, r, rho0) >= c}.
    Returns 1.0 if c <= alpha^(1/m) (certified even with no ICC assumption) and None if
    c > alpha^(1/(mr)) (not certified even under independence).  c* is continuous and strictly
    decreasing in rho0 for r >= 2 (Theorem 1(d)), so bisection applies.  At r = 1, c* does not
    depend on rho0, so the answer is 1.0 or None."""
    m, r, alpha = _check_m(m), _check_r(r), _check_alpha(alpha)
    c = float(c)
    if not 0.0 < c < 1.0:
        raise ValueError("c must be in (0, 1)")
    if c <= c_star(m, r, 1.0, alpha):
        return 1.0
    if c > c_star(m, r, 0.0, alpha):
        return None
    lo, hi = 0.0, 1.0                       # c*(lo) >= c > c*(hi)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if c_star(m, r, mid, alpha) >= c:
            lo = mid
        else:
            hi = mid
    return lo
