"""
roboeval.certify.verify -- the trust base of roboeval.certify (WP C-1).

Port of the revision-2 checker research/theory/checks/T2/t2_verify.py (WP T-2), specified in
research/theory/thm2_certified_buehler.md, sections 4.4.6, 4.5, 4.6 and 5.  Extended by C-1 with
(i) binomial cells (rho0 = 0 or r = 1), (ii) Chernoff-Bennett cells for unequal cluster sizes
(route (a), Theorem 2(e)), and (iii) verification of a whole shipped lookup table (the running
maximum of Corollary B.2).

This module is pure Python (fractions, math, json, csv, gzip).  It imports nothing from numpy or
scipy and nothing from the search code (moment_sets.py, buehler.py, route_a.py); the search code
calls it.  Every float is read exactly (float.fromhex, or Fraction(float)); every check is done in
exact rational arithmetic.  No check uses `assert`: every failure raises CertificateError, so
`python -O` changes nothing.

WHAT IS CERTIFIED (mathematical consequences of the cited lemmas, given that the check passes):

  kind "exact"    verify_certificate(cert, m, r, j, rho0, alpha, p0) returns an exact rational U
                  with  U >= S(t, p0) = sup{P_F(T >= t) : F in M(rho0), p(F) <= p0},  t = m r - j
                  (thm2 Theorem D, with Lemmas 0, C, D1-D5 and Theorem 1(a)).  The cell is an
                  ARGUMENT taken from the table being certified; the certificate's own metadata
                  must equal it and are never taken as the cell.
  kind "ceiling"  verify_ceiling_cell(m, r, rho0, alpha, p0): U = pi*(p0)^m = S(mr, p0) exactly
                  (Theorem 1(a)); r >= 1 (at r = 1, pi*(p0) = p0 and U = p0^m).
  kind "binomial" verify_binomial_cell(m, r, t, rho0, alpha, p0), allowed only when rho0 = 0 or
                  r = 1: then T ~ Bin(mr, p) for every F in the class (M(0) holds only point
                  masses; with r = 1 every cluster is Bernoulli(p)), so U = P(Bin(mr, p0) >= t)
                  = S(t, p0) exactly (exact Clopper-Pearson).
  kind "cb"       verify_cb_cell(m, r, t, rho0, alpha, p0, lam): Chernoff-Bennett (route (a),
                  equal sizes, weights 1/m) at ONE stated lam >= 0, with rigorous rational upper
                  bounds on the exponentials:  U >= U_CB(t/(mr), p0) >= S(t, p0)  (Theorem 2(e));
                  r >= 1 (kappa = 1 at r = 1).
                  verify_cb_general_cell(...) does the same for unequal sizes r_i and fixed
                  weights w_i (statistic S_w = sum_i w_i Ybar_i; valid under the common-mean
                  proviso of Theorem 2(e)(4)).
  In every case "certified" means U <= alpha; then the table value p0 at that t is a valid
  Buehler-type value by Corollary B.2.  verify_lookup_table additionally re-derives the shipped
  column L(t) = max_{t' <= t} ell(t') from the certified entries ell and compares it exactly.
  Binding (tables and CELLS.csv): an "exact" entry is matched to a certificate by its FULL cell
  (m, r, j, rho0, alpha, p0), every certificate serves at most one entry, and the match is then
  re-checked field by field by verify_certificate.  In verify_lookup_table the per-entry results
  are keyed by row index, so the serial and the parallel (workers > 1) modes give identical
  verdicts (C-1 review round 1, issue 1: before this fix, the parallel mode keyed results by
  certificate only and could accept an entry at a different alpha).

WHAT IS NOT CERTIFIED HERE: anything numerical (lower bounds S_lo, the upper bracket p_hi, gaps),
the model assumptions themselves (iid clusters, conditionally iid Bernoulli rollouts, equal r for
"exact", the value of rho0), and that the caller passed the cell the user meant.

Certificate checks for "exact" (thm2 section 4.4.6):
  (0) well-formedness and binding: types, lengths (every direction has length n = min(j,r)+1),
      index ranges (coordinates in range(n), cut indices in range(K)), canonical multiplier keys,
      unique integer node ids, each node exactly one of split / empty / leaf, every node reached
      exactly once, cell parameters in range (1 <= m, 2 <= r, 0 <= j <= m r, 0 <= rho0 <= 1,
      0 < alpha < 1, 0 <= p0 <= 1) and equal to the certificate metadata (tail certificates need
      r >= 2: with r = 1, T ~ Bin(m, p) under every F, and the "binomial" kind is exact);
  (1) each cut k: lam_k >= 0; for an LP cut z_k >= 0 and the residual
        V_k(u) = sum_d lam_kd beta_d(u) - y0 - y1 u - z u^2
      has max over [0,1] <= eps_k (exact Bernstein subdivision), and
        y0 + y1 p0 + z s0 + eps_k <= beta_f_k   (s0 = p0^2 + rho0 p0 (1 - p0));
      for the Theorem 1(a) cut (lam = e_0): pi*(p0) <= beta_f_k;
  (2) root box [0, root_hi] contains C_j: for each d, root_hi_d >= 1, or some cut has
      lam_kd > 0 and beta_f_k <= lam_kd root_hi_d;
  (3) splits at points strictly inside the box (children partition it); reductions hi_d -> v
      only if the witness cut k has lam_kd > 0 and lam_kd v >= beta_f_k - sum_{e != d} lam_ke lo_e;
  (4) each leaf is either empty (lam_k . lo > beta_f_k for the stated k) or carries the bound
        min(G(hi), G(lo) + mu.b + sum_d max(rho_d lo_d, rho_d hi_d) - c.lo),
        c = grad G(hi), rho = c - A^T mu, mu >= 0;  U = max over the bounded leaves.

Command line (run from code/ as `python -m roboeval.certify.verify ...`, or run this file):
  verify.py CELLS.csv [CERTFILE ...]
      CELLS.csv columns: kind (exact | ceiling | binomial | cb), m, r, j, rho0, alpha, p0_hex,
      lam_hex, claimed.  As in t2_verify.py (revision 2), plus the kind "binomial".
  verify.py --table TABLE.csv [CERTFILE ...] [--workers N]
      a lookup table written by roboeval.certify.buehler (columns described in
      verify_lookup_table); every nonzero entry is re-checked against its own cell and the
      shipped running maximum is re-derived.
  Exit status 1 if anything is rejected, missing, or claimed certified but not certified.
"""
import csv
import gzip
import json
import math
import sys
import time
from fractions import Fraction as Fr


class CertificateError(Exception):
    """A certificate or table cell is malformed, does not match its cell, or fails a check."""


def need(cond, msg):
    if not cond:
        raise CertificateError(msg)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _hexf(h, what):
    need(isinstance(h, str) and "0x" in h.lower(), f"{what}: float must be a float.hex string")
    try:
        v = float.fromhex(h)
    except (ValueError, OverflowError):
        raise CertificateError(f"{what}: not a float.hex string: {h!r}")
    need(math.isfinite(v), f"{what}: non-finite float")
    return Fr(v)


def _exact(x, what):
    """Exact rational from a Fraction, an int or a string ("0.1", "1/20"); floats refused."""
    if isinstance(x, Fr):
        return x
    if _is_int(x):
        return Fr(x)
    if isinstance(x, str):
        try:
            return Fr(x.strip())
        except (ValueError, ZeroDivisionError):
            raise CertificateError(f"{what}: not an exact rational: {x!r}")
    raise CertificateError(f"{what} must be exact (Fraction, int or string), got {type(x).__name__}")


def _p0(x, what="p0"):
    """p0 from a float (exact dyadic), a float.hex string or a Fraction."""
    if isinstance(x, float):
        need(math.isfinite(x), f"{what}: non-finite")
        return Fr(x)
    if isinstance(x, str):
        return _hexf(x, what)
    return _exact(x, what)


def _check_cell(m, r, j, rho0, alpha, p0, min_r=2):
    """Range checks of a cell.  min_r = 2 for tail certificates (the residual polynomial of
    Lemma D3 divides by r (r - 1)); min_r = 1 for the ceiling and Chernoff-Bennett cells, which
    are exact for r = 1 as well (pi*(p) = p and kappa = 1 there)."""
    need(_is_int(m) and _is_int(r) and _is_int(j), "m, r, j must be integers")
    need(m >= 1, "m >= 1 required")
    need(r >= min_r, f"r >= {min_r} required")
    need(0 <= j <= m * r, "0 <= j <= m r required")
    need(0 <= rho0 <= 1, "0 <= rho0 <= 1 required")
    need(0 < alpha < 1, "0 < alpha < 1 required")
    need(0 <= p0 <= 1, "0 <= p0 <= 1 required")


# ----------------------------------------------------------------------------- polynomials
def trunc_pow(pi, m, j):
    """Coefficients 0..j of (sum_d pi_d z^d)^m (exact)."""
    out = [Fr(1)] + [Fr(0)] * j
    for _ in range(m):
        new = [Fr(0)] * (j + 1)
        for a in range(j + 1):
            if out[a] == 0:
                continue
            for b in range(min(len(pi), j + 1 - a)):
                new[a + b] += out[a] * pi[b]
        out = new
    return out


def G_val(pi, m, j):
    """G_j(pi) = P(at most j failures in total) when P(cluster has d failures) = pi_d."""
    return sum(trunc_pow(pi, m, j))


def G_grad(pi, m, j):
    Q = trunc_pow(pi, m - 1, j)
    cs, acc = [], Fr(0)
    for q in Q:
        acc += q
        cs.append(acc)
    return [m * cs[j - d] for d in range(len(pi))]


def pistar(p0, r, rho0):
    """pi*(p0) = sup E_F P^r over M(rho0) at mean p0 (Theorem 1(a)); exact."""
    y = p0 * (1 - rho0)
    w = rho0 * p0 / (1 - y) if y != 1 else Fr(1)
    return w + (1 - w) * y ** r


# ----------------------------------------------------------------------------- Bernstein
def split_half(c):
    """Exact de Casteljau split at 1/2 (integers; children carry an extra 2^n denominator)."""
    n = len(c) - 1
    cur = list(c)
    left, right_rev = [cur[0] << n], [cur[n] << n]
    for k in range(1, n + 1):
        cur = [cur[i] + cur[i + 1] for i in range(n - k + 1)]
        left.append(cur[0] << (n - k))
        right_rev.append(cur[-1] << (n - k))
    return left, right_rev[::-1]


def bernstein_upper(coeffs, tol=Fr(1, 2 ** 43), dmax=40):
    """Rigorous upper bound on max_[0,1] sum_k c_k b_{k,n}(u), for ANY tol > 0 and dmax >= 0
    (tol and dmax affect only tightness): the final pieces cover [0,1] and on each piece the
    maximum is at most the largest Bernstein coefficient (convex-hull property)."""
    n = len(coeffs) - 1
    D = 1
    for c in coeffs:
        D = D * c.denominator // math.gcd(D, c.denominator)
    ints = [c.numerator * (D // c.denominator) for c in coeffs]
    lb = max(Fr(ints[0], D), Fr(ints[-1], D))
    stack, ub = [(ints, 0)], None
    while stack:
        c, depth = stack.pop()
        den = D << (n * depth)
        lb = max(lb, Fr(c[0], den), Fr(c[-1], den))
        u = Fr(max(c), den)
        if u <= lb + tol or depth >= dmax:
            ub = u if ub is None or u > ub else ub
            continue
        L, R = split_half(c)
        stack += [(L, depth + 1), (R, depth + 1)]
    return ub


def residual_coeffs(lam, y0, y1, z, r, n):
    """Bernstein coefficients (degree r) of V(u) = sum_{d<n} lam_d beta_d(u) - y0 - y1 u - z u^2
    (thm2 Lemma D3): v_k = lam_{r-k} 1{r-k < n} - y0 - y1 k/r - z k(k-1)/(r(r-1))."""
    coeffs = []
    for k in range(r + 1):
        d = r - k
        v = lam[d] if d < n else Fr(0)
        coeffs.append(v - y0 - y1 * Fr(k, r) - z * Fr(k * (k - 1), r * (r - 1)))
    return coeffs


# ----------------------------------------------------------------------------- exact cells
_CERT_KEYS = {"m", "r", "j", "rho0", "p0", "alpha", "root_hi", "cuts", "nodes"}
_CUT_KEYS = {"kind", "lam", "y", "beta_f"}
_NODE_KEYS = {"id", "split", "empty", "mu", "red"}


def verify_certificate(cert, m, r, j, rho0, alpha, p0):
    """Check a tail certificate against the table cell (m, r, j, rho0, alpha, p0).
    rho0, alpha: exact (Fraction, int or string); p0: float, float.hex string or Fraction.
    Returns a report dict with the exact U; raises CertificateError on any failure."""
    rho0 = _exact(rho0, "cell rho0")
    alpha = _exact(alpha, "cell alpha")
    p0 = _p0(p0, "cell p0")
    _check_cell(m, r, j, rho0, alpha, p0)
    # ---- (0) binding of the certificate to the cell
    need(isinstance(cert, dict), "certificate must be a JSON object")
    need(set(cert.keys()) == _CERT_KEYS, f"certificate keys must be exactly {sorted(_CERT_KEYS)}")
    need(_is_int(cert["m"]) and cert["m"] == m, "certificate m differs from the cell")
    need(_is_int(cert["r"]) and cert["r"] == r, "certificate r differs from the cell")
    need(_is_int(cert["j"]) and cert["j"] == j, "certificate j differs from the cell")
    need(isinstance(cert["rho0"], str) and _exact(cert["rho0"], "cert rho0") == rho0,
         "certificate rho0 differs from the cell")
    need(isinstance(cert["alpha"], str) and _exact(cert["alpha"], "cert alpha") == alpha,
         "certificate alpha differs from the cell")
    need(_hexf(cert["p0"], "cert p0") == p0, "certificate p0 differs from the cell")
    n = min(j, r) + 1          # coordinates d = 0..min(j, r)
    s0 = p0 * p0 + rho0 * p0 * (1 - p0)
    # ---- (1) cuts
    need(isinstance(cert["cuts"], list), "cuts must be a list")
    A, B = [], []
    max_eps = None
    e0 = [Fr(1)] + [Fr(0)] * (n - 1)
    for idx, c in enumerate(cert["cuts"]):
        need(isinstance(c, dict) and set(c.keys()) == _CUT_KEYS, f"cut {idx}: bad keys")
        need(isinstance(c["lam"], list) and len(c["lam"]) == n,
             f"cut {idx}: direction length must be n = {n}")
        lam = [_hexf(h, f"cut {idx} lam") for h in c["lam"]]
        need(all(v >= 0 for v in lam), f"cut {idx}: negative direction")
        bf = _hexf(c["beta_f"], f"cut {idx} beta_f")
        if c["kind"] == "thm1a":
            need(lam == e0, f"cut {idx}: thm1a cut must be e_0")
            need(c["y"] is None, f"cut {idx}: thm1a cut has no dual triple")
            beta = pistar(p0, r, rho0)                        # Theorem 1(a)
        elif c["kind"] == "lp":
            need(isinstance(c["y"], list) and len(c["y"]) == 3, f"cut {idx}: y must be [y0, y1, z]")
            y0, y1, z = [_hexf(h, f"cut {idx} y") for h in c["y"]]
            need(z >= 0, f"cut {idx}: z must be >= 0")
            eps = bernstein_upper(residual_coeffs(lam, y0, y1, z, r, n))
            max_eps = eps if max_eps is None or eps > max_eps else max_eps
            beta = y0 + y1 * p0 + z * s0 + eps
        else:
            raise CertificateError(f"cut {idx}: unknown kind {c['kind']!r}")
        need(beta <= bf, f"cut {idx}: beta_f is not an upper bound on beta")
        A.append(lam)
        B.append(bf)
    K = len(A)
    # ---- (2) root box
    need(isinstance(cert["root_hi"], list) and len(cert["root_hi"]) == n,
         f"root_hi must have length n = {n}")
    root_hi = [_hexf(h, "root_hi") for h in cert["root_hi"]]
    need(all(v >= 0 for v in root_hi), "root_hi must be >= 0")
    for d in range(n):
        ok = root_hi[d] >= 1 or any(A[k][d] > 0 and B[k] <= A[k][d] * root_hi[d] for k in range(K))
        need(ok, f"root box does not contain C_j in coordinate {d}")
    # ---- (3)-(4) tree
    need(isinstance(cert["nodes"], list), "nodes must be a list")
    nodes = {}
    for nd in cert["nodes"]:
        need(isinstance(nd, dict) and set(nd.keys()) <= _NODE_KEYS and "id" in nd,
             "node: bad keys")
        need(_is_int(nd["id"]) and nd["id"] not in nodes, "node id must be a unique integer")
        need(sum(key in nd for key in ("split", "empty", "mu")) == 1,
             f"node {nd['id']}: must be exactly one of split / empty / leaf (mu)")
        nodes[nd["id"]] = nd
    need(0 in nodes, "no root node (id 0)")

    def coord(d, what):
        need(_is_int(d) and 0 <= d < n, f"{what}: coordinate must be an integer in range({n})")
        return d

    def cut_index(k, what):
        need(_is_int(k) and 0 <= k < K, f"{what}: cut index must be an integer in range({K})")
        return k

    stack = [(0, [Fr(0)] * n, list(root_hi))]
    U, n_leaf, n_empty, seen = None, 0, 0, set()
    while stack:
        i, lo, hi = stack.pop()
        need(i in nodes, f"node {i} missing")
        need(i not in seen, f"node {i} visited twice")
        seen.add(i)
        nd = nodes[i]
        hi = list(hi)
        red = nd.get("red", [])
        need(isinstance(red, list), f"node {i}: red must be a list")
        for item in red:
            need(isinstance(item, list) and len(item) == 3, f"node {i}: reduction must be [d, v, k]")
            d = coord(item[0], f"node {i} reduction")
            v = _hexf(item[1], f"node {i} reduction value")
            k = cut_index(item[2], f"node {i} reduction witness")
            need(A[k][d] > 0, f"node {i}: reduction witness has lam_kd = 0")
            rest = sum(A[k][e] * lo[e] for e in range(n) if e != d)
            need(A[k][d] * v >= B[k] - rest, f"node {i}: reduction witness fails")
            if v < hi[d]:
                hi[d] = v
        if "split" in nd:
            sp = nd["split"]
            need(isinstance(sp, list) and len(sp) == 4, f"node {i}: split must be [d, mid, a, b]")
            d = coord(sp[0], f"node {i} split")
            mid = _hexf(sp[1], f"node {i} split point")
            a, b = sp[2], sp[3]
            need(_is_int(a) and _is_int(b) and a != b, f"node {i}: child ids must be distinct ints")
            need(lo[d] < mid < hi[d], f"node {i}: split point not inside the box")
            hl = list(hi)
            hl[d] = mid
            lr = list(lo)
            lr[d] = mid
            stack += [(a, lo, hl), (b, lr, hi)]
            continue
        n_leaf += 1
        if "empty" in nd:
            k = cut_index(nd["empty"], f"node {i} empty witness")
            need(sum(A[k][d] * lo[d] for d in range(n)) > B[k], f"node {i}: leaf not provably empty")
            n_empty += 1
            continue
        need(isinstance(nd["mu"], dict), f"node {i}: mu must be an object")
        mu = {}
        for kk, h in nd["mu"].items():
            try:
                k = int(kk)
            except ValueError:
                raise CertificateError(f"node {i}: multiplier key {kk!r} is not an integer")
            need(isinstance(kk, str) and kk == str(k), f"node {i}: multiplier key {kk!r} not canonical")
            cut_index(k, f"node {i} multiplier")
            mu[k] = _hexf(h, f"node {i} multiplier")
            need(mu[k] >= 0, f"node {i}: negative multiplier")
        ub = G_val(hi, m, j)
        if mu:
            c = G_grad(hi, m, j)
            rho = [c[d] - sum(A[k][d] * v for k, v in mu.items()) for d in range(n)]
            lin = (G_val(lo, m, j) + sum(v * B[k] for k, v in mu.items())
                   + sum(max(rho[d] * lo[d], rho[d] * hi[d]) for d in range(n))
                   - sum(c[d] * lo[d] for d in range(n)))
            ub = min(ub, lin)
        U = ub if U is None or ub > U else U
    need(seen == set(nodes), "unreachable nodes in the certificate")
    need(U is not None, "no bounded leaf (C_j is never empty, so such a certificate is wrong)")
    return dict(kind="exact", m=m, r=r, j=j, rho0=rho0, alpha=alpha, p0=p0, U=U,
                certified=(U <= alpha), n_cuts=K, n_leaves=n_leaf, n_empty=n_empty,
                max_eps=max_eps)


def verify_ceiling_cell(m, r, rho0, alpha, p0):
    """t = m r (j = 0): S(mr, p0) = pi*(p0)^m exactly (Theorem 1(a)); check <= alpha.
    r = 1 is allowed: then pi*(p0) = p0 exactly and U = p0^m = P(Bin(m, p0) >= m)."""
    rho0 = _exact(rho0, "cell rho0")
    alpha = _exact(alpha, "cell alpha")
    p0 = _p0(p0)
    _check_cell(m, r, 0, rho0, alpha, p0, min_r=1)
    U = pistar(p0, r, rho0) ** m
    return dict(kind="ceiling", m=m, r=r, j=0, rho0=rho0, alpha=alpha, p0=p0, U=U,
                certified=(U <= alpha))


def binomial_tail(n, t, p):
    """Exact P(Bin(n, p) >= t) for rational p."""
    if t <= 0:
        return Fr(1)
    if t > n:
        return Fr(0)
    q = 1 - p
    return sum(math.comb(n, k) * p ** k * q ** (n - k) for k in range(t, n + 1))


def verify_binomial_cell(m, r, t, rho0, alpha, p0):
    """rho0 = 0 or r = 1: T ~ Bin(m r, p) under every F in the class, so
    S(t, p0) = P(Bin(mr, p0) >= t) exactly (exact Clopper-Pearson); check <= alpha."""
    rho0 = _exact(rho0, "cell rho0")
    alpha = _exact(alpha, "cell alpha")
    p0 = _p0(p0)
    need(_is_int(m) and _is_int(r) and _is_int(t), "m, r, t must be integers")
    need(m >= 1 and r >= 1, "m >= 1 and r >= 1 required")
    need(0 <= t <= m * r, "0 <= t <= m r required")
    need(0 <= rho0 <= 1, "0 <= rho0 <= 1 required")
    need(rho0 == 0 or r == 1, "binomial cells need rho0 = 0 or r = 1")
    need(0 < alpha < 1, "0 < alpha < 1 required")
    need(0 <= p0 <= 1, "0 <= p0 <= 1 required")
    U = binomial_tail(m * r, t, p0)
    return dict(kind="binomial", m=m, r=r, j=m * r - t, rho0=rho0, alpha=alpha, p0=p0, U=U,
                certified=(U <= alpha))


# ----------------------------------------------------------------------------- Chernoff-Bennett
_EXP_BITS = 256


def _ceil_dyadic(x, bits=_EXP_BITS):
    """A dyadic rational >= x: the smallest multiple of 2^-g that is >= x, with
    g = bits + max(0, -e) and e = (bit length of the numerator) - (bit length of the
    denominator), so 2^(e-1) < x < 2^(e+1) for x > 0.

    When e >= 0 (in particular for x >= 2) the grain is 2^-bits, as in C-1's original absolute
    rounding; when e < 0 the grain is 2^(e-bits) < 2^(1-bits) x, so the rounding error is
    RELATIVE, below 2^(1-bits) x.  WP C-1b fix (research/checks/wave_a_integration/
    route_a_vacuity_check.log): with the absolute 2^-256 grain, exp_upper(a) >= 2^-256 for every
    a, so e^{-lam s} with lam s > 256 ln 2 ~ 177.4 (or near it) was overstated by a large
    relative amount, the Chernoff-Bennett check failed and route (a) returned 0 (e.g. 20x10 with
    2 failures, 30x10 with 3, 10x50 with 2, at rho0 = 0.1).
    Soundness does not depend on e: any g gives a value >= x.  The grid of multiples of 2^-g
    contains the grid of multiples of 2^-bits (g >= bits), so the result is never larger than
    the original absolute rounding: every bound that passed before still passes."""
    n, d = x.numerator, x.denominator
    if n <= 0:
        q = -((-(n << bits)) // d)
        return Fr(q, 1 << bits)
    e = n.bit_length() - d.bit_length()
    g = bits + max(0, -e)
    q = -((-(n << g)) // d)
    return Fr(q, 1 << g)


def exp_upper(a):
    """Rational upper bound on e^a for rational a.  With b = a / 2^k, |b| <= 1/4:
    e^b <= sum_{i<=N} b^i/i! + 2 |b|^(N+1)/(N+1)!  (Lagrange remainder, e^xi <= e^(1/4) < 2),
    then k squarings; every intermediate value is rounded UP (_ceil_dyadic), and squaring is
    increasing on positive numbers, so the result is >= e^a.  The rounding is relative for
    values below 1 (C-1b), so the relative error stays near 2^k 2^-250 for every a, also for
    a << -177 where the earlier absolute 2^-256 grain dominated e^a."""
    a = Fr(a)
    if a == 0:
        return Fr(1)
    b, k = a, 0
    while abs(b) > Fr(1, 4):
        b /= 2
        k += 1
    N = 40
    term, S = Fr(1), Fr(1)
    for i in range(1, N + 1):
        term = term * b / i
        S += term
    rem = 2 * abs(term) * abs(b) / (N + 1)
    up = _ceil_dyadic(S + rem)
    for _ in range(k):
        up = _ceil_dyadic(up * up)
    return up


def cb_upper(s, p0, weights, kappas, lam):
    """Exact rational upper bound on e^{-lam s} prod_i M(lam w_i; p0, kappa_i) (Theorem 2(e)),
    M(theta; p, kappa) = w_kappa e^theta + (1 - w_kappa) e^{theta y_kappa},
    y_kappa = p (1 - kappa), w_kappa = kappa p / (1 - y_kappa).  lam None: the s = 1 limit."""
    need(len(weights) == len(kappas) and len(weights) >= 1, "weights / kappas mismatch")
    need(all(w >= 0 for w in weights) and sum(weights) == 1, "weights must be >= 0 and sum to 1")
    need(all(0 <= kp <= 1 for kp in kappas), "kappa must be in [0, 1]")
    need(0 <= p0 <= 1, "0 <= p0 <= 1 required")
    if lam is None:
        need(s == 1, "lam = None is allowed only at s = 1")
        out = Fr(1)
        for wi, kp in zip(weights, kappas):
            y = p0 * (1 - kp)
            wk = kp * p0 / (1 - y) if y != 1 else Fr(1)
            out *= wk if wi > 0 else Fr(1)
        return out
    need(lam >= 0, "lam must be >= 0")
    out = exp_upper(-lam * s)
    cache = {}
    for wi, kp in zip(weights, kappas):
        key = (wi, kp)
        if key not in cache:
            y = p0 * (1 - kp)
            wk = kp * p0 / (1 - y) if y != 1 else Fr(1)
            cache[key] = wk * exp_upper(lam * wi) + (1 - wk) * exp_upper(lam * wi * y)
        out *= cache[key]
    return out


def verify_cb_cell(m, r, t, rho0, alpha, p0, lam):
    """Route (a), equal sizes r, weights 1/m, kappa = (1 + (r-1) rho0)/r, s = t/(mr):
    U = exact upper bound on e^{-lam s} prod M(lam/m) >= U_CB(s, p0) >= S(t, p0).
    r = 1 is allowed (kappa = 1: the Chernoff bound for Bin(m, p0))."""
    rho0 = _exact(rho0, "cell rho0")
    alpha = _exact(alpha, "cell alpha")
    p0 = _p0(p0)
    need(_is_int(m) and _is_int(r) and _is_int(t), "m, r, t must be integers")
    need(0 <= t <= m * r, "0 <= t <= m r required")
    _check_cell(m, r, m * r - t, rho0, alpha, p0, min_r=1)
    if lam is not None:
        lam = _p0(lam, "lam")
    kappa = (1 + (r - 1) * rho0) / r
    U = cb_upper(Fr(t, m * r), p0, [Fr(1, m)] * m, [kappa] * m, lam)
    return dict(kind="cb", m=m, r=r, j=m * r - t, rho0=rho0, alpha=alpha, p0=p0, U=U,
                certified=(U <= alpha), lam=lam)


def verify_cb_general_cell(sizes, weights, s, rho0, alpha, p0, lam):
    """Route (a) with unequal sizes r_i >= 1 and fixed weights w_i (exact rationals summing to
    1): checks e^{-lam s} prod_i M(lam w_i; p0, kappa_i) <= alpha with
    kappa_i = (1 + (r_i - 1) rho0)/r_i (Theorem 2(e)(1),(4)).  s is the observed value of
    S_w = sum_i w_i Ybar_i as an exact rational (Fraction or string)."""
    rho0 = _exact(rho0, "cell rho0")
    alpha = _exact(alpha, "cell alpha")
    p0 = _p0(p0)
    need(isinstance(sizes, (list, tuple)) and len(sizes) >= 1, "sizes must be a non-empty list")
    need(all(_is_int(ri) and ri >= 1 for ri in sizes), "sizes must be integers >= 1")
    need(isinstance(weights, (list, tuple)) and len(weights) == len(sizes), "weights / sizes mismatch")
    w = [_exact(x, "weight") for x in weights]
    s = _exact(s, "statistic s")
    need(0 <= s <= 1, "0 <= s <= 1 required")
    need(0 <= rho0 <= 1, "0 <= rho0 <= 1 required")
    need(0 < alpha < 1, "0 < alpha < 1 required")
    if lam is not None:
        lam = _p0(lam, "lam")
    kappas = [(1 + (ri - 1) * rho0) / ri for ri in sizes]
    U = cb_upper(s, p0, w, kappas, lam)
    return dict(kind="cb_general", sizes=list(sizes), weights=w, s=s, rho0=rho0, alpha=alpha,
                p0=p0, U=U, certified=(U <= alpha), lam=lam)


# ----------------------------------------------------------------------------- files
def load_certs(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def _cert_key(c):
    """Lookup key of a certificate: its FULL cell (m, r, j, rho0, alpha, p0).  The key only
    finds the candidate; verify_certificate then re-checks the binding to the cell exactly."""
    try:
        return (c["m"], c["r"], c["j"], Fr(c["rho0"]), Fr(c["alpha"]), float.fromhex(c["p0"]))
    except Exception:
        return None


def _cell_key(m, r, j, rho0, alpha, p0_hex):
    """The same key for a cell given by the caller (table row or CELLS.csv row)."""
    try:
        return (m, r, j, Fr(rho0), Fr(alpha), float.fromhex(p0_hex))
    except (ValueError, ZeroDivisionError, TypeError, OverflowError) as e:
        raise CertificateError(f"malformed cell ({e})")


def _index_certs(cert_paths):
    certs = []
    for p in cert_paths:
        certs += load_certs(p)
    index = {}
    for ci, c in enumerate(certs):
        index.setdefault(_cert_key(c), []).append(ci)
    return certs, index


def _bind(key, index, used):
    """The unique certificate for a cell; each certificate may serve at most one cell."""
    hits = index.get(key, [])
    need(len(hits) == 1, f"{len(hits)} certificates match this cell (exactly 1 needed)")
    need(hits[0] not in used, "certificate already used for another cell (one-to-one map "
                              "between exact entries and certificates required)")
    used.add(hits[0])
    return hits[0]


def _check_one(kind, m, r, j, rho0, alpha, p0_hex, lam_hex, certs, index, used):
    """Verify one table entry of the given kind against its own cell; returns the report."""
    if kind == "exact":
        ci = _bind(_cell_key(m, r, j, rho0, alpha, p0_hex), index, used)
        rep = verify_certificate(certs[ci], m, r, j, rho0, alpha, p0_hex)
        rep["extra"] = (f"cuts={rep['n_cuts']} leaves={rep['n_leaves']} (empty {rep['n_empty']}) "
                        f"max_eps={float(rep['max_eps']) if rep['max_eps'] is not None else None}")
    elif kind == "ceiling":
        need(j == 0, "ceiling cell must have j = 0")
        rep = verify_ceiling_cell(m, r, rho0, alpha, p0_hex)
        rep["extra"] = "pi*(p0)^m"
    elif kind == "binomial":
        rep = verify_binomial_cell(m, r, m * r - j, rho0, alpha, p0_hex)
        rep["extra"] = "P(Bin(mr, p0) >= t)"
    elif kind == "cb":
        lam = lam_hex.strip() or None
        rep = verify_cb_cell(m, r, m * r - j, rho0, alpha, p0_hex, lam)
        rep["extra"] = f"lam={float(rep['lam']) if rep['lam'] is not None else None}"
    else:
        raise CertificateError(f"unknown cell kind {kind!r}")
    return rep


def check_cells(cells_path, cert_paths, out=print):
    """CELLS.csv (kind, m, r, j, rho0, alpha, p0_hex, lam_hex, claimed): verify every row
    against its own cell.  Returns True iff nothing is rejected and every claim holds."""
    certs, index = _index_certs(cert_paths)
    used = set()
    n_ok = n_rej = n_unc = n_claim_fail = 0
    with open(cells_path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        label = (f"{row['kind']:8s} m={row['m']} r={row['r']} j={row['j']} rho0={row['rho0']} "
                 f"p0={float.fromhex(row['p0_hex'])!r}")
        try:
            m, r, j = int(row["m"]), int(row["r"]), int(row["j"])
            rep = _check_one(row["kind"], m, r, j, row["rho0"], row["alpha"], row["p0_hex"],
                             row.get("lam_hex", "") or "", certs, index, used)
        except CertificateError as e:
            n_rej += 1
            out(f"REJECTED {label}: {e}")
            continue
        n_ok += rep["certified"]
        n_unc += not rep["certified"]
        claim_fail = row.get("claimed", "").strip() == "certified" and not rep["certified"]
        n_claim_fail += claim_fail
        out(f"{'certified' if rep['certified'] else 'NOT certified'} {label}: "
            f"U={float(rep['U'])!r} (alpha-U={float(rep['alpha'] - rep['U']):.3e}) {rep['extra']}"
            + ("  CLAIM FAILS" if claim_fail else ""))
    unused = len(certs) - len(used)
    out(f"cells: {len(rows)}; certified: {n_ok}; valid but U > alpha: {n_unc}; rejected: {n_rej}; "
        f"claimed-certified but not: {n_claim_fail}; certificates unused: {unused}")
    return n_rej == 0 and n_claim_fail == 0


# Lookup-table columns read by verify_lookup_table (written by roboeval.certify.buehler):
#   m, r, rho0 (exact decimal string), alpha (exact string), t, j,
#   kind      certificate kind of the entry ell(t): ceiling | exact | binomial | cb | zero
#   ell_hex   the certified entry value ell(t) (float.hex; 0 for kind zero)
#   lam_hex   the Chernoff-Bennett lambda (kind cb; empty at t = mr)
#   L_hex     the shipped value L(t) = max_{t' <= t} ell(t')  (Corollary B.2)
TABLE_COLUMNS = ("m", "r", "rho0", "alpha", "t", "j", "kind", "ell_hex", "lam_hex", "L_hex")


def _verify_exact_job(args):
    cert, cell = args
    try:
        rep = verify_certificate(cert, *cell)
        return rep["certified"], str(rep["U"]), None
    except CertificateError as e:
        return False, None, str(e)


def _row_int(rw, col):
    v = (rw.get(col) or "").strip()
    need(v.lstrip("-").isdigit(), f"column {col}: not an integer: {v!r}")
    return int(v)


def verify_lookup_table(table_path, cert_paths, out=print, require_all_certs_used=False,
                        workers=1):
    """Verify a shipped lookup table: every entry ell(t) > 0 is checked against its own cell
    (kind exact / ceiling / binomial / cb), and the shipped L(t) must equal the running maximum
    max_{t' <= t} ell(t') exactly, for every (m, r, rho0, alpha) block with t = 0..mr present
    exactly once.  Returns (ok, summary dict).

    Binding of 'exact' rows (both modes): each exact row is bound, by its FULL cell
    (m, r, j, rho0, alpha, ell), to exactly one certificate, and each certificate serves at most
    one row (a one-to-one map); the certificate is then checked by verify_certificate against
    that row's own cell, which re-checks every metadata field, alpha included.  The results are
    keyed by ROW INDEX.  workers > 1 only runs the same per-row checks in that many processes
    (at most 6) before the serial pass; the serial pass reads the result of the row itself, so
    the two modes give identical verdicts (C-1 review round 1, issue 1)."""
    certs, index = _index_certs(cert_paths)
    with open(table_path, newline="") as f:
        rows = list(csv.DictReader(f))
    need(len(rows) > 0, "empty table")
    missing = [c for c in TABLE_COLUMNS if c not in rows[0]]
    need(not missing, f"table lacks columns {missing}")
    # ---- 1. bind every exact row to its certificate (row index -> certificate index or error)
    claimed = set()
    bound = {}
    for i, rw in enumerate(rows):
        if (rw.get("kind") or "").strip() != "exact":
            continue
        try:
            m, r, j = _row_int(rw, "m"), _row_int(rw, "r"), _row_int(rw, "j")
            bound[i] = _bind(_cell_key(m, r, j, rw["rho0"], rw["alpha"], rw["ell_hex"]),
                             index, claimed)
        except CertificateError as e:
            bound[i] = e
    # ---- 2. check each bound certificate against its own row's cell (serial or in processes)
    idx = [i for i, ci in bound.items() if not isinstance(ci, CertificateError)]
    jobs = [(certs[bound[i]], (int(rows[i]["m"]), int(rows[i]["r"]), int(rows[i]["j"]),
                               rows[i]["rho0"], rows[i]["alpha"], rows[i]["ell_hex"]))
            for i in idx]
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(int(workers), 6)) as ex:
            results = list(ex.map(_verify_exact_job, jobs))
    else:
        results = [_verify_exact_job(jb) for jb in jobs]
    exact_result = dict(zip(idx, results))
    used = set()

    def check_entry(i, kind, m, r, j, rho0, alpha, ell_hex, lam_hex):
        if kind != "exact":
            return _check_one(kind, m, r, j, rho0, alpha, ell_hex, lam_hex, certs, index, set())
        ci = bound.get(i)
        need(ci is not None, "exact row was not bound to a certificate")
        if isinstance(ci, CertificateError):
            raise ci
        ok, U, err = exact_result[i]
        need(err is None, err or "")
        used.add(ci)
        return dict(certified=ok, U=Fr(U))
    # ---- 3. blocks, entries and the running maximum
    blocks = {}
    bad = []
    n_entries = n_rej = n_zero = 0
    for i, row in enumerate(rows):
        try:
            key = (_row_int(row, "m"), _row_int(row, "r"), str(_exact(row["rho0"], "rho0")),
                   str(_exact(row["alpha"], "alpha")))
            _row_int(row, "t")
            _row_int(row, "j")
        except CertificateError as e:
            n_rej += 1
            bad.append(f"REJECTED row {i}: {e}")
            continue
        blocks.setdefault(key, []).append((i, row))
    by_kind = {}
    for (m, r, rho0, alpha), blk in blocks.items():
        ts = sorted(int(rw["t"]) for _, rw in blk)
        if m < 1 or r < 1 or ts != list(range(m * r + 1)):
            bad.append(f"block m={m} r={r} rho0={rho0} alpha={alpha}: t values are not exactly "
                       f"0..mr")
            n_rej += 1
            continue
        blk = sorted(blk, key=lambda irw: int(irw[1]["t"]))
        run_max = Fr(0)
        for i, rw in blk:
            t, j = int(rw["t"]), int(rw["j"])
            label = f"m={m} r={r} rho0={rho0} alpha={alpha} t={t}"
            try:
                need(j == m * r - t, f"{label}: j != mr - t")
                ell = _hexf(rw["ell_hex"], f"{label} ell") if rw["ell_hex"].strip() else Fr(0)
                L = _hexf(rw["L_hex"], f"{label} L")
                need(0 <= ell <= 1 and 0 <= L <= 1, f"{label}: values outside [0, 1]")
                kind = rw["kind"].strip()
                if kind == "zero":
                    need(ell == 0, f"{label}: kind zero with ell != 0")
                    n_zero += 1
                else:
                    need(ell > 0, f"{label}: certified kind with ell = 0")
                    rep = check_entry(i, kind, m, r, j, rho0, alpha, rw["ell_hex"],
                                      rw.get("lam_hex", "") or "")
                    need(rep["certified"], f"{label}: {kind} entry not certified "
                         f"(U = {float(rep['U'])!r} > alpha)")
                    by_kind[kind] = by_kind.get(kind, 0) + 1
                run_max = max(run_max, ell)
                need(L == run_max, f"{label}: shipped L != running max of certified entries")
                n_entries += 1
            except CertificateError as e:
                n_rej += 1
                bad.append(f"REJECTED {label}: {e}")
    unused = len(certs) - len(used)
    if require_all_certs_used and unused:
        bad.append(f"{unused} certificates unused")
        n_rej += 1
    for b in bad:
        out(b)
    summary = dict(blocks=len(blocks), entries=n_entries, rejected=n_rej, zero=n_zero,
                   by_kind=by_kind, certificates=len(certs), certificates_unused=unused)
    out(f"table {table_path}: {summary}")
    return n_rej == 0, summary


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    t0 = time.time()
    if argv[1] == "--table":
        args = list(argv[2:])
        workers = 1
        if "--workers" in args:
            i = args.index("--workers")
            workers = int(args[i + 1])
            del args[i:i + 2]
        if not args:
            print(__doc__)
            return 2
        ok, _ = verify_lookup_table(args[0], args[1:], workers=workers)
    else:
        ok = check_cells(argv[1], argv[2:])
    print(f"  checked in {time.time() - t0:.1f} s; all claims confirmed: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
