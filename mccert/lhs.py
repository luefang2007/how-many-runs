"""A Latin hypercube is one cluster of dependent runs, not n independent ones.

Latin hypercube sampling stratifies every input, so the n runs of one hypercube are
exchangeable but not independent. Two consequences, which point in opposite directions:

1. The estimated pass rate is still unbiased, and its variance is never more than
   n / (n - 1) times the independent-sampling variance (Owen 1997) and is smaller when
   failures are driven by one input at a time. For estimating a rate, a hypercube is
   usually as good or better.
2. The binomial model does not hold, so the Clopper-Pearson guarantee is not implied.
   When passing depends on an interaction between inputs, a clean hypercube can be more
   likely than n clean independent runs, and the "95%" bound is then wrong more than 5%
   of the time. This module computes that probability exactly for regions made of grid
   cells in two inputs, where it is a matrix permanent.

The remedy costs nothing in runs: draw several independent hypercubes and treat each
one as a cluster (`mccert.clusters`), or draw independent samples for the campaign
that carries the claim.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import combinations

import numpy as np


def permanent(matrix: np.ndarray) -> int:
    """Permanent of a small 0/1 matrix by Ryser's formula (exact integers)."""
    a = np.asarray(matrix, dtype=object)
    n = a.shape[0]
    if a.shape != (n, n):
        raise ValueError("square matrix required")
    total = 0
    for size in range(1, n + 1):
        sign = (-1) ** (n - size)
        for columns in combinations(range(n), size):
            product = 1
            for row in range(n):
                product *= sum(a[row][c] for c in columns)
                if product == 0:
                    break
            total += sign * product
    return int(total)


def clean_probability_lhs(pass_cells: np.ndarray) -> Fraction:
    """P(all n runs pass) for one n-run Latin hypercube in two inputs.

    pass_cells[i, j] is true when the grid cell (stratum i of the first input, stratum
    j of the second) lies wholly in the pass region. The hypercube pairs the strata by
    a uniformly random permutation, so the probability is permanent / n!.
    """
    n = pass_cells.shape[0]
    return Fraction(permanent(np.asarray(pass_cells, dtype=int)), math.factorial(n))


def clean_probability_iid(pass_cells: np.ndarray) -> Fraction:
    """P(all n runs pass) for n independent uniform draws."""
    n = pass_cells.shape[0]
    return Fraction(int(np.sum(pass_cells)), n * n) ** n


def same_side_region(n: int, k: int) -> np.ndarray:
    """Pass when both inputs fall on the same side of a threshold at k / n.

    An interaction with no main effect: failing needs one input low and the other
    high. It is the worst two-block case for a hypercube: P(clean) = 1 / C(n, k).
    """
    side = np.arange(n) < k
    return side[:, None] == side[None, :]


def bregman_ceiling(n: int, rate: float) -> float:
    """Upper bound on P(clean hypercube) for any cell-aligned two-input pass region
    with pass rate `rate`: the Bregman-Minc bound prod (r_i!)^(1/r_i) / n!, maximised
    over row counts with the given total (equal rows, by concavity of log(r!)/r).

    Compare with rate ** n for independent runs. The ratio tends to 1 as the rate
    tends to 1: for claims near one, what a hypercube can lose in this family is small.
    """
    r = rate * n
    if r <= 0:
        return 0.0
    log_bound = n * math.lgamma(r + 1.0) / r - math.lgamma(n + 1.0)
    return min(1.0, math.exp(log_bound))
