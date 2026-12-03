"""Latin hypercubes: exact clean-record probabilities."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from mccert import binomial as B
from mccert import lhs as L


def test_permanent():
    assert L.permanent(np.ones((5, 5), dtype=int)) == math.factorial(5)
    assert L.permanent(np.eye(6, dtype=int)) == 1
    assert L.permanent(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]])) == 2
    with pytest.raises(ValueError):
        L.permanent(np.ones((2, 3), dtype=int))


def test_whole_region_always_passes():
    cells = np.ones((6, 6), dtype=bool)
    assert L.clean_probability_lhs(cells) == 1
    assert L.clean_probability_iid(cells) == 1


def test_same_side_region_is_one_over_the_binomial_coefficient():
    for n, k in [(5, 2), (6, 3), (8, 1), (9, 4)]:
        cells = L.same_side_region(n, k)
        assert L.clean_probability_lhs(cells) == Fraction(1, math.comb(n, k))


def test_the_five_run_example():
    cells = L.same_side_region(5, 2)
    rate = Fraction(int(cells.sum()), 25)
    assert rate == Fraction(13, 25)
    lhs, iid = L.clean_probability_lhs(cells), L.clean_probability_iid(cells)
    assert lhs == Fraction(1, 10)
    assert float(iid) == pytest.approx(0.52**5)
    assert lhs > 2 * iid
    # five clean runs "certify" 54.9% at 95% confidence; the true rate is 52%, and a
    # clean hypercube turns up 10% of the time, not at most 5%
    assert B.lower_bound(5, 5, 0.05) == pytest.approx(0.05 ** (1 / 5))
    assert B.lower_bound(5, 5, 0.05) > float(rate)
    assert float(lhs) > 0.05 > float(iid)


def test_a_main_effect_region_can_never_pass_a_hypercube():
    # the bottom stratum of one input always fails: a hypercube always visits it
    cells = np.ones((6, 6), dtype=bool)
    cells[0, :] = False
    assert L.clean_probability_lhs(cells) == 0
    assert L.clean_probability_iid(cells) == Fraction(5, 6) ** 6


def test_bregman_ceiling_bounds_the_exact_value():
    for n, k in [(5, 2), (6, 3), (8, 1), (9, 4)]:
        cells = L.same_side_region(n, k)
        rate = cells.sum() / n**2
        assert float(L.clean_probability_lhs(cells)) <= L.bregman_ceiling(n, rate) + 1e-12
    # near a pass rate of one the most a hypercube can gain in this family is small
    ratio = L.bregman_ceiling(59, 0.95) / 0.95**59
    assert 1.0 < ratio < 1.2
    assert L.bregman_ceiling(10, 0.0) == 0.0
