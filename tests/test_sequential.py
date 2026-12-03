"""The betting test: closed forms, monotonicity, exact error rates."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from mccert import binomial as B
from mccert import sequential as S


def _wealth_by_quadrature(passes, failures, claim):
    def integrand(u):
        return (1 + u * (1 - claim) / claim) ** passes * (1 - u) ** failures

    value, _ = integrate.quad(integrand, 0, 1, epsabs=0, epsrel=1e-12, limit=400)
    return value


def _refute_by_quadrature(passes, failures, claim):
    def integrand(u):
        return (1 - u) ** passes * (1 + u * claim / (1 - claim)) ** failures

    value, _ = integrate.quad(integrand, 0, 1, epsabs=0, epsrel=1e-12, limit=400)
    return value


@pytest.mark.parametrize("passes,failures,claim", [(0, 0, 0.9), (10, 0, 0.5), (59, 0, 0.95),
                                                  (88, 0, 0.95), (200, 3, 0.95), (40, 12, 0.8),
                                                  (500, 1, 0.99), (7, 30, 0.6)])
def test_closed_form_is_the_average_over_stakes(passes, failures, claim):
    assert math.exp(S.log_wealth_certify(passes, failures, claim)) == pytest.approx(
        _wealth_by_quadrature(passes, failures, claim), rel=1e-8
    )
    assert math.exp(S.log_wealth_refute(passes, failures, claim)) == pytest.approx(
        _refute_by_quadrature(passes, failures, claim), rel=1e-8
    )


def test_wealth_starts_at_one():
    for claim in (0.5, 0.9, 0.999):
        assert S.log_wealth_certify(0, 0, claim) == pytest.approx(0.0, abs=1e-12)
        assert S.log_wealth_refute(0, 0, claim) == pytest.approx(0.0, abs=1e-12)


def test_one_step_expectation_is_at_most_one_under_the_null():
    # supermartingale property, checked directly for one more run from any state
    for claim in (0.8, 0.95, 0.99):
        for passes, failures in [(0, 0), (10, 1), (100, 0), (57, 9)]:
            now = math.exp(S.log_wealth_certify(passes, failures, claim))
            up = math.exp(S.log_wealth_certify(passes + 1, failures, claim))
            down = math.exp(S.log_wealth_certify(passes, failures + 1, claim))
            for p in (claim, claim - 0.05, 0.5 * claim):
                assert p * up + (1 - p) * down <= now * (1 + 1e-10)
            assert claim * up + (1 - claim) * down == pytest.approx(now, rel=1e-9)
            r_now = math.exp(S.log_wealth_refute(passes, failures, claim))
            r_up = math.exp(S.log_wealth_refute(passes + 1, failures, claim))
            r_down = math.exp(S.log_wealth_refute(passes, failures + 1, claim))
            for p in (claim, min(claim + 0.01, 0.999), 1.0):
                assert p * r_up + (1 - p) * r_down <= r_now * (1 + 1e-10)


def test_monotone_in_the_claim_and_in_failures():
    claims = np.linspace(0.01, 0.99, 197)
    for passes, failures in [(30, 0), (59, 1), (200, 20), (5, 5)]:
        up = [float(S.log_wealth_certify(passes, failures, c)) for c in claims]
        down = [float(S.log_wealth_refute(passes, failures, c)) for c in claims]
        assert all(a >= b - 1e-10 for a, b in zip(up, up[1:]))
        assert all(a <= b + 1e-10 for a, b in zip(down, down[1:]))
    f = np.arange(0, 60)
    assert np.all(np.diff(S.log_wealth_certify(100 - f, f, 0.9)) < 0)
    assert np.all(np.diff(S.log_wealth_refute(100 - f, f, 0.9)) > 0)


def test_all_in_alternative_reproduces_the_zero_failure_test():
    # staking for an alternative close to 1 approaches the success-run rule
    claim, level = 0.95, math.log(20)
    n = 59
    assert n * math.log(1 / claim) >= level > (n - 1) * math.log(1 / claim)
    assert float(S.log_wealth_certify(n, 0, claim, alternative=1 - 1e-12)) >= level - 1e-6
    assert float(S.log_wealth_certify(n - 1, 0, claim, alternative=1 - 1e-12)) < level


def test_clean_record_stopping_times():
    def first_crossing(claim):
        n = 1
        while float(S.log_wealth_certify(n, 0, claim)) < math.log(20):
            n += 1
        return n

    assert first_crossing(0.95) == 88
    assert 440 <= first_crossing(0.99) <= 460
    ratio = first_crossing(0.99865) / B.min_runs(0.99865)
    assert 1.45 < ratio < 1.55


def test_confidence_bounds_bracket_and_agree_with_the_test():
    for passes, failures in [(59, 0), (88, 0), (300, 4), (40, 10), (0, 12), (12, 0)]:
        lo = S.lower_bound(passes, failures)
        hi = S.upper_bound(passes, failures)
        assert 0.0 <= lo <= hi <= 1.0
        level = math.log(20)
        if lo > 1e-9:
            assert float(S.log_wealth_certify(passes, failures, lo)) >= level - 1e-6
            assert float(S.log_wealth_certify(passes, failures, min(lo + 1e-6, 1 - 1e-9))) < level
        if hi < 1 - 1e-9:
            assert float(S.log_wealth_refute(passes, failures, hi)) >= level - 1e-6
    # anytime-valid bounds are wider than the fixed-n ones: that is their price
    assert S.lower_bound(88, 0) == pytest.approx(0.95, abs=2e-3)
    assert S.lower_bound(59, 0) < B.lower_bound(59, 59)


def test_monitor_three_outcomes():
    clean = [True] * 200
    looks = S.monitor(clean, 0.95)
    assert looks[-1].verdict == S.CERTIFIED and looks[-1].runs == 88
    looks = S.monitor(clean, 0.95, batch=30)
    assert looks[-1].verdict == S.CERTIFIED and looks[-1].runs == 90
    bad = [i % 4 != 0 for i in range(200)]  # 75% pass rate
    looks = S.monitor(bad, 0.95)
    assert looks[-1].verdict == S.REFUTED and looks[-1].runs < 40
    short = [True] * 20
    looks = S.monitor(short, 0.95, batch=8)
    assert looks[-1].verdict == S.INCONCLUSIVE and looks[-1].runs == 20
    assert [look.runs for look in looks] == [8, 16, 20]


@pytest.mark.parametrize("claim", [0.8, 0.95])
@pytest.mark.parametrize("batch", [1, 10])
def test_error_rates_are_controlled_exactly(claim, batch):
    boundary = S.betting_boundary(claim, 1500, batch=batch)
    at_claim = S.characteristics(boundary, claim)
    assert at_claim.p_certify <= 0.05
    assert at_claim.p_refute <= 0.05
    total = at_claim.p_certify + at_claim.p_refute + at_claim.p_inconclusive
    assert total == pytest.approx(1.0, abs=1e-9)
    below = S.characteristics(boundary, claim - 0.03)
    assert below.p_certify <= 0.05
    above = S.characteristics(boundary, min(claim + 0.03, 0.999))
    assert above.p_refute <= 0.05


def test_fixed_rule_matches_binomial_power():
    for n, claim, p in [(59, 0.95, 0.99), (153, 0.95, 0.99), (300, 0.9, 0.95)]:
        result = S.characteristics(S.fixed_boundary(claim, n), p)
        assert result.p_certify == pytest.approx(B.power(n, claim, p), rel=1e-10)
        assert result.expected_runs == pytest.approx(n)


def test_peeking_inflates_the_error():
    # a single planned look is exact; looking after every run is not
    assert S.characteristics(S.fixed_boundary(0.95, 59), 0.95).p_certify == pytest.approx(
        0.95**59, rel=1e-12
    )
    one = S.peeking_error(0.95, 59)
    many = S.peeking_error(0.95, 1000)
    more = S.peeking_error(0.95, 4000)
    assert one == pytest.approx(0.95**59, rel=1e-12)
    assert 0.05 < many < more < 1.0
    assert many > 0.10
    # the betting test over the same horizon stays under alpha
    assert S.characteristics(S.betting_boundary(0.95, 1000, refute=False), 0.95).p_certify <= 0.05


def test_dp_matches_simulation():
    rng = np.random.default_rng(7)
    claim, p, horizon = 0.9, 0.96, 400
    boundary = S.betting_boundary(claim, horizon, batch=20)
    exact = S.characteristics(boundary, p)
    reps = 4000
    stops, certified = [], 0
    for _ in range(reps):
        outcomes = rng.random(horizon) < p
        looks = S.monitor(list(outcomes), claim, batch=20)
        stops.append(looks[-1].runs)
        certified += looks[-1].verdict == S.CERTIFIED
    assert certified / reps == pytest.approx(exact.p_certify, abs=0.03)
    assert np.mean(stops) == pytest.approx(exact.expected_runs, rel=0.05)
