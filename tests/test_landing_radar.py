"""The Apollo 11 landing-radar reading (analysis/landing_radar.py)."""

import csv

import numpy as np
import pytest

from analysis import landing_radar as lr


def test_isotonic_fit_never_rises_and_pools_violations():
    fit = lr.isotonic_nonincreasing(np.array([3.0, 1.0, 2.0, 0.5]))
    assert np.allclose(fit, [3.0, 1.5, 1.5, 0.5])
    assert np.all(np.diff(fit) <= 0)


def test_least_error_is_half_the_largest_climb():
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 5.0, 9.0])
    bound, i, j = lr.least_error(t, y)
    assert bound == pytest.approx(2.0) and (i, j) == (1, 2)
    bound, _, _ = lr.least_error(t, y, min_rate=1.0)  # a descent of 1 per second at least
    assert bound == pytest.approx(2.5)


def test_record_is_whole_radar_counts():
    counts = lr.quantization(lr.readings())
    low = counts[f"{lr.LOW_SCALE_FT}_ft"]
    assert low["readings"] > 80 and low["whole_counts"] == low["readings"]
    high = counts[f"{lr.HIGH_SCALE_FT}_ft"]
    assert high["whole_counts"] >= high["readings"] - 8


def test_projection_matches_the_documented_high_gate_altitude():
    check = lr.check_projection(lr.readings())
    assert abs(check["relative_error"]) < 0.01


def test_beam_geometry():
    assert lr.beam_angle_from_antenna_deg() == pytest.approx(20.38, abs=0.01)
    assert lr.spec_sigma_altitude_m(2.4) == pytest.approx(0.487, abs=0.002)


def test_final_phase_scatter_and_bound():
    phase = lr.final_phase()
    assert len(phase.get_s) == 52 and phase.repeats == 6
    bound, _, _ = lr.least_error(phase.get_s, phase.altitude_ft)
    assert bound * lr.FT == pytest.approx(2.53, abs=0.01)
    # the closest descent that never climbs passes through most readings
    assert int(np.sum(np.abs(phase.residual_ft) < 1e-9)) == 41


def test_apollo11_pad_load_changes_no_replay():
    """Apollo 11's own load has Apollo 10's weighting and antenna angles within 0.2 degrees
    of the nominal ones: the final-phase altitudes move by under 0.1 ft and the replay
    profiles, written to 0.1 mm, by under half a millimetre."""
    assert (lr.WEIGHT_H, lr.H_MAX_FT) == (0.35, 50_000.0)
    for position in (1, 2):
        nominal, calibrated = lr.ANTENNA_DEG[position], lr.ANTENNA_DEG_APOLLO11[position]
        assert max(abs(a - b) for a, b in zip(nominal, calibrated)) < 0.2
    change = lr.antenna_angles()
    assert change["largest_final_phase_altitude_change_ft"] < 0.1
    assert change["largest_replay_profile_change_m"] < 0.0005


def test_beam_meets_the_ground_away_from_the_lm():
    phase = lr.final_phase()
    reach = lr.beam_reach_m(phase)
    below = int(np.argmax(phase.altitude_ft * lr.FT < 40.0))
    assert reach[below] == pytest.approx(13.8, abs=0.1)
    assert reach.min() > 1.0 and reach.max() < 31.0


def test_the_examples_altitude_file_is_the_radar_range():
    check = lr.example_altitude_file()
    assert check["values"] == 216 and check["equal_to_radar_range"] == 215
    (other,) = check["differ"]
    assert other["file_ft"] - other["radar_ft"] == pytest.approx(300.0)


def test_lockon_error_is_removed_by_the_programs_weighting():
    as_flown = lr.lockon_error()
    assert as_flown[0] == (-2.0, pytest.approx(670.56))
    assert as_flown[1][0] == 52.0  # 102:38:45, when the crew enabled updates
    errors = [e for _, e in as_flown]
    assert all(b <= a for a, b in zip(errors, errors[1:])) and errors[-1] == 0.0
    late = lr.lockon_error(late=True)
    assert late[1][0] > as_flown[1][0] and late[-1][0] > as_flown[-1][0]
    height = lr._reference_altitude()
    assert height(late[1][0]) <= lr.NO_RADAR_ABORT_ALTITUDE_FT * lr.FT < height(late[1][0] - lr.UPDATE_EVERY_S)
    # TN D-6846: within 100 ft "within 30 seconds"; the replay takes 38 s, slower than the flight
    times = np.array([t for t, _ in as_flown])
    within = times[np.argmax(np.abs(errors) <= lr.CONVERGED_TO_FT * lr.FT)] - times[1]
    assert within == pytest.approx(38.0)


@pytest.mark.parametrize("name", sorted(lr.PROFILES))
def test_committed_profiles_are_the_ones_the_record_gives(name):
    rows = lr.profiles()[name]
    with (lr.PROFILE_DIR / f"{name}.csv").open(newline="") as handle:
        committed = [(float(a), float(b)) for a, b in csv.reader(line for line in handle if not line.startswith(("#", "t_s")))]
    assert committed == rows
