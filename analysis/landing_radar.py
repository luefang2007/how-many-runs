"""The altitude error Apollo 11 flew with: what the landing-radar record pins, and what it does not.

    python analysis/landing_radar.py            # print the numbers
    python analysis/landing_radar.py --write    # also write the replay profiles to apollo/data

The record is `apollo/data/apollo11_lem_raw.csv`: the descent telemetry tabulated in TRW
70-FMT-819 (Appendix D), as transcribed by jumpjack/Apollo11LEMdata. Every two seconds it
has the IMU gimbal angles and the landing radar's range count. The example's own
altitude file, `apollo11_altitude_raw.csv`, carries the same range values.

Sources
    MR     Apollo 11 Mission Report (MSC-00171): Table 5-I, "Lunar descent event times"
           (p. 5-13); section 5 text on the radar; section 5.4, "Landing dynamics", which
           times the landing from the body-rate transients of the footpads touching.
    TND    F. V. Bennett, NASA TN D-6846 (1972): the altitude difference at lock-on, how
           fast it converged, and the mission rule for descending without the radar.
    SPEC   TRW Task E-34E, "LM landing radar performance over rough terrain", Table 1,
           quoting GAEC LSP-470-2D, the LM master end-item specification.
    AGC    Luminary 099, the LM flight program flown on Apollo 11 (virtualagc transcription):
           SERVICER.agc (the altitude update) and CONTROLLED_CONSTANTS.agc (HSCAL, HBEAMANT).
    PAD    Luminary 069 pad loads, flown on Apollo 10 (virtualagc PADLOADS.agc): the nominal
           antenna angles, with which the replay profiles were computed.
    PAD11  Apollo 11's own pad load: Grumman LM Data Book SNA-8-D-027(II) Rev 1, Table
           LM5/4.5.1-1, "Prelaunch erasable load (Luminary 99)", amendments of 11 and 25
           June 1969 (virtualagc Luminary99PadLoads.pdf). The altitude weighting is Apollo
           10's; the antenna angles are calibrated values within 0.2 degrees of the nominal
           ones (`antenna_angles()`); the reasonableness test allows 200 ft; and RADSKAL
           and SKALSKAL are zero.
    MEMO85 LUMINARY Memo #85 (MIT Instrumentation Laboratory, 21 May 1969): with RADSKAL and
           SKALSKAL zero the radar compensates its range for Doppler and the program does
           not; the radar's high scale is five times its low scale.
    ALSJ   Apollo Lunar Surface Journal, "The First Lunar Landing": probe length, transcript.

How a reading becomes an altitude (AGC, SERVICER.agc, POSUPDAT): the radar's count times
1.079 ft (low scale) is a slant range along the range beam, compensated for Doppler by
the radar itself on Apollo 11 (PAD11, MEMO85). The program turns it into a vector along
the beam with the current IMU attitude and keeps its component along the local vertical.
The range beam lies 20.38 degrees from the antenna's boresight (HBEAMANT); in antenna
position 2, from 102:41:37 on, the boresight is the LM's vertical axis rotated about 6
degrees about it (nominally LRALPHA2 = 6, LRBETA2 = 0). With the LM upright, altitude =
0.937 x slant range. The program then moves its own altitude estimate a fraction of the
way to the radar's: 0.35 x (1 - h / 50,000 ft) of the difference at every reading (LRWH,
LRHMAX).

The sign conventions of the gimbal rotations are not written in the program's comments.
They are set here so that the projected radar altitude matches the documented altitude
at high gate (MR: 7,129 ft at 102:41:32, while the antenna was still in position 1) and,
in the final phase, so that pitching the LM back swings the aft-looking range beam toward
the vertical. `check_projection()` tests both. The match at high gate is how the signs
were chosen, so it is not an independent check.

What the record pins in the final phase (P66 to touchdown): the scatter of the readings
about a descent. Every rate the crew called in that phase is a rate down, so the LM is
taken not to have climbed, and a reading that is higher than an earlier one by more than
the descent in between is off by at least half the difference, unless the ground under
the beam fell by that much. The closest descent that never climbs passes through 41 of
the 52 readings, so the scatter about it is the least any such descent allows, not a
measure of the radar's noise. What the record does not pin: an offset that lasts. The
reading at touchdown would give one if the antenna's height above the footpad soles were
known; it is not in the documents found. The beam meets the ground away from the point
below the LM (`beam_reach_m()`), so ground that slopes between the two gives an offset
that lasts too.

The example's own altitude file, which its reference trajectory is fitted to, is checked
against the same record by `example_altitude_file()`: its values are the radar's slant
range, not an altitude.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "apollo" / "data" / "apollo11_lem_raw.csv"
ALTITUDE_FILE = ROOT / "apollo" / "data" / "apollo11_altitude_raw.csv"  # the example's reference altitude
PROFILE_DIR = ROOT / "apollo" / "data"
FT = 0.3048

# Ground elapsed time zero: lift-off, 13:32:00 UTC on 16 July 1969 (MR).
LIFTOFF_UTC = datetime(1969, 7, 16, 13, 32, 0, tzinfo=timezone.utc)
# The example's clock: t = GET - 102:37:53 (apollo/reference.py, analysis/apollo11_record.py).
WINDOW_START_GET = "102:37:53"

# MR Table 5-I, p. 5-13.
EVENTS = {
    "landing radar data good": "102:37:51",
    "enable radar updates": "102:38:45",
    "enter P64": "102:41:32",
    "landing radar antenna to position 2": "102:41:37",
    "landing radar low scale (less than 2500 feet)": "102:42:19",
    "enter P66": "102:43:22",
    "landing radar data not good (1)": "102:44:11",
    "landing radar data good (1)": "102:44:21",
    "landing radar data not good (2)": "102:44:59",
    "landing radar data good (2)": "102:45:03",
    "landing": "102:45:40",
}
# MR section 5: "Landing on the surface occurred at 102:45:39.9 with negligible forward
# velocity, approximately 2.1 ft/sec to the crew's left, and 1.7 ft/sec vertically",
# from body rates after the first footpad touched.
TOUCHDOWN_GET = "102:45:39.9"
TOUCHDOWN_DESCENT_FTPS = 1.7
PROBE_LENGTH_FT = 67.0 / 12.0  # ALSJ: each contact probe is 67 inches long
HIGH_GATE_ALT_FT = 7129.0  # MR, at P64 entry

# TND p. 18: the radar acquired "at an altitude of 37 000 feet. The Ah was -2200 feet,
# indicating that the LM was actually low. This small amount of Ah can readily be
# attributed to terrain variations." It "readily converged to a small value of 100 feet
# within 30 seconds." MR section 5: "approximately 2800 feet"; updates enabled at
# 102:38:45 and "the differences converged within 30 seconds".
LOCK_ON_ALTITUDE_FT = 37_000.0
LOCK_ON_DELTA_H_FT = -2200.0
LOCK_ON_DELTA_H_MR_FT = 2800.0
CONVERGED_WITHIN_S = 30.0
CONVERGED_TO_FT = 100.0
# TND p. 18: without radar updating "the descent cannot be safely completed"; the
# mission rule was to abort at a PGNCS altitude of 10,000 ft if updating had not begun.
NO_RADAR_ABORT_ALTITUDE_FT = 10_000.0

# AGC, PAD and PAD11 constants.
LOW_SCALE_FT = 1.079  # SERVICER.agc: "LRH DATA 1.079 FT/BIT"; HSCAL "SCALES 1.079 FT/BIT"
HIGH_SCALE_FT = 5.395  # five low-scale counts (MEMO85: high scale factor / low scale factor = 5)
HBEAMANT = (-0.4687018041, 0.0, -0.1741224271)  # range beam in antenna coordinates
# (LRALPHA, LRBETA) per antenna position, degrees. The replay profiles use the nominal
# angles of PAD; PAD11 has Apollo 11's calibrated ones (position 1 is "stow" there,
# position 2 "hover").
ANTENNA_DEG = {1: (6.0, 24.0), 2: (6.0, 0.0)}
ANTENNA_DEG_APOLLO11 = {1: (5.0 + 52.883 / 60.0, 23.0 + 57.02 / 60.0), 2: (5.0 + 49.23 / 60.0, 2.94 / 60.0)}
WEIGHT_H = 0.35  # LRWH, the same in PAD and PAD11
H_MAX_FT = 50_000.0  # LRHMAX, the same in PAD and PAD11
REASONABLENESS_FT = 200.0  # DELQFIX, PAD11 (50 ft in PAD): after high gate a reading is
#                            refused when |radar - computer| > DELQFIX + altitude / 8
DOPPLER_IN_PROGRAM = 0.0  # RADSKAL and SKALSKAL, PAD11: the radar compensates (MEMO85)


def spec_sigma_ft(slant_ft: float) -> float:
    """One sigma of the range error the LM specification allows (SPEC: 3 sigma = 1.4% + 5 ft
    from 10 to 2,000 ft of range, 1.4% + 15 ft from 2,000 to 25,000 ft)."""
    return (0.014 * slant_ft + (5.0 if slant_ft <= 2000.0 else 15.0)) / 3.0


def spec_sigma_altitude_m(altitude_m: float) -> float:
    """The same, as an altitude error with the LM upright (range beam 20.38 degrees off the
    vertical). apollo/main.py and scripts/predict.py use this formula."""
    cos = math.cos(math.radians(beam_angle_from_antenna_deg()))
    return cos * spec_sigma_ft(max(altitude_m, 0.0) / FT / cos) * FT


def get_seconds(get: str) -> float:
    h, m, s = get.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def example_time(get_s: float) -> float:
    """The example's clock for a GET in seconds."""
    return get_s - get_seconds(WINDOW_START_GET)


@dataclass(frozen=True)
class Reading:
    get_s: float
    slant_ft: float
    inner_deg: float
    middle_deg: float
    outer_deg: float

    @property
    def position(self) -> int:
        return 2 if self.get_s >= get_seconds(EVENTS["landing radar antenna to position 2"]) else 1

    @property
    def scale_ft(self) -> float:
        low = self.get_s >= get_seconds(EVENTS["landing radar low scale (less than 2500 feet)"])
        return LOW_SCALE_FT if low else HIGH_SCALE_FT


def _angle(cell: str) -> float:
    value = float(cell.replace(" ", ""))
    return value - 360.0 if value > 180.0 else value


def readings(path: Path = RAW) -> list[Reading]:
    """Every row with a range value, in time order."""
    out = []
    with path.open(newline="") as handle:
        rows = csv.reader(handle)
        next(rows)
        for row in rows:
            if len(row) < 8 or not row[7].strip():
                continue
            stamp = datetime.strptime(row[0].strip(), "%y%m%d%H%M%S.%f").replace(tzinfo=timezone.utc)
            out.append(Reading(
                get_s=(stamp - LIFTOFF_UTC).total_seconds(),
                slant_ft=float(row[7].replace(",", "").strip()),
                inner_deg=_angle(row[1]), middle_deg=_angle(row[3]), outer_deg=_angle(row[5]),
            ))  # fmt: skip
    return out


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def beam_angle_from_antenna_deg() -> float:
    beam = np.array(HBEAMANT) / np.linalg.norm(HBEAMANT)
    return math.degrees(math.acos(-beam[0]))


def vertical_factor(reading: Reading, angles: dict | None = None) -> float:
    """Altitude / slant range: the range beam's component along the stable member's X axis,
    which the landing alignment points up at the landing site. Near the site that is the
    local vertical; early in the braking phase, hundreds of kilometres uprange, it is not."""
    alpha, beta = (math.radians(a) for a in (ANTENNA_DEG if angles is None else angles)[reading.position])
    beam = np.array(HBEAMANT) / np.linalg.norm(HBEAMANT)
    nav_base = _rx(-alpha) @ _ry(-beta) @ beam
    stable_to_nav = (_rx(math.radians(reading.outer_deg)) @ _rz(math.radians(reading.middle_deg))
                     @ _ry(-math.radians(reading.inner_deg)))  # fmt: skip
    return float(-(stable_to_nav.T @ nav_base)[0])


def altitude_ft(reading: Reading, angles: dict | None = None) -> float:
    return reading.slant_ft * vertical_factor(reading, angles)


def quantization(rows: list[Reading], within_ft: float = 0.02) -> dict:
    """How many values are a whole number of radar counts at their scale (the table gives
    feet to 0.01). The last value, 0.52, is left out: it comes after touchdown and is
    the table's next velocity entry (VXA = .5152 ft/s on the TRW page), not a range."""
    out = {}
    for scale in (LOW_SCALE_FT, HIGH_SCALE_FT):
        part = [r for r in rows if r.scale_ft == scale and r.get_s <= get_seconds(TOUCHDOWN_GET)]
        off = [abs(r.slant_ft / scale - round(r.slant_ft / scale)) * scale for r in part]
        out[f"{scale}_ft"] = {"readings": len(part), "whole_counts": sum(d <= within_ft for d in off),
                              "largest_distance_ft": max(off)}  # fmt: skip
    return out


def _get_of_stamp(cell: str) -> float:
    stamp = datetime.strptime(cell.strip(), "%y%m%d%H%M%S.%f").replace(tzinfo=timezone.utc)
    return (stamp - LIFTOFF_UTC).total_seconds()


def example_altitude_file(rows: list[Reading] | None = None) -> dict:
    """The example's altitude file (`Rawaltitudeft`, which apollo/reference.py fits its
    reference altitude to) against the radar's range at the same time stamp."""
    rows = readings() if rows is None else rows
    values, equal, differ = 0, 0, []
    with ALTITUDE_FILE.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            cell = (row.get("Rawaltitudeft") or "").replace(",", "").strip()
            if not cell:
                continue
            values += 1
            get_s = _get_of_stamp(row["Raw timestamp"])
            near = min(rows, key=lambda r: abs(r.get_s - get_s))
            if abs(near.get_s - get_s) < 0.1 and abs(near.slant_ft - float(cell)) < 0.005:
                equal += 1
            else:
                differ.append({"t_s": round(example_time(get_s), 2), "file_ft": float(cell),
                               "radar_ft": near.slant_ft,
                               "radar_is_whole_counts": abs(near.slant_ft / near.scale_ft - round(near.slant_ft / near.scale_ft))
                               * near.scale_ft <= 0.02})  # fmt: skip
    gate = example_time(get_seconds(EVENTS["enter P64"]))
    return {"values": values, "equal_to_radar_range": equal, "differ": differ,
            "reference_at_high_gate_ft": _reference_altitude()(gate) / FT,
            "documented_at_high_gate_ft": HIGH_GATE_ALT_FT}  # fmt: skip


def check_projection(rows: list[Reading], angles: dict | None = None) -> dict:
    """The projection against the documented altitude at high gate."""
    gate = get_seconds(EVENTS["enter P64"])
    nearest = min(rows, key=lambda r: abs(r.get_s - gate))
    altitude = altitude_ft(nearest, angles)
    return {"reading_get_s_minus_p64": nearest.get_s - gate, "slant_ft": nearest.slant_ft,
            "factor": vertical_factor(nearest, angles), "altitude_ft": altitude,
            "documented_ft": HIGH_GATE_ALT_FT, "relative_error": altitude / HIGH_GATE_ALT_FT - 1.0}  # fmt: skip


def isotonic_nonincreasing(y: np.ndarray) -> np.ndarray:
    """Least-squares non-increasing fit (pool adjacent violators)."""
    blocks: list[list[float]] = []
    for value in np.asarray(y, dtype=float):
        blocks.append([value, 1.0])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, n2 = blocks.pop()
            v1, n1 = blocks.pop()
            blocks.append([(v1 * n1 + v2 * n2) / (n1 + n2), n1 + n2])
    return np.concatenate([np.full(int(n), v) for v, n in blocks])


def least_error(t: np.ndarray, y: np.ndarray, min_rate: float = 0.0) -> tuple[float, int, int]:
    """The smallest largest-error any descent at no less than `min_rate` leaves.

    A true altitude z with z[j] <= z[i] - min_rate * (t[j] - t[i]) for every j > i must be
    off some reading by at least half the largest violation of that rule by the readings.
    Returns the bound and the pair of readings that sets it."""
    best, pair = 0.0, (0, 0)
    for i in range(len(y)):
        excess = (y[i + 1:] - y[i] + min_rate * (t[i + 1:] - t[i])) / 2.0
        if excess.size and excess.max() > best:
            best, pair = float(excess.max()), (i, i + 1 + int(excess.argmax()))
    return best, pair[0], pair[1]


@dataclass
class FinalPhase:
    get_s: np.ndarray
    slant_ft: np.ndarray
    altitude_ft: np.ndarray
    fit_ft: np.ndarray
    repeats: int

    @property
    def residual_ft(self) -> np.ndarray:
        return self.altitude_ft - self.fit_ft


def final_phase(rows: list[Reading] | None = None, angles: dict | None = None) -> FinalPhase:
    """Fresh readings from P66 to touchdown: a value equal to the one before it is not a new
    measurement (the record repeats a count while the radar has no new data)."""
    rows = readings() if rows is None else rows
    start, stop = get_seconds(EVENTS["enter P66"]), get_seconds(TOUCHDOWN_GET)
    window = [r for r in rows if start <= r.get_s <= stop]
    fresh = [window[0]] + [b for a, b in zip(window, window[1:]) if b.slant_ft != a.slant_ft]
    altitude = np.array([altitude_ft(r, angles) for r in fresh])
    return FinalPhase(
        get_s=np.array([r.get_s for r in fresh]), slant_ft=np.array([r.slant_ft for r in fresh]),
        altitude_ft=altitude, fit_ft=isotonic_nonincreasing(altitude), repeats=len(window) - len(fresh),
    )  # fmt: skip


def computer_error(phase: FinalPhase, residual_ft: np.ndarray | None = None) -> np.ndarray:
    """The flight program's altitude error after each reading, starting from none at P66:
    each reading moves it 0.35 x (1 - h / 50,000 ft) of the way to the radar's error."""
    residual = phase.residual_ft if residual_ft is None else residual_ft
    error, out = 0.0, []
    for e_radar, h in zip(residual, phase.altitude_ft):
        error += WEIGHT_H * (1.0 - h / H_MAX_FT) * (e_radar - error)
        out.append(error)
    return np.array(out)


def beam_reach_m(phase: FinalPhase) -> np.ndarray:
    """How far from the point below the LM the range beam met level ground, per reading:
    the slant range times the sine of the beam's angle from the vertical."""
    factor = phase.altitude_ft / phase.slant_ft
    return phase.slant_ft * np.sqrt(np.clip(1.0 - factor**2, 0.0, None)) * FT


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values) ** 2)))


def antenna_angles(rows: list[Reading] | None = None) -> dict:
    """What Apollo 11's calibrated antenna angles (PAD11) change against the nominal ones
    (PAD) that the replay profiles were computed with."""
    rows = readings() if rows is None else rows
    nominal, apollo11 = final_phase(rows), final_phase(rows, ANTENNA_DEG_APOLLO11)
    profile_change = max(np.max(np.abs(apollo11.residual_ft - nominal.residual_ft)),
                         np.max(np.abs(computer_error(apollo11) - computer_error(nominal)))) * FT  # fmt: skip
    return {
        "nominal_deg": {str(k): list(v) for k, v in ANTENNA_DEG.items()},
        "apollo11_deg": {str(k): list(v) for k, v in ANTENNA_DEG_APOLLO11.items()},
        "high_gate_altitude_ft": {"nominal": check_projection(rows)["altitude_ft"],
                                  "apollo11": check_projection(rows, ANTENNA_DEG_APOLLO11)["altitude_ft"]},
        "largest_final_phase_altitude_change_ft": float(np.max(np.abs(apollo11.altitude_ft - nominal.altitude_ft))),
        "largest_replay_profile_change_m": float(profile_change),
        "residual_rms_m": {"nominal": _rms(nominal.residual_ft) * FT, "apollo11": _rms(apollo11.residual_ft) * FT},
    }  # fmt: skip


UPDATE_EVERY_S = 2.0  # SERVICER.agc: one radar altitude reading per 2-second servicer pass


def _reference_altitude():
    """The example's reference altitude, t -> metres (apollo/reference.py)."""
    sys.path.insert(0, str(ROOT / "apollo"))
    from reference import build_reference  # noqa: E402

    return build_reference().altitude


def lockon_error(delta_h_ft: float = LOCK_ON_DELTA_H_FT, late: bool = False) -> list[tuple[float, float]]:
    """The flight program's altitude error from lock-on until the radar has removed it, on
    the example's clock: (t_s, told minus true in metres).

    At lock-on the program's altitude is off by -delta_h (delta_h = radar minus program).
    Nothing changes it until the crew enables updates (MR: 102:38:45). From then on every
    2-second reading moves the program's altitude 0.35 x (1 - H / 50,000 ft) of the way
    to the radar's, H being the program's own altitude; the radar is taken as exact, and H
    as the example's reference altitude, which the guidance holds the told altitude to.
    With `late`, updates begin only at the first reading at which H is 10,000 ft or less:
    the mission rule's limit for descending without them (TND)."""
    height = _reference_altitude()
    lock_on = example_time(get_seconds(EVENTS["landing radar data good"]))
    t = example_time(get_seconds(EVENTS["enable radar updates"]))
    if late:
        while height(t) > NO_RADAR_ABORT_ALTITUDE_FT * FT:
            t += UPDATE_EVERY_S
    error = -delta_h_ft * FT
    rows = [(round(lock_on, 3), round(error, 4))]
    while abs(error) >= 0.0005:
        error *= 1.0 - WEIGHT_H * (1.0 - height(t) / FT / H_MAX_FT)
        rows.append((round(t, 3), round(error, 4) if abs(error) >= 0.0005 else 0.0))
        t += UPDATE_EVERY_S
    return rows


PROFILES = {
    "altimeter_apollo11_radar": "each reading's error held until the next (the radar, unfiltered)",
    "altimeter_apollo11_computer": "the flight program's altitude error after each reading (weight 0.35)",
    "altimeter_apollo11_lockon": "the flight program's altitude error from lock-on (delta h = -2,200 ft) "
                                 "as the radar removed it from 102:38:45",
    "altimeter_apollo11_lockon_late": "the same error with updates begun only at 10,000 ft, the "
                                      "mission rule's limit",
}  # fmt: skip


def profiles(phase: FinalPhase | None = None) -> dict[str, list[tuple[float, float]]]:
    """Replay profiles on the example's clock: (t_s, told minus true in metres), each value
    held until the next row. Before the first row the error is zero."""
    phase = final_phase() if phase is None else phase
    t = [round(example_time(g), 3) for g in phase.get_s]
    radar = phase.residual_ft * FT
    computer = computer_error(phase) * FT
    return {
        "altimeter_apollo11_radar": [(a, round(float(b), 4)) for a, b in zip(t, radar)],
        "altimeter_apollo11_computer": [(a, round(float(b), 4)) for a, b in zip(t, computer)],
        "altimeter_apollo11_lockon": lockon_error(),
        "altimeter_apollo11_lockon_late": lockon_error(late=True),
    }


def write_profiles(directory: Path = PROFILE_DIR) -> list[Path]:
    paths = []
    for name, rows in profiles().items():
        path = directory / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            handle.write(f"# {PROFILES[name]}; written by analysis/landing_radar.py\n")
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["t_s", "error_m"])
            writer.writerows(rows)
        paths.append(path)
    return paths


def summary() -> dict:
    rows = readings()
    phase = final_phase(rows)
    resid = phase.residual_ft
    t_td = get_seconds(TOUCHDOWN_GET)
    gaps = [(float(a), float(b)) for a, b in zip(phase.get_s, phase.get_s[1:]) if b - a > 4.5]
    sigma = np.array([spec_sigma_ft(s) for s in phase.slant_ft])
    bounds = {}
    for rate in (0.0, 0.5):
        bound, i, j = least_error(phase.get_s, phase.altitude_ft, rate)
        bounds[f"min_descent_{rate}_ftps"] = {
            "error_at_least_m": bound * FT,
            "readings": [{"s_before_touchdown": float(t_td - phase.get_s[k]), "altitude_ft": float(phase.altitude_ft[k])}
                         for k in (i, j)],
        }  # fmt: skip
    computer = computer_error(phase)
    worst_low, worst_high = int(np.argmin(resid)), int(np.argmax(resid))
    last = len(phase.get_s) - 1
    since_last = t_td - phase.get_s[last]
    lockon = {}
    for name, profile in (("as_flown", lockon_error()), ("late", lockon_error(late=True))):
        times, errors = np.array([r[0] for r in profile]), np.array([r[1] for r in profile])
        lockon[name] = {
            "first_update_s": float(times[1]), "error_after_first_update_m": float(errors[1]),
            "error_30_s_after_first_update_m": float(errors[min(16, len(errors) - 1)]),
            "within_100_ft_s_after_first_update": float(times[np.argmax(np.abs(errors) <= CONVERGED_TO_FT * FT)] - times[1]),
            "under_1_m_from_s": float(times[np.argmax(np.abs(errors) < 1.0)]),
            "zero_from_s": float(times[-1]), "rows": len(profile),
        }  # fmt: skip
    reach = beam_reach_m(phase)
    below = int(np.argmax(phase.altitude_ft * FT < 40.0))
    return {
        "lock_on": {"altitude_ft": LOCK_ON_ALTITUDE_FT, "delta_h_ft": LOCK_ON_DELTA_H_FT,
                    "delta_h_ft_mission_report": LOCK_ON_DELTA_H_MR_FT,
                    "delta_h_m": LOCK_ON_DELTA_H_FT * FT, "converged_within_s": CONVERGED_WITHIN_S,
                    "converged_to_ft": CONVERGED_TO_FT,
                    "no_radar_abort_altitude_ft": NO_RADAR_ABORT_ALTITUDE_FT,
                    "replay": lockon},
        "pad_load_apollo11": {"lrwh": WEIGHT_H, "lrhmax_ft": H_MAX_FT, "delqfix_ft": REASONABLENESS_FT,
                              "radskal_and_skalskal": DOPPLER_IN_PROGRAM, "antenna_angles": antenna_angles(rows)},
        "record": {"readings": len(rows), "quantization": quantization(rows),
                   "first_slant_ft": rows[0].slant_ft, "first_get_s": rows[0].get_s,
                   "last_value": rows[-1].slant_ft,
                   "last_value_s_after_touchdown": rows[-1].get_s - t_td},
        "example_altitude_file": example_altitude_file(rows),
        "beam": {"angle_from_antenna_boresight_deg": beam_angle_from_antenna_deg(),
                 "upright_factor": math.cos(math.radians(beam_angle_from_antenna_deg())),
                 "high_gate_check": check_projection(rows)},
        "final_phase": {
            "from_get": EVENTS["enter P66"], "to_get": TOUCHDOWN_GET,
            "duration_s": t_td - get_seconds(EVENTS["enter P66"]),
            "fresh_readings": len(phase.get_s), "repeated_readings": phase.repeats,
            "gaps_over_4_5_s": [{"from_s_before_touchdown": t_td - a, "to_s_before_touchdown": t_td - b,
                                 "seconds": b - a} for a, b in gaps],
            "factor": {"min": float(np.min(phase.altitude_ft / phase.slant_ft)),
                       "max": float(np.max(phase.altitude_ft / phase.slant_ft))},
            "first_altitude_ft": float(phase.altitude_ft[0]),
            "readings_on_the_fit": int(np.sum(np.abs(resid) < 1e-9)),
            "beam_at_first_reading_below_40_m": {
                "s_before_touchdown": float(t_td - phase.get_s[below]), "altitude_m": float(phase.altitude_ft[below] * FT),
                "off_vertical_deg": float(np.degrees(np.arccos(phase.altitude_ft[below] / phase.slant_ft[below]))),
                "reach_m": float(reach[below])},
            "beam_reach_m": {"min": float(reach.min()), "max": float(reach.max())},
            "residual_rms_m": float(np.sqrt(np.mean(resid**2))) * FT,
            "residual_lowest_m": float(resid[worst_low]) * FT,
            "residual_lowest_s_before_touchdown": float(t_td - phase.get_s[worst_low]),
            "residual_highest_m": float(resid[worst_high]) * FT,
            "residual_highest_s_before_touchdown": float(t_td - phase.get_s[worst_high]),
            "residual_over_spec_sigma_rms": float(np.sqrt(np.mean((resid / (sigma * 0.937)) ** 2))),
            "spec_sigma_altitude_m": {f"at_{h}_m": spec_sigma_altitude_m(h) for h in (2.4, 10.0, 40.0, 120.0)},
            "least_error": bounds,
            "computer_error_rms_m": float(np.sqrt(np.mean(computer**2))) * FT,
            "computer_error_lowest_m": float(computer.min()) * FT,
            "computer_error_highest_m": float(computer.max()) * FT,
        },
        "touchdown": {
            "last_reading_s_before": float(since_last),
            "last_reading_slant_ft": float(phase.slant_ft[last]),
            "last_reading_altitude_ft": float(phase.altitude_ft[last]),
            "antenna_above_ground_at_contact_ft": float(phase.altitude_ft[last] - TOUCHDOWN_DESCENT_FTPS * since_last),
            "probe_length_ft": PROBE_LENGTH_FT,
            "landing_time_marks": "the footpads touching (MR section 5.4, from the body-rate transients)",
            "doppler_term_in_program": DOPPLER_IN_PROGRAM,
            "note": "minus the antenna's true height above the ground at the Mission Report's landing time, "
                    "when the footpads touched, this is the radar's offset then; that height is the antenna's "
                    "height above the footpad soles, which is not in the documents found. The radar compensated "
                    "its own range for Doppler (PAD11, MEMO85), so the program added nothing to it",
        },
    }  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="write the replay profiles to apollo/data")
    args = parser.parse_args()
    import json

    print(json.dumps(summary(), indent=1))
    if args.write:
        for path in write_profiles():
            print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
