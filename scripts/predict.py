"""Write down what eight campaigns should show, before they run.

    python scripts/predict.py            # write any prediction that is missing
    python scripts/predict.py --show     # print them

Everything is computed from records that already exist. A prediction file is never
overwritten once written: analysis/compute.py reads it next to the campaign's results.

altimeter         The flight software is told an altitude that is wrong by a constant b
                  (told minus true). It tracks the reference with what it is told, so
                  the true descent should be the error-free one moved down by b, and
                  contact should come where the error-free descent was b above the
                  contact height. For b > 0 that point is on the stored traces of the
                  same 48 descents (results/terminal), so the touchdown is read off
                  them. For b < 0 contact comes after the trace ends; a damped sinusoid
                  fitted to the last 40 s of each trace is run on.
altimeter_damped  No descent of this design has been traced. The file says so and
                  gives only what the traced gain set nearest to it suggests.
cliff_24hz        At the default gains the documented guidance rate lowered every
                  touchdown speed (results/replay_24hz against results/replay_w12_a).
                  The prediction is the 8 Hz sweep moved by that median change.
fourteenth        600 fresh descents, each with an altimeter error drawn from a normal
                  distribution. Written after the altimeter sweep had been flown: the
                  touchdown speed of each row is a plane in the 13 dispersed inputs
                  (fitted to results/dev, which has no error) plus the amount the same
                  error moved the 48 descents of the sweep.

The other four (radar_replay, spec_noise, lockon_replay, persistence) feed guidance an
error that changes with time, and share the model described below.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_plans  # noqa: E402

from mccert import campaign, plans  # noqa: E402

RESULTS = ROOT / "results"
CAMPAIGNS = ROOT / "campaigns"
CONTACT_HEIGHT_M = 2.40  # apollo/sim.py FOOTPAD_HEIGHT_M: contact when altitude <= this
SPEED_LIMIT = 1.0  # apollo/sim.py SOFT_HORIZONTAL_SPEED_MPS
UPRIGHT_MIN = 0.94  # apollo/sim.py UPRIGHT_DOT_MIN
FIT_WINDOW_S = 40.0
COLUMNS = ("t_s", "altitude_m", "vertical_speed_mps", "horizontal_speed_mps", "vx_mps", "pitch_deg", "landed")


def _traces(path: Path) -> dict[str, np.ndarray]:
    """run_id -> rows in the air, columns as COLUMNS."""
    opener = gzip.open if path.suffix == ".gz" else open
    rows: dict[str, list[list[float]]] = defaultdict(list)
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["run_id"]].append([float(row[name]) for name in COLUMNS])
    out = {}
    for run_id, values in rows.items():
        table = np.array(values)
        out[run_id] = table[table[:, 6] < 0.5]
    return out


def _spread(values) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}


def _early(trace: np.ndarray, bias: float) -> dict[str, float]:
    """Contact where the error-free descent was `bias` above the contact height."""
    t, altitude, speed, pitch = trace[:, 0], trace[:, 1], trace[:, 3], trace[:, 5]
    late = t > t[-1] - 60.0  # the altitude falls monotonically here
    when = float(np.interp(CONTACT_HEIGHT_M + bias, altitude[late][::-1], t[late][::-1]))
    return {"t": when, "speed": float(np.interp(when, t, speed)),
            "upright": float(np.cos(np.radians(abs(np.interp(when, t, pitch)))))}  # fmt: skip


def _swing(trace: np.ndarray) -> tuple[np.ndarray, float]:
    """Damped sinusoid through the downrange velocity of the last 40 s, and its rms error."""
    t, vx = trace[:, 0], trace[:, 4]
    window = t > t[-1] - FIT_WINDOW_S
    tau = t[window] - t[-1]

    def residual(p):
        return p[0] * np.exp(-p[1] * tau) * np.cos(p[2] * tau + p[3]) + p[4] - vx[window]

    fits = [least_squares(residual, [1.0, 0.02, 2 * np.pi / 33.0, phase, 0.0]) for phase in (0.0, 1.5, 3.0, 4.5)]
    best = min(fits, key=lambda fit: fit.cost)
    return best.x, float(np.sqrt(np.mean(best.fun**2)))


def _late(trace: np.ndarray, fit: np.ndarray, bias: float) -> dict[str, float]:
    """Contact after the trace ends: the descent goes on at its last rate, the swing as fitted."""
    t, vertical = trace[:, 0], trace[:, 2]
    rate = float(-vertical[t > t[-1] - 5.0].mean())
    wait = (trace[-1, 1] - CONTACT_HEIGHT_M - bias) / rate
    speed = abs(fit[0] * np.exp(-fit[1] * wait) * np.cos(fit[2] * wait + fit[3]) + fit[4])
    return {"t": float(t[-1] + wait), "speed": float(speed)}


def altimeter() -> dict:
    plan = plans.read_plan(CAMPAIGNS / "altimeter" / "plan.csv")
    baseline = campaign.load(RESULTS / "replay_w12_a")
    traces = _traces(RESULTS / "terminal" / "traces.csv")
    flights = sorted(traces)  # the replay plan's run ids, in plan order
    if len(flights) != 48 or flights != baseline.run_ids:
        raise ValueError("results/terminal does not hold the 48 replay descents")
    variables = plans.load_population(CAMPAIGNS / "population.toml").variables()
    for index, run_id in enumerate(flights):  # the plan's flights are the traced ones
        row = plan[index]
        if any(float(row[f"param.{name}"]) != baseline.params[name][index] for name in variables):
            raise ValueError(f"flight {index} of the altimeter plan is not {run_id} of the replay plan")
    fits = {run_id: _swing(traces[run_id]) for run_id in flights}
    levels = []
    for bias in make_plans.REGISTRY["altimeter"]["levels"]:
        if bias == 0.0:
            speeds = baseline.metrics["horizontal_speed_mps"]
            times = baseline.metrics["t_touchdown_s"]
            fails = int((~baseline.outcomes()).sum())
            method = "the error-free record itself (results/replay_w12_a): every recorded quantity identical"
        elif bias > 0.0:
            points = [_early(traces[run_id], bias) for run_id in flights]
            speeds = np.array([p["speed"] for p in points])
            times = np.array([p["t"] for p in points])
            fails = int(sum(p["speed"] > SPEED_LIMIT or p["upright"] < UPRIGHT_MIN for p in points))
            method = "read off the error-free trace where it was this far above the contact height"
        else:
            points = [_late(traces[run_id], fits[run_id][0], bias) for run_id in flights]
            speeds = np.array([p["speed"] for p in points])
            times = np.array([p["t"] for p in points])
            fails = int((speeds > SPEED_LIMIT).sum())
            method = "the swing fitted to the last 40 s of the error-free trace, run on past its end"
        levels.append({
            "altimeter_bias_m": bias, "method": method, "flights": len(flights),
            "predicted_failures": fails, "predicted_horizontal_speed_mps": _spread(speeds),
            "predicted_t_touchdown_s": _spread(times),
            "per_flight_horizontal_speed_mps": [round(float(v), 4) for v in speeds],
        })  # fmt: skip
    parameters = np.array([fits[run_id][0] for run_id in flights])
    return {
        "campaign": "altimeter",
        "claim": "An altitude error moves the touchdown along the same sideways swing: about "
                 "2.3 s per metre. Told higher than true, the lander meets the ground early, "
                 "while its sideways speed is still over the limit.",
        "sign": "altimeter_bias_m = altitude the flight software is told minus the true altitude",
        "from": {"traces": "results/terminal/traces.csv",
                 "traces_sha256": plans.sha256(RESULTS / "terminal" / "traces.csv"),
                 "baseline": "results/replay_w12_a",
                 "baseline_results_sha256": baseline.results_sha256},
        "swing_fit": {"window_s": FIT_WINDOW_S,
                      "period_s": _spread(2 * np.pi / np.abs(parameters[:, 2])),
                      "decay_per_s": _spread(parameters[:, 1]),
                      "rms_error_mps": _spread([fits[run_id][1] for run_id in flights])},
        "weakest_points": [
            "At +4 m the slowest predicted flight is close to the limit, so a few may pass.",
            "For negative errors the fit is run up to 18 s past its data; near -5 m the "
            "predicted speeds come within 0.1 m/s of the limit, so a failure there would not surprise.",
            "The crossrange component is left out of the extrapolation (at most 0.08 m/s at touchdown).",
        ],
        "levels": levels,
    }  # fmt: skip


def altimeter_damped() -> dict:
    plan = campaign.load(RESULTS / "gainbox_traced")
    traces = _traces(RESULTS / "gainbox_traced" / "traces.csv.gz")
    target = plans.load_design(CAMPAIGNS / "designs.toml", "damped")["attitude_gain"]
    gains = plan.params["attitude_gain"]
    nearest = float(gains[np.argmin(np.abs(gains - target))])
    members = [run_id for run_id, gain in zip(plan.run_ids, gains) if gain == nearest]
    heights = []
    for bias in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        speeds = [_early(traces[run_id], bias)["speed"] for run_id in members]
        heights.append({"height_above_contact_m": bias, "flights": len(members),
                        "over_the_limit": int(sum(v > SPEED_LIMIT for v in speeds)),
                        "horizontal_speed_mps": _spread(speeds)})  # fmt: skip
    row = plan.run_ids.index(members[0])
    return {
        "campaign": "altimeter_damped",
        "claim": "No quantitative prediction: no descent of this design (default gains, attitude "
                 "gain 0.050) has been traced. Expectation only: it tolerates a larger error than "
                 "the default design before failing, and it still fails somewhere, because every "
                 "traced gain set exceeds the limit at some time in its last 10 to 20 seconds.",
        "expectation": {"passes_at_m": [0.5, 1.0], "fails_somewhere_between_m": [2.0, 4.0]},
        "nearest_traced_gain_set": {
            "from": "results/gainbox_traced",
            "gains": {name: float(plan.params[name][row]) for name in make_plans.GAINS},
            "note": "its other three gains differ from the defaults, so this is a guide, not a forecast",
            "speed_where_the_descent_was_this_far_above_contact": heights,
        },
    }


def cliff_24hz() -> dict:
    sweep = campaign.load(RESULTS / "cliff")
    slow, fast = campaign.load(RESULTS / "replay_w12_a"), campaign.load(RESULTS / "replay_24hz")
    change = fast.metrics["horizontal_speed_mps"] - slow.metrics["horizontal_speed_mps"]
    shift, low, high = float(np.median(change)), float(change.min()), float(change.max())
    levels = []
    for gain in make_plans.REGISTRY["cliff_24hz"]["levels"]:
        at_8hz = sweep.metrics["horizontal_speed_mps"][np.isclose(sweep.params["attitude_gain"], gain)]
        levels.append({
            "attitude_gain": gain, "flights": int(at_8hz.size),
            "passes_at_8hz": int((at_8hz <= SPEED_LIMIT).sum()),
            "predicted_passes": int((at_8hz + shift <= SPEED_LIMIT).sum()),
            "predicted_passes_range": sorted([int((at_8hz + high <= SPEED_LIMIT).sum()),
                                              int((at_8hz + low <= SPEED_LIMIT).sum())]),
            "horizontal_speed_at_8hz_mps": _spread(at_8hz),
            "predicted_horizontal_speed_mps": _spread(at_8hz + shift),
        })  # fmt: skip
    return {
        "campaign": "cliff_24hz",
        "claim": "The edge of the attitude-gain sweep is where a smooth speed curve crosses the "
                 "limit, so it moves with anything that moves the curve. At the documented "
                 "guidance rate every touchdown is slower, and the edge should move down.",
        "from": {"sweep": "results/cliff", "rate_change": "results/replay_24hz minus results/replay_w12_a"},
        "change_in_touchdown_speed_at_default_gains_mps": {"median": shift, "min": low, "max": high},
        "weakest_point": "The change was measured at attitude gain 0.040 only; it need not be the same at 0.037.",
        "levels": levels,
    }  # fmt: skip


def fourteenth() -> dict:
    entry = make_plans.REGISTRY["fourteenth"]
    sd = entry["also"]["altimeter_bias_m"]["normal_sd"]
    plan = plans.read_plan(CAMPAIGNS / "fourteenth" / "plan.csv")
    drawn = np.array([float(row["meta.altimeter_bias_m"]) for row in plan])
    ranges = plans.load_population(CAMPAIGNS / "population.toml").variables()

    def scaled(values) -> np.ndarray:  # each dispersed input on [-1, 1] over its range
        return np.column_stack([2.0 * (np.asarray(values[name]) - lo) / (hi - lo) - 1.0 for name, (lo, hi) in ranges.items()])

    # 1 the 13 inputs: a plane fitted to the development sample, which has no altimeter error
    dev = campaign.load(RESULTS / "dev")
    y = dev.metrics["horizontal_speed_mps"]
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), scaled(dev.params)]), y, rcond=None)
    inputs = {name: [float(row[f"param.{name}"]) for row in plan] for name in ranges}
    plane = beta[0] + scaled(inputs) @ beta[1:]

    # 2 the error: how far it moved the touchdown speed of the same descent in the sweep (median of 48)
    sweep = campaign.load(RESULTS / "altimeter")
    bias = np.array([float(x) for x in sweep.meta["altimeter_bias_m"]])
    flight = np.array([int(x) for x in sweep.meta["flight"]])
    speed, ok = sweep.metrics["horizontal_speed_mps"], sweep.outcomes()
    levels = np.array(sorted(set(bias.tolist())))
    at = {level: speed[bias == level][np.argsort(flight[bias == level])] for level in levels}
    shift = np.array([np.median(at[level] - at[0.0]) for level in levels])
    share = np.array([ok[bias == level].mean() for level in levels])

    predicted = plane + np.interp(drawn, levels, shift)
    fails = predicted > SPEED_LIMIT
    p = np.interp(drawn, levels, share)  # the sweep's share that lands at each drawn error
    grid = np.linspace(levels[0], levels[-1], 32001)
    density = np.exp(-0.5 * (grid / sd) ** 2)

    def band(low: float | None, high: float | None) -> dict:
        rows = (drawn > (-np.inf if low is None else low)) & (drawn <= (np.inf if high is None else high))
        return {"error_above_m": low, "up_to_m": high, "rows": int(rows.sum()), "predicted_failures": int(fails[rows].sum())}

    return {
        "campaign": "fourteenth",
        "claim": "With an altimeter error drawn for every descent (normal, mean 0, standard deviation "
                 f"{sd} m) the default design no longer lands every time. Each row's touchdown speed is "
                 "the plane in the 13 dispersed inputs plus what the same error did in the sweep.",
        "error_sd_m": sd,
        "from": {"plane": "results/dev", "plane_results_sha256": dev.results_sha256,
                 "sweep": "results/altimeter", "sweep_results_sha256": sweep.results_sha256,
                 "plan_sha256": plans.sha256(CAMPAIGNS / "fourteenth" / "plan.csv")},
        "flights": len(plan),
        "predicted_failures": int(fails.sum()),
        "predicted_landing_share": float(1.0 - fails.mean()),
        "by_error": [band(None, 0.25), band(0.25, 0.5), band(0.5, 0.75), band(0.75, 1.0), band(1.0, None)],
        "rows_within_0.03_mps_of_the_limit": int((np.abs(predicted - SPEED_LIMIT) < 0.03).sum()),
        "second_method": {
            "what": "the share of the 48 sweep descents that landed at each error, joined by straight lines; "
                    "no use of the 13 inputs",
            "expected_failures_in_this_plan": float((1.0 - p).sum()),
            "sd_if_rows_were_independent_coin_flips": float(np.sqrt((p * (1.0 - p)).sum())),
            "landing_rate_of_the_population": float((np.interp(grid, levels, share) * density).sum() / density.sum()),
        },
        "sequential_reading": "The anytime-valid test should refute P(soft landing) >= 99% well inside the 600 rows.",
        "weakest_points": [
            "The plane was fitted with no altimeter error and the shift is a median over 48 descents: rows "
            "predicted within 0.03 m/s of the limit can go either way.",
            "Speed is a magnitude. Below about -1 m of error the downrange velocity changes sign at touchdown and "
            "adding a shift to a speed is wrong; no failure is possible there, so only the speeds are affected.",
            "The 600 descents are fresh draws; the sweep flew 48 others.",
        ],
        "speed_forecast_holds_for_error_above_m": -1.0,
        "per_row_horizontal_speed_mps": [round(float(v), 4) for v in predicted],
    }  # fmt: skip


# --------------------------------------------------------------------------------------
# An altimeter error that changes with time (radar_replay, spec_noise, lockon_replay,
# persistence).
#
# A constant error moves the true descent and leaves the told one where it was, so the
# horizontal swing, which starts when the told altitude first falls below 40 m, keeps
# its timing and only the touchdown moves along it. An error that changes with time
# does both: the altitude loop passes its slow part into the true descent, and its fast
# part stays in the told altitude, where it can move the 40 m switch. The forecast
# follows both through a model of the vertical loop as apollo/controller/src/main.rs
# writes it (rate command from the told altitude, clamped to 0.5 m/s of descent or
# more; vertical acceleration from the rate error, clamped to 0.8 m/s^2), run as a
# deviation from each descent's error-free trace at the guidance rate (8 Hz). The
# horizontal speed at touchdown is then read off the error-free trace after the same
# time below 40 m (told), or off the swing fitted to its last 40 s past its end.

EXCHANGE_S = 0.125  # guidance exchanges at 8 Hz: tick % 15 == 0 at 120 Hz
TRACK_GAIN, VERTICAL_GAIN = 0.04, 0.45  # the default design (campaigns/designs.toml)
RATE_TRACK_AUTHORITY, MIN_DESCENT, MAX_DESCENT, FB_AUTHORITY = 12.0, 0.5, 120.0, 0.8
NULL_ALTITUDE_M = 40.0  # TERMINAL_NULL_ALT_M
P66_S = 329.0
RANGE_BEAM_COS = 0.9374


def spec_sigma_m(altitude_m: float) -> float:
    """apollo/main.py spec_sigma_m: the radar specification's sigma at this true altitude."""
    slant_ft = max(altitude_m, 0.0) / 0.3048 / RANGE_BEAM_COS
    return RANGE_BEAM_COS * (0.014 * slant_ft + (5.0 if slant_ft <= 2000.0 else 15.0)) / 3.0 * 0.3048


def _descents(start_s: float = 300.0) -> dict:
    """Error-free trajectory of each replay descent on the exchange grid from `start_s`,
    and its swing."""
    sys.path.insert(0, str(ROOT / "apollo"))
    from reference import build_reference  # noqa: E402

    reference = build_reference()
    fine = _traces(RESULTS / "terminal" / "traces.csv")
    coarse = _traces(RESULTS / "terminal" / "descent_1hz.csv")
    baseline = campaign.load(RESULTS / "replay_w12_a")
    if sorted(fine) != baseline.run_ids:
        raise ValueError("results/terminal does not hold the 48 replay descents")
    out = {}
    for index, run_id in enumerate(baseline.run_ids):
        trace = fine[run_id]
        early = coarse[run_id][coarse[run_id][:, 0] < trace[0, 0]]
        joined = np.vstack([early, trace])
        grid = np.arange(start_s, trace[-1, 0], EXCHANGE_S)
        out[run_id] = {
            "flight": index, "trace": trace, "fit": _swing(trace)[0], "grid": grid,
            "h0": np.interp(grid, joined[:, 0], joined[:, 1]),
            "v0": np.interp(grid, joined[:, 0], joined[:, 2]),
            "ref_alt": np.array([reference.altitude(t) for t in grid]),
            "ref_rate": np.array([reference.descent_rate(t) for t in grid]),
            "t_touchdown": float(baseline.metrics["t_touchdown_s"][index]),
            "speed": float(baseline.metrics["horizontal_speed_mps"][index]),
        }  # fmt: skip
    return out


def _rate_command(ref_rate, ref_alt, told):
    track = np.clip(TRACK_GAIN * (ref_alt - told), -RATE_TRACK_AUTHORITY, RATE_TRACK_AUTHORITY)
    return np.clip(ref_rate + track, -MAX_DESCENT, -MIN_DESCENT)


def _fly(descent: dict, error) -> dict:
    """Touchdown and the horizontal speed there, with `error(t, true_altitude)` added to
    the altitude the flight software is told."""
    grid, h0, v0 = descent["grid"], descent["h0"], descent["v0"]
    last_rate = float(descent["trace"][-5:, 2].mean())
    dh = dv = below = 0.0
    h_prev, null_prev, t_touch = None, False, None
    lowest, at_p66 = 0.0, None  # the true descent's largest dip below the error-free one
    for i in range(len(grid) + 4000):
        if i < len(grid):
            t, h_free, v_free, ref_alt, ref_rate = grid[i], h0[i], v0[i], descent["ref_alt"][i], descent["ref_rate"][i]
        else:  # past the error-free touchdown: it would have gone on at its last rate
            t = grid[-1] + (i - len(grid) + 1) * EXCHANGE_S
            h_free, v_free = h0[-1] + last_rate * (t - grid[-1]), last_rate
            ref_alt, ref_rate = descent["ref_alt"][-1], descent["ref_rate"][-1]
        h = h_free + dh
        if h_prev is not None:
            step = EXCHANGE_S
            if h <= CONTACT_HEIGHT_M:  # contact inside the last step
                step *= (h_prev - CONTACT_HEIGHT_M) / (h_prev - h)
                t_touch = t - EXCHANGE_S + step
            below += step if null_prev else 0.0  # each exchange's mode holds until the next
            if t_touch is not None:
                break
        told = h + error(t, h)
        null_prev = told < NULL_ALTITUDE_M
        a_free = np.clip(VERTICAL_GAIN * (_rate_command(ref_rate, ref_alt, h_free) - v_free), -FB_AUTHORITY, FB_AUTHORITY)
        a = np.clip(VERTICAL_GAIN * (_rate_command(ref_rate, ref_alt, told) - (v_free + dv)), -FB_AUTHORITY, FB_AUTHORITY)
        dh += dv * EXCHANGE_S + 0.5 * (a - a_free) * EXCHANGE_S**2
        dv += (a - a_free) * EXCHANGE_S
        h_prev = h
        lowest = min(lowest, dh)
        if at_p66 is None and t >= P66_S:
            at_p66 = dh
    # The swing has run for `below` seconds at touchdown; the error-free descent's swing
    # started at its first exchange below 40 m.
    when = float(grid[int(np.argmax(h0 < NULL_ALTITUDE_M))]) + below
    trace = descent["trace"]
    if when <= trace[-1, 0]:
        speed = float(np.interp(when, trace[:, 0], trace[:, 3]))
        upright = float(np.cos(np.radians(abs(np.interp(when, trace[:, 0], trace[:, 5])))))
    else:
        p, wait = descent["fit"], when - trace[-1, 0]
        speed = abs(p[0] * np.exp(-p[1] * wait) * np.cos(p[2] * wait + p[3]) + p[4])
        upright = float(np.cos(np.radians(abs(trace[-1, 5]))))
    return {"t": float(t_touch), "speed": float(speed), "upright": upright,
            "swing_shift_s": float(when - descent["t_touchdown"]), "touchdown_shift_s": float(t_touch - descent["t_touchdown"]),
            "deepest_dip_m": float(lowest), "dip_at_p66_m": float(at_p66 if at_p66 is not None else 0.0)}  # fmt: skip


def _check_model(descents: dict) -> dict:
    """With no error the model must give back each descent's own touchdown and speed."""
    flown = [_fly(d, lambda t, h: 0.0) for d in descents.values()]
    return {"touchdown_time_error_s": _spread([f["t"] - d["t_touchdown"] for f, d in zip(flown, descents.values())]),
            "speed_error_mps": _spread([f["speed"] - d["speed"] for f, d in zip(flown, descents.values())])}  # fmt: skip


def _profile(name: str):
    rows = [line.split(",") for line in (ROOT / "apollo" / "data" / f"{name}.csv").read_text().splitlines()
            if line and not line.startswith(("#", "t_s"))]  # fmt: skip
    times = np.array([float(a) for a, _ in rows])
    errors = np.array([float(b) for _, b in rows])

    def error(t: float, h: float) -> float:
        row = int(np.searchsorted(times, t + 1e-9, side="right")) - 1
        return float(errors[row]) if row >= 0 else 0.0

    return error, times, errors


def _noise(seed: int, from_s: float, every_s: float, sd_m: float | None = None, tau_s: float | None = None):
    """apollo/main.py's noise: the specified sigma at the true altitude unless `sd_m`
    is given, and with `tau_s` a first-order Gauss-Markov process instead of new draws."""
    z = np.random.default_rng(seed).standard_normal(4096)
    if tau_s is not None:
        rho = 0.0 if tau_s <= 0.0 else float(np.exp(-every_s / tau_s))
        z = z.copy()
        for k in range(1, z.size):
            z[k] = rho * z[k - 1] + np.sqrt(1.0 - rho * rho) * z[k]
    state = {"window": -1, "value": 0.0}

    def error(t: float, h: float) -> float:
        if t < from_s - 1e-9:
            return 0.0
        window = int((t - from_s + 1e-9) // every_s)
        if window != state["window"]:
            state["window"], state["value"] = window, float(z[window]) * (spec_sigma_m(h) if sd_m is None else sd_m)
        return state["value"]

    return error


def _outcomes(flown: list[dict]) -> dict:
    speeds = np.array([f["speed"] for f in flown])
    fails = [f["speed"] > SPEED_LIMIT or f["upright"] < UPRIGHT_MIN for f in flown]
    return {"flights": len(flown), "predicted_failures": int(sum(fails)),
            "predicted_horizontal_speed_mps": _spread(speeds),
            "touchdown_shift_s": _spread([f["touchdown_shift_s"] for f in flown]),
            "swing_shift_s": _spread([f["swing_shift_s"] for f in flown]),
            "per_flight_horizontal_speed_mps": [round(float(v), 4) for v in speeds],
            "per_flight_fails": [bool(x) for x in fails]}  # fmt: skip


def radar_replay() -> dict:
    descents = _descents()
    levels = []
    for name in make_plans.REGISTRY["radar_replay"]["levels"]:
        error, times, errors = _profile(name)
        flown = [_fly(d, error) for d in descents.values()]
        levels.append({"altimeter_profile": name, "rows": len(times),
                       "error_m": {"rms": float(np.sqrt(np.mean(errors**2))), "min": float(errors.min()), "max": float(errors.max())},
                       **_outcomes(flown)})  # fmt: skip
    return {
        "campaign": "radar_replay",
        "claim": "Apollo 11's own radar errors near the ground, as the record pins them, do not fail the "
                 "example: they are too brief for its altitude loop (time constant about 22 s) to move the "
                 "touchdown far, and they come after the 40 m switch, so the swing keeps its timing.",
        "sign": "error = altitude the flight software is told minus the true altitude",
        "method": "deviation from each descent's error-free trace (results/terminal), see scripts/predict.py",
        "from": {"traces_sha256": plans.sha256(RESULTS / "terminal" / "traces.csv"),
                 "profiles": {name: plans.sha256(ROOT / "apollo" / "data" / f"{name}.csv")
                              for name in make_plans.REGISTRY["radar_replay"]["levels"]}},
        "model_check_with_no_error": _check_model(descents),
        "weakest_points": [
            "The vertical model leaves out the throttle's lag and the attitude's effect on vertical thrust.",
            "If the told altitude crosses 40 m more than once, the time spent above it is treated as a "
            "delay of the swing.",
        ],
        "levels": levels,
    }  # fmt: skip


def spec_noise() -> dict:
    descents = _descents()
    entry = make_plans.REGISTRY["spec_noise"]
    plan = plans.read_plan(CAMPAIGNS / "spec_noise" / "plan.csv")
    by_flight = list(descents.values())
    flown = []
    for row in plan:
        descent = by_flight[int(row["meta.flight"])]
        error = _noise(int(row["meta.altimeter_noise_seed"]), float(row["meta.altimeter_noise_from_s"]),
                       float(row["meta.altimeter_noise_every_s"]))  # fmt: skip
        flown.append(_fly(descent, error))
    out = _outcomes(flown)
    sigma = {f"at_{h}_m": spec_sigma_m(h) for h in (2.4, 10.0, 40.0, 100.0)}
    return {
        "campaign": "spec_noise",
        "claim": "A radar that meets its specification with errors that are fresh every reading fails the "
                 "example far less often than the same size held constant (fourteenth): the altitude loop "
                 "averages fresh errors away. What it does not average is the moment the told altitude "
                 "first falls below 40 m.",
        "sigma_m": sigma,
        "fixed": entry["fixed"],
        "from": {"traces_sha256": plans.sha256(RESULTS / "terminal" / "traces.csv"),
                 "plan_sha256": plans.sha256(CAMPAIGNS / "spec_noise" / "plan.csv")},
        "model_check_with_no_error": _check_model(descents),
        "weakest_points": [
            "Fresh noise makes the told altitude cross 40 m several times; each stretch above it is "
            "treated as a delay of the swing, which ignores how the swing restarts.",
            "Rows forecast within 0.05 m/s of the limit can go either way.",
        ],
        "rows_within_0.05_mps_of_the_limit": int(sum(abs(f["speed"] - SPEED_LIMIT) < 0.05 for f in flown)),
        **out,
    }  # fmt: skip


def lockon_replay() -> dict:
    descents = _descents(start_s=0.0)
    levels = []
    for name in make_plans.REGISTRY["lockon_replay"]["levels"]:
        error, times, errors = _profile(name)
        flown = [_fly(d, error) for d in descents.values()]
        levels.append({"altimeter_profile": name, "rows": len(times),
                       "error_m": {"first": float(errors[0]), "zero_from_s": float(times[-1])},
                       "deepest_dip_m": _spread([f["deepest_dip_m"] for f in flown]),
                       "dip_at_p66_m": _spread([f["dip_at_p66_m"] for f in flown]),
                       **_outcomes(flown)})  # fmt: skip
    return {
        "campaign": "lockon_replay",
        "claim": "The largest altitude error Apollo 11 flew with, 670 m at lock-on, does not fail the "
                 "example: the guidance dives to make the told altitude match its reference, the radar "
                 "removes the error minutes before the ground, and the dive has decayed long before "
                 "the 40 m switch. As flown and as late as the mission rules allowed, every descent "
                 "lands within a few hundredths of a m/s of its error-free speed.",
        "sign": "error = altitude the flight software is told minus the true altitude",
        "method": "deviation from each descent's error-free trace (results/terminal, the 1 Hz record "
                  "before 380 s), from t = 0, see scripts/predict.py",
        "from": {"traces_sha256": plans.sha256(RESULTS / "terminal" / "traces.csv"),
                 "descent_1hz_sha256": plans.sha256(RESULTS / "terminal" / "descent_1hz.csv"),
                 "profiles": {name: plans.sha256(ROOT / "apollo" / "data" / f"{name}.csv")
                              for name in make_plans.REGISTRY["lockon_replay"]["levels"]}},
        "model_check_with_no_error": _check_model(descents),
        "weakest_points": [
            "Until the throttle-down the engine is held at its fixed throttle point and guidance "
            "can only turn the thrust; the model assumes the vertical command is met, and leaves out "
            "what the dive does to the horizontal channel and to the time of the throttle-down.",
            "Propellant is not forecast.",
        ],
        "levels": levels,
    }  # fmt: skip


def _constant_sweep_check(descents: dict) -> dict:
    """The model run on the constant errors of results/altimeter, which has been flown:
    how many of its 1,008 outcomes it gives back, and how close its speeds come."""
    sweep = campaign.load(RESULTS / "altimeter")
    bias = np.array([float(x) for x in sweep.meta["altimeter_bias_m"]])
    flight = np.array([int(x) for x in sweep.meta["flight"]])
    ok, speed = sweep.outcomes(), sweep.metrics["horizontal_speed_mps"]
    by_flight = list(descents.values())
    agree, levels = 0, []
    for level in sorted(set(bias.tolist())):
        rows = np.flatnonzero(bias == level)
        flown = [_fly(by_flight[flight[r]], lambda t, h, b=level: b) for r in rows]
        fails = np.array([f["speed"] > SPEED_LIMIT or f["upright"] < UPRIGHT_MIN for f in flown])
        miss = np.array([f["speed"] for f in flown]) - speed[rows]
        agree += int((fails == ~ok[rows]).sum())
        levels.append({"altimeter_bias_m": level, "flown_failures": int((~ok[rows]).sum()), "model_failures": int(fails.sum()),
                       "speed_error_rms_mps": float(np.sqrt(np.mean(miss**2)))})  # fmt: skip
    return {"flights": int(bias.size), "outcomes_given_back": agree, "levels": levels}


def persistence() -> dict:
    descents = _descents(start_s=0.0)
    entry = make_plans.REGISTRY["persistence"]
    plan = plans.read_plan(CAMPAIGNS / "persistence" / "plan.csv")
    by_flight = list(descents.values())
    rows_by_level: dict[float, list[dict]] = defaultdict(list)
    for row in plan:
        tau = float(row["meta.altimeter_noise_tau_s"])
        error = _noise(int(row["meta.altimeter_noise_seed"]), float(row["meta.altimeter_noise_from_s"]),
                       float(row["meta.altimeter_noise_every_s"]), sd_m=float(row["meta.altimeter_noise_sd_m"]),
                       tau_s=tau)  # fmt: skip
        rows_by_level[tau].append(_fly(by_flight[int(row["meta.flight"])], error))
    # A second forecast for the constant level that uses no model: each row's constant
    # error is its first draw, and the flown sweep (results/altimeter) gives the same
    # descent's touchdown speed at the errors on either side of it.
    sweep = campaign.load(RESULTS / "altimeter")
    bias = np.array([float(x) for x in sweep.meta["altimeter_bias_m"]])
    flight = np.array([int(x) for x in sweep.meta["flight"]])
    levels_m = np.array(sorted(set(bias.tolist())))
    by_descent = [np.array([sweep.metrics["horizontal_speed_mps"][(bias == b) & (flight == f)][0] for b in levels_m])
                  for f in range(len(by_flight))]  # fmt: skip
    interpolated = []
    for row in plan:
        if np.isinf(float(row["meta.altimeter_noise_tau_s"])):
            b = float(np.random.default_rng(int(row["meta.altimeter_noise_seed"])).standard_normal(4096)[0]) * 0.5
            interpolated.append(float(np.interp(b, levels_m, by_descent[int(row["meta.flight"])])))
    interpolated = np.array(interpolated)
    levels = []
    for tau in entry["levels"]:
        flown = rows_by_level[float(tau)]
        levels.append({"altimeter_noise_tau_s": tau if np.isfinite(tau) else "inf",
                       "per_reading_persistence": 0.0 if tau == 0 else float(np.exp(-2.0 / tau)),
                       **_outcomes(flown)})  # fmt: skip
    return {
        "campaign": "persistence",
        "claim": "At one size of error (standard deviation 0.5 m), how often the design fails depends on how "
                 "long the error lasts. New at every 2-s reading, the altitude loop (slowest time constant "
                 "about 22 s, from its gains 0.04 and 0.45) averages it, and no or almost no descent fails; "
                 "lasting a minute or more, it moves the touchdown like a constant and fails about as often as "
                 "fourteenth's constant error on these descents (the altimeter sweep gives a landing rate of "
                 "91.5% for it). The change comes between 6 and 60 s.",
        "sign": "error = altitude the flight software is told minus the true altitude",
        "method": "deviation from each descent's error-free trace (results/terminal, the 1 Hz record before "
                  "380 s), from t = 0, see scripts/predict.py; the same model as radar_replay, spec_noise and "
                  "lockon_replay",
        "fixed": entry["fixed"],
        "from": {"traces_sha256": plans.sha256(RESULTS / "terminal" / "traces.csv"),
                 "descent_1hz_sha256": plans.sha256(RESULTS / "terminal" / "descent_1hz.csv"),
                 "plan_sha256": plans.sha256(CAMPAIGNS / "persistence" / "plan.csv")},
        "model_check_with_no_error": _check_model(descents),
        "model_check_on_the_flown_constant_sweep": _constant_sweep_check(descents),
        "constant_level_from_the_flown_sweep": {
            "what": "each row's constant error, with the same descent's flown touchdown speeds at the sweep's "
                    "errors on either side of it joined by a straight line; no model",
            "predicted_failures": int((interpolated > SPEED_LIMIT).sum()),
            "per_flight_horizontal_speed_mps": [round(float(v), 4) for v in interpolated],
        },
        "weakest_points": [
            "An error that lasts makes the told altitude cross 40 m once, early or late; a fast one can make "
            "it cross several times, and each stretch above 40 m is treated as a delay of the swing.",
            "Rows forecast within 0.05 m/s of the limit can go either way; at the constant level the model "
            "gave back 1,004 of the sweep's 1,008 outcomes, and the four it missed were at +0.75 and +8 m.",
        ],
        "levels": levels,
    }  # fmt: skip


PREDICTIONS = {"altimeter": altimeter, "altimeter_damped": altimeter_damped, "cliff_24hz": cliff_24hz,
               "fourteenth": fourteenth, "radar_replay": radar_replay, "spec_noise": spec_noise,
               "lockon_replay": lockon_replay, "persistence": persistence}  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="predictions to write (default: all)")
    parser.add_argument("--show", action="store_true", help="print, do not write")
    args = parser.parse_args()
    for name in args.names or list(PREDICTIONS):
        target = CAMPAIGNS / name / "prediction.json"
        if args.show:
            print(json.dumps(PREDICTIONS[name](), indent=1))
        elif target.exists():
            print(f"keep {name:17s} {plans.sha256(target)[:16]}  (exists, not rewritten)")
        elif (RESULTS / name / "results.csv").exists():
            print(f"skip {name:17s} the campaign has already run: a prediction now would not be one")
        else:
            target.write_text(json.dumps(PREDICTIONS[name](), indent=1) + "\n", encoding="utf-8", newline="\n")
            print(f"new  {name:17s} {plans.sha256(target)[:16]}  {target.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
