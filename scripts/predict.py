"""Write down what four campaigns should show, before they run.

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


PREDICTIONS = {"altimeter": altimeter, "altimeter_damped": altimeter_damped, "cliff_24hz": cliff_24hz,
               "fourteenth": fourteenth}  # fmt: skip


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
