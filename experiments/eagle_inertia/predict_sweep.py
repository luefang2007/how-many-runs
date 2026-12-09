"""Forecast arm A (Eagle's inertia, the example's gains) over the altimeter sweep, before it flies.

    python -I predict_sweep.py <how-many-runs root>

Same method as scripts/predict.py altimeter(), applied to arm A's own error-free traces
(results/ei_A, the 48 runs flown with no error): for an error b > 0, contact comes where
the error-free descent was b above the contact height, so the touchdown is read off the
trace; for b < 0 contact comes after the trace ends, and a damped sinusoid fitted to the
last 40 s of the trace is run on. The functions below are copied from scripts/predict.py
so this file runs on its own. It writes sweep_prediction.json and refuses to overwrite it.
"""

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
OUT = E / "sweep_prediction.json"
CONTACT_HEIGHT_M = 2.40
SPEED_LIMIT = 1.0
UPRIGHT_MIN = 0.94
FIT_WINDOW_S = 40.0
COLUMNS = ("t_s", "altitude_m", "vertical_speed_mps", "horizontal_speed_mps", "vx_mps", "pitch_deg", "landed")


def traces(path):
    rows = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["run_id"]].append([float(row[n]) for n in COLUMNS])
    out = {}
    for run_id, values in rows.items():
        table = np.array(values)
        out[run_id] = table[table[:, 6] < 0.5]
    return out


def early(trace, bias):
    t, altitude, speed, pitch = trace[:, 0], trace[:, 1], trace[:, 3], trace[:, 5]
    late = t > t[-1] - 60.0
    when = float(np.interp(CONTACT_HEIGHT_M + bias, altitude[late][::-1], t[late][::-1]))
    return {"t": when, "speed": float(np.interp(when, t, speed)),
            "upright": float(np.cos(np.radians(abs(np.interp(when, t, pitch)))))}


def swing(trace):
    t, vx = trace[:, 0], trace[:, 4]
    window = t > t[-1] - FIT_WINDOW_S
    tau = t[window] - t[-1]

    def residual(p):
        return p[0] * np.exp(-p[1] * tau) * np.cos(p[2] * tau + p[3]) + p[4] - vx[window]

    fits = [least_squares(residual, [1.0, 0.02, 2 * np.pi / 33.0, phase, 0.0]) for phase in (0.0, 1.5, 3.0, 4.5)]
    best = min(fits, key=lambda fit: fit.cost)
    return best.x, float(np.sqrt(np.mean(best.fun ** 2)))


def late(trace, fit, bias):
    t, vertical = trace[:, 0], trace[:, 2]
    rate = float(-vertical[t > t[-1] - 5.0].mean())
    wait = (trace[-1, 1] - CONTACT_HEIGHT_M - bias) / rate
    speed = abs(fit[0] * np.exp(-fit[1] * wait) * np.cos(fit[2] * wait + fit[3]) + fit[4])
    return {"t": float(t[-1] + wait), "speed": float(speed)}


def spread(values):
    values = np.asarray(values, dtype=float)
    return {"min": round(float(values.min()), 4), "median": round(float(np.median(values)), 4),
            "max": round(float(values.max()), 4)}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if OUT.exists():
    sys.exit(f"refusing to overwrite {OUT}")

plan = read_csv(E / "plan.csv")
results = {r["run_id"]: r for r in read_csv(E / "results" / "ei_A" / "results.csv")}
zero = sorted((int(r["meta.flight"]), r["run_id"]) for r in plan if float(r["meta.altimeter_bias_m"]) == 0.0)
one = {int(r["meta.flight"]): r["run_id"] for r in plan if float(r["meta.altimeter_bias_m"]) == 1.0}
assert [f for f, _ in zero] == list(range(48))
tr_all = traces(E / "results" / "ei_A" / "traces.csv")
tr = {f: tr_all[rid] for f, rid in zero}

# the sweep's plan must be the same 48 descents, flight for flight
sweep = read_csv(ROOT / "campaigns" / "altimeter" / "plan.csv")
params = [c for c in plan[0] if c.startswith("param.")]
by_flight = {int(r["meta.flight"]): r for r in plan if float(r["meta.altimeter_bias_m"]) == 0.0}
for r in sweep:
    mine = by_flight[int(r["meta.flight"])]
    if any(float(r[p]) != float(mine[p]) for p in params):
        sys.exit(f"altimeter plan row {r['run_id']} is not flight {r['meta.flight']} of the eagle plan")
levels = sorted({float(r["meta.altimeter_bias_m"]) for r in sweep})

fits = {f: swing(tr[f]) for f in range(48)}

# check of the method on the one error A has already flown (+1 m): not a forecast
check = np.array([early(tr[f], 1.0)["speed"] for f in range(48)])
flown = np.array([float(results[one[f]]["horizontal_speed_mps"]) for f in range(48)])
check_rms = float(np.sqrt(np.mean((check - flown) ** 2)))

out_levels = []
for bias in levels:
    if bias == 0.0:
        speeds = np.array([float(results[rid]["horizontal_speed_mps"]) for _, rid in zero])
        times = np.array([float(results[rid]["t_touchdown_s"]) for _, rid in zero])
        fails = int(sum(results[rid]["soft_landing"].lower() != "true" for _, rid in zero))
        method = "arm A's error-free record itself (results/ei_A, 0 m)"
    elif bias > 0.0:
        points = [early(tr[f], bias) for f in range(48)]
        speeds = np.array([p["speed"] for p in points])
        times = np.array([p["t"] for p in points])
        fails = int(sum(p["speed"] > SPEED_LIMIT or p["upright"] < UPRIGHT_MIN for p in points))
        method = "read off arm A's error-free trace where it was this far above the contact height"
    else:
        points = [late(tr[f], fits[f][0], bias) for f in range(48)]
        speeds = np.array([p["speed"] for p in points])
        times = np.array([p["t"] for p in points])
        fails = int((speeds > SPEED_LIMIT).sum())
        method = "the swing fitted to the last 40 s of arm A's error-free trace, run on past its end"
    out_levels.append({"altimeter_bias_m": bias, "method": method, "flights": 48,
                       "predicted_failures": fails,
                       "predicted_horizontal_speed_mps": spread(speeds),
                       "predicted_t_touchdown_s": spread(times),
                       "per_flight_horizontal_speed_mps": [round(float(v), 4) for v in speeds]})

par = np.array([fits[f][0] for f in range(48)])
doc = {
    "written": datetime.now().isoformat(timespec="seconds"),
    "campaign": "ei_A_sweep: campaigns/altimeter/plan.csv (21 errors x the same 48 descents) flown with APOLLO_INERTIA_VARIANT=A",
    "claim": "With Eagle's inertia and the example's gains the swing is damped (each peak about 0.4 of the one before), "
             "so moving the touchdown along it by about 2 s a metre keeps the horizontal speed well under 1 m/s at every error.",
    "sign": "altimeter_bias_m = altitude the flight software is told minus the true altitude",
    "from": {"traces": "experiments/eagle_inertia/results/ei_A/traces.csv (0 m runs, thinned to 8 Hz, from 380 s)",
             "baseline": "experiments/eagle_inertia/results/ei_A (0 m)"},
    "method_check_on_flown_plus_1m": {"rms_error_mps": round(check_rms, 4),
                                      "max_abs_error_mps": round(float(np.abs(check - flown).max()), 4),
                                      "note": "+1 m was flown before this file was written; this checks the method, it is not a forecast"},
    "swing_fit": {"window_s": FIT_WINDOW_S,
                  "period_s": spread(2 * np.pi / np.abs(par[:, 2])),
                  "decay_per_s": spread(par[:, 1]),
                  "rms_error_mps": spread([fits[f][1] for f in range(48)])},
    "weakest_points": [
        "For large positive errors contact is read near the swing's earlier peaks; the 444 s peak is the one that could reach 1 m/s.",
        "For negative errors the fit is run past the trace's end, as in scripts/predict.py.",
        "The thinned trace (8 Hz) is coarser than results/terminal's.",
    ],
    "levels": out_levels,
}
OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
print("method check on flown +1 m: rms", round(check_rms, 4), "max", round(float(np.abs(check - flown).max()), 4))
print("swing period", doc["swing_fit"]["period_s"], "decay", doc["swing_fit"]["decay_per_s"])
for lv in out_levels:
    print(f"{lv['altimeter_bias_m']:+6.2f} m: predicted fail {lv['predicted_failures']:2d}  h {lv['predicted_horizontal_speed_mps']}")
