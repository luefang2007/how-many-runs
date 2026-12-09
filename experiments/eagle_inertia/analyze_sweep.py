"""Arm A over the altimeter sweep: flown against forecast and against the shipped example.

    python -I analyze_sweep.py <how-many-runs root>
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
plan = pd.read_csv(ROOT / "campaigns" / "altimeter" / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]


def load(path):
    df = pd.read_csv(path / "results.csv").merge(plan, on="run_id", how="left")
    df["soft"] = df.soft_landing.astype(str).str.lower() == "true"
    return df


a = load(E / "results" / "ei_A_sweep")
base = load(ROOT / "results" / "altimeter")
pred = json.loads((E / "sweep_prediction.json").read_text(encoding="utf-8"))
print("A sweep rows", len(a), "status", a.status.value_counts().to_dict(),
      "udp_timeouts", a.udp_timeouts.sum(), "landed", a.landed.value_counts().to_dict())

rows = []
for lv in pred["levels"]:
    b = lv["altimeter_bias_m"]
    g = a[a["meta.altimeter_bias_m"] == b].sort_values("meta.flight")
    gb = base[base["meta.altimeter_bias_m"] == b].sort_values("meta.flight")
    p = np.array(lv["per_flight_horizontal_speed_mps"])
    h = g.horizontal_speed_mps.values
    err = h - p
    fails = int((~g.soft).sum())
    reasons = ""
    if fails:
        bad = g[~g.soft]
        reasons = f"h>1 {(bad.horizontal_speed_mps > 1).sum()}, v>3 {(bad.touchdown_speed_mps > 3).sum()}, tilt {(bad.upright_dot < 0.94).sum()}"
    rows.append({"bias_m": b, "A_fail_forecast": lv["predicted_failures"], "A_fail_flown": fails,
                 "A_h_med": round(float(np.median(h)), 3), "A_h_max": round(float(h.max()), 3),
                 "fc_rms": round(float(np.sqrt(np.mean(err ** 2))), 4), "fc_maxabs": round(float(np.abs(err).max()), 4),
                 "base_fail": int((~gb.soft).sum()), "base_h_med": round(float(gb.horizontal_speed_mps.median()), 3),
                 "A_t_td_med": round(float(g.t_touchdown_s.median()), 2), "reasons": reasons})
t = pd.DataFrame(rows)
print(t.to_string(index=False))
print("totals: A flown fail", t.A_fail_flown.sum(), "of", len(a), "| A forecast fail", t.A_fail_forecast.sum(),
      "| base fail", t.base_fail.sum(), "of", len(base))
print("forecast misses (outcome):", int((t.A_fail_flown != t.A_fail_forecast).sum()), "levels")
print("A overall max h", round(a.horizontal_speed_mps.max(), 3), "at bias", float(a.loc[a.horizontal_speed_mps.idxmax(), "meta.altimeter_bias_m"]))

# the 0 m and +1 m levels against arm A flown earlier (same flights, different seeds)
ea = pd.read_csv(E / "results" / "ei_A" / "results.csv").merge(
    pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]], on="run_id")
for b in (0.0, 1.0):
    x = ea[ea["meta.altimeter_bias_m"] == b].set_index("meta.flight").horizontal_speed_mps
    y = a[a["meta.altimeter_bias_m"] == b].set_index("meta.flight").horizontal_speed_mps
    print(f"repeat of ei_A at {b:+.0f} m: max |diff| {float((x - y).abs().max()):.6f}")
