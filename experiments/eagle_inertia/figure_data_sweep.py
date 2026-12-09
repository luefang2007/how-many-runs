"""Write figures/data_altitude_inertia.js: the altimeter sweep flown as shipped and on Eagle's inertia.

    python -I figure_data_sweep.py <how-many-runs root>

Records: results/altimeter (the 48 replay descents at 21 constant altimeter errors, the example as shipped) and
experiments/eagle_inertia/results/ei_A_sweep (the same plan with APOLLO_INERTIA_VARIANT=A: inertia scaled per axis so
the nominal touchdown equals Eagle's, Apollo 11 Mission Report Table A-I; gains unchanged). The swing ratio (median
ratio of successive extremes of the downrange velocity after 410 s, error-free runs) comes from the traces of
experiments/eagle_inertia/results/ei_base and ei_A.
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
    if df["meta.flight"].isna().any() or len(df) != len(plan):
        raise SystemExit(f"{path}: rows do not match the altimeter plan")
    df["state"] = np.where(df.status != "ok", "u", np.where(df.soft_landing.astype(str).str.lower() == "true", "p", "f"))
    return df


ship, eagle = load(ROOT / "results" / "altimeter"), load(E / "results" / "ei_A_sweep")
levels = sorted(plan["meta.altimeter_bias_m"].unique().tolist())


def per_flight(df):
    out = []
    for f in range(48):
        g = df[df["meta.flight"] == f].sort_values("meta.altimeter_bias_m")
        if g["meta.altimeter_bias_m"].tolist() != levels:
            raise SystemExit(f"flight {f} is not flown at every error")
        out.append({"hs": [round(float(x), 4) for x in g.horizontal_speed_mps], "state": "".join(g.state)})
    return out


def swing_ratio(trace_csv, plan_csv):
    tr = pd.read_csv(trace_csv).merge(pd.read_csv(plan_csv)[["run_id", "meta.altimeter_bias_m"]], on="run_id")
    ratios = []
    for _, g in tr[tr["meta.altimeter_bias_m"] == 0.0].groupby("run_id"):
        g = g[(g.landed == 0) & (g.t_s >= 410)]
        t, vx = g.t_s.values, g.vx_mps.values
        cuts = [0] + list(np.where(np.diff(np.sign(vx)) != 0)[0] + 1) + [len(vx)]
        ext = [vx[a + np.argmax(np.abs(vx[a:b]))] for a, b in zip(cuts, cuts[1:]) if b - a >= 3]
        ext = ext[1:]  # the first segment starts at the window's edge, not at a peak
        ratios += [abs(q) / abs(p) for p, q in zip(ext, ext[1:])]
    return float(np.median(ratios)), len(ratios)


ship_ratio, n_ship = swing_ratio(E / "results" / "ei_base" / "traces.csv", E / "plan.csv")
eagle_ratio, n_eagle = swing_ratio(E / "results" / "ei_A" / "traces.csv", E / "plan.csv")

count = lambda df: [{"altimeter_bias_m": b, "pass": int((df[df["meta.altimeter_bias_m"] == b].state == "p").sum()),
                     "fail": int((df[df["meta.altimeter_bias_m"] == b].state == "f").sum())} for b in levels]
ship_f, eagle_f = per_flight(ship), per_flight(eagle)
records = {
    "source": "results/altimeter (as shipped), experiments/eagle_inertia/results/ei_A_sweep (Eagle's inertia), "
              "swing ratios from experiments/eagle_inertia/results/ei_base and ei_A traces",
    "levels": levels, "limit": 1.0,
    "flights": [{"ship": s, "eagle": e} for s, e in zip(ship_f, eagle_f)],
    "numbers": {"ship": {"runs": len(ship), "levels": count(ship)},
                "eagle": {"runs": len(eagle), "levels": count(eagle)},
                "swing_ratio": {"ship": round(ship_ratio, 3), "eagle": round(eagle_ratio, 3),
                                "half_cycles": {"ship": n_ship, "eagle": n_eagle}},
                "eagle_factor": {"roll": round(21970 / 52084, 3), "pitch": round(18530 / 48078, 3), "yaw": round(17059 / 30049, 3)}},
}
out = ROOT / "figures" / "data_altitude_inertia.js"
out.write_text("window.RECORDS = " + json.dumps(records, separators=(",", ":")) + ";\n", encoding="utf-8")
print("wrote", out, "| ship fail", sum(l["fail"] for l in records["numbers"]["ship"]["levels"]),
      "| eagle fail", sum(l["fail"] for l in records["numbers"]["eagle"]["levels"]),
      "| swing ratio ship", round(ship_ratio, 3), "eagle", round(eagle_ratio, 3), "| half-cycles", n_ship, n_eagle)
