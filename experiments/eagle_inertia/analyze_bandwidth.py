"""Bandwidth arms (variant W): flown against the forecast written before they flew (bandwidth_prediction.json).

    python -I analyze_bandwidth.py <how-many-runs root>

Same plan as the first three arms: 48 descents at 0 m and at +1 m altimeter error. The arms already flown
(ei_base = shipped, ei_A = Eagle's inertia with the example's gains, ei_B = gains scaled with the inertia) are
measured with the same code for reference.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight", "param.rcs_propellant_kg"]]
doc = json.loads((E / "bandwidth_prediction.json").read_text(encoding="utf-8"))
fc = doc["arms_forecast"]

WN_SHIP = np.sqrt(5500.0 / 2 / 48078.0)
Z_SHIP = 21000.0 / (2 * np.sqrt(5500.0 / 2 * 48078.0))
F = 18530.0 / 48078.0
LOOPS = {"base": (WN_SHIP, Z_SHIP), "A": (WN_SHIP / np.sqrt(F), Z_SHIP / np.sqrt(F)), "B": (WN_SHIP, Z_SHIP)}
for name, a in fc.items():
    LOOPS[name] = (a["omega_n"], a["zeta_attitude"])


def load(arm):
    df = pd.read_csv(E / "results" / f"ei_{arm}" / "results.csv").merge(plan, on="run_id", how="left")
    df["soft"] = df.soft_landing.astype(str).str.lower() == "true"
    df["rcs_used"] = df["param.rcs_propellant_kg"] - df.rcs_fuel_remaining_kg
    return df


def extrema(arm, t0=410.0):
    """Per 0 m run: the extremes of vx between its sign changes from t0 on, the first (window-edge) one dropped."""
    tr = pd.read_csv(E / "results" / f"ei_{arm}" / "traces.csv").merge(plan[["run_id", "meta.altimeter_bias_m", "meta.flight"]], on="run_id")
    out = {}
    for rid, g in tr.groupby("run_id"):
        if g["meta.altimeter_bias_m"].iloc[0] != 0.0:
            continue
        g = g[g.landed == 0].sort_values("t_s")
        t, vx = g.t_s.values, g.vx_mps.values
        m = t >= t0
        t, vx = t[m], vx[m]
        idx = np.where(np.diff(np.sign(vx)) != 0)[0]
        cuts = [0] + list(idx + 1) + [len(vx)]
        ext = []
        for i in range(len(cuts) - 1):
            if cuts[i + 1] - cuts[i] < 3:
                continue
            j = int(np.argmax(np.abs(vx[cuts[i]:cuts[i + 1]]))) + cuts[i]
            ext.append((float(t[j]), float(vx[j])))
        out[int(g["meta.flight"].iloc[0])] = {"ext": ext[1:], "crossings": len(idx), "vx380": float(g.vx_mps.iloc[0]),
                                               "t": g.t_s.values, "vx": g.vx_mps.values, "alt": g.altitude_m.values}
    return out


def ring(ex, floor=0.0):
    sp, ra = [], []
    for r in ex.values():
        e = r["ext"]
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            if abs(v1) >= floor and abs(v2) >= floor:
                sp.append(t2 - t1)
                ra.append(abs(v2) / abs(v1))
    if not ra:
        return {"pairs": 0}
    lr = -np.log(np.median(ra))
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3),
            "zeta": round(float(lr / np.sqrt(np.pi ** 2 + lr ** 2)), 3)}


rows, rings = [], {}
for arm in ["base", "B", "A", "W1.25", "W1.611", "W2.5", "W4.2", "W6.3"]:
    if not (E / "results" / f"ei_{arm}" / "results.csv").exists():
        print(f"{arm}: not flown yet")
        continue
    df = load(arm)
    z0 = df[df["meta.altimeter_bias_m"] == 0.0].sort_values("meta.flight")
    z1 = df[df["meta.altimeter_bias_m"] == 1.0].sort_values("meta.flight")
    d = z1.horizontal_speed_mps.values - z0.horizontal_speed_mps.values
    wn, z = LOOPS[arm]
    row = {"arm": arm, "omega_n": round(float(wn), 4), "zeta_att": round(float(z), 3), "lag_s": round(float(2 * z / wn), 2),
           "runs": len(df), "status": df.status.value_counts().to_dict(), "udp_timeouts": int(df.udp_timeouts.sum()),
           "fail_0": int((~z0.soft).sum()), "h_med_0": round(float(z0.horizontal_speed_mps.median()), 3),
           "h_max_0": round(float(z0.horizontal_speed_mps.max()), 3),
           "fail_1": int((~z1.soft).sum()), "h_med_1": round(float(z1.horizontal_speed_mps.median()), 3),
           "h_max_1": round(float(z1.horizontal_speed_mps.max()), 3),
           "dh_med": round(float(np.median(d)), 3), "dh_absmed": round(float(np.median(np.abs(d))), 3),
           "dh_range": [round(float(d.min()), 3), round(float(d.max()), 3)],
           "rcs_used_med": round(float(df.rcs_used.median()), 2), "t_td_med": round(float(df.t_touchdown_s.median()), 2),
           "pitch_rmse_med": round(float(df.pitch_rmse_deg.median()), 3),
           "vtd_med": round(float(df.touchdown_speed_mps.median()), 3),
           "reasons": df.loc[~df.soft, "failure_reason"].astype(str).value_counts().head(3).to_dict()}
    if arm in fc:
        f = fc[arm]["touchdown"]
        p0, p1 = np.array(f["+0 m"]["per_flight"]), np.array(f["+1 m"]["per_flight"])
        row["fc_fail"] = [f["+0 m"]["fail"], f["+1 m"]["fail"]]
        row["fc_h_med"] = [f["+0 m"]["h_median"], f["+1 m"]["h_median"]]
        row["fc_rms"] = [round(float(np.sqrt(np.mean((p0 - z0.horizontal_speed_mps.values) ** 2))), 3),
                         round(float(np.sqrt(np.mean((p1 - z1.horizontal_speed_mps.values) ** 2))), 3)]
        row["fc_dh_med"] = round(float(np.median(p1 - p0)), 3)
        row["fc_ring"] = fc[arm]["ring"]
    if (E / "results" / f"ei_{arm}" / "traces.csv").exists():
        ex = extrema(arm)
        rings[arm] = ex
        row["ring_all"] = ring(ex)
        row["ring_floor_0.02"] = ring(ex, 0.02)
        row["crossings_med"] = float(np.median([r["crossings"] for r in ex.values()]))
        row["first_peak_med"] = round(float(np.median([abs(r["ext"][0][1]) for r in ex.values() if r["ext"]] or [0])), 3)
        row["vx380_med"] = round(float(np.median([r["vx380"] for r in ex.values()])), 3)
    rows.append(row)
    print(json.dumps(row))

# State at 380 s and touchdown time against arm A (the forecast's starting point), per flight
if "A" in rings:
    tdA = load("A")
    tdA = tdA[tdA["meta.altimeter_bias_m"] == 0.0].set_index("meta.flight").t_touchdown_s
    for arm in [a for a in rings if a.startswith("W")]:
        dv = [rings[arm][f]["vx380"] - rings["A"][f]["vx380"] for f in rings[arm] if f in rings["A"]]
        tdW = load(arm)
        tdW = tdW[tdW["meta.altimeter_bias_m"] == 0.0].set_index("meta.flight").t_touchdown_s
        dt = (tdW - tdA).dropna().values
        print(f"{arm} vs A: vx at 380 s differs by median {np.median(dv):+.3f} (max |{np.abs(dv).max():.3f}|) m/s; "
              f"touchdown time by median {np.median(dt):+.2f} s (range {dt.min():+.2f} to {dt.max():+.2f})")

# One descent shown: vx after 400 s, every ~5 s
for arm, ex in rings.items():
    r = ex.get(7)
    if r is None:
        continue
    m = r["t"] >= 400
    t, vx = r["t"][m], r["vx"][m]
    pick = np.arange(0, len(t), max(1, int(round(5 / np.median(np.diff(t))))))
    print(f"flight 7 {arm:7s}", " ".join(f"{vx[i]:+.2f}" for i in pick))
pd.DataFrame(rows).to_json(E / "bandwidth_flown.json", orient="records", indent=1)
