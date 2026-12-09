"""Arm DGEC after it flew: what the offset centre of gravity changed, flight by flight against arm DGE.

    python -I dgec_extra.py <how-many-runs root>

Computed after flying (not forecast): touchdown speed paired by run, the landing point, the hover tilt against the trim,
the drift against the closed form g tan(trim) / 0.25, the late wiggle about the drift, the gimbal against the trim,
and the estimator.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path(sys.argv[1]) / "experiments" / "eagle_inertia"
R = E / "results"
G, K = 1.622, 0.25
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]


def res(arm):
    return pd.read_csv(R / f"ei_{arm}" / "results.csv").merge(plan, on="run_id").set_index("run_id").sort_index()


def q(x, nd=3):
    x = np.asarray(x, dtype=float)
    return f"median {np.median(x):+.{nd}f}, range {x.min():+.{nd}f} to {x.max():+.{nd}f}"


c, d = res("DGEC"), res("DGE")
print("runs", len(c), "statuses", c.status.value_counts().to_dict(), "| soft", int((c.soft_landing.astype(str).str.lower() == "true").sum()))

# 1. touchdown horizontal speed, paired
dh = c.horizontal_speed_mps - d.horizontal_speed_mps
print("\n1. touchdown horizontal speed: DGEC", q(c.horizontal_speed_mps), "| DGE", q(d.horizontal_speed_mps),
      f"| DGEC - DGE {q(dh)}; DGEC higher in {int((dh > 0).sum())} of {len(dh)}")
for b in (0.0, 1.0):
    m = c["meta.altimeter_bias_m"] == b
    print(f"   {b:+.0f} m: DGEC median {c.horizontal_speed_mps[m].median():.4f}, max {c.horizontal_speed_mps[m].max():.4f}")

# 2. landing point, paired
for col in ("td_x_m", "td_y_m", "downrange_miss_m", "traj_rmse_m", "t_touchdown_s", "rcs_fuel_remaining_kg",
            "fuel_remaining_kg", "touchdown_speed_mps", "pitch_rmse_deg"):
    print(f"2. {col:22s} DGEC - DGE: {q(c[col] - d[col], 3)} | DGEC {q(c[col], 2)}")

# 3-4. hover tilt, drift and the wiggle about it, from the thinned traces (0 m and +1 m)
tr = {a: pd.read_csv(R / f"ei_{a}" / "traces.csv") for a in ("DGEC", "DGE")}
st = pd.read_csv(R / "ei_DGEC" / "dg_stats.csv").set_index("run_id").sort_index()
rows = []
for rid, g in tr["DGEC"].groupby("run_id"):
    g = g[g.landed == 0]
    h = tr["DGE"][(tr["DGE"].run_id == rid) & (tr["DGE"].landed == 0)]
    late, lated = g[g.t_s >= 440.0], h[h.t_s >= 440.0]
    med = late.vx_mps.median()
    rows.append(dict(run_id=rid, pitch_440=late.pitch_deg.median(), pitch_440_dge=lated.pitch_deg.median(),
                     vx_440=med, wiggle=(late.vx_mps - med).abs().max(),
                     wiggle_dge=(lated.vx_mps - lated.vx_mps.median()).abs().max(),
                     vxmax_440_dge=lated.vx_mps.abs().max()))
w = pd.DataFrame(rows).set_index("run_id").join(st)
print("\n3. hover tilt (median pitch from 440 s): DGEC", q(w.pitch_440), "deg | DGE", q(w.pitch_440_dge),
      "deg | trim Q at contact", q(w.trim_q_c_deg), "deg")
print("   pitch + trim Q at contact:", q(w.pitch_440 + w.trim_q_c_deg), "deg | pitch - trim Q:", q(w.pitch_440 - w.trim_q_c_deg), "deg")
cf_x = G * np.tan(np.radians(-w.trim_q_c_deg)) / K
cf_y = G * np.tan(np.radians(w.trim_r_c_deg)) / K
print("4. drift from 440 s: vx", q(w.vx_med_440), "| closed form at each run's contact trim", q(cf_x),
      "| vy", q(w.vy_med_440), "| closed form", q(cf_y))
print("   at contact: vx", q(w.vx_c), "vy", q(w.vy_c), "| vy at 380 s", q(w.vy_380), "| |vy| max from 380 s", q(w.vy_absmax_380))
print("   wiggle about the drift (max |vx - median| from 440 s): DGEC", q(w.wiggle, 4), "| DGE", q(w.wiggle_dge, 4),
      "| DGE max |vx| from 440 s", q(w.vxmax_440_dge, 4))

# 5. trim and gimbal
print("\n5. trim at start", q(st.trim_q_0_deg, 4), "/", q(st.trim_r_0_deg, 4), "| at 380 s", q(st.trim_q_380_deg, 4),
      "| at contact", q(st.trim_q_c_deg, 4), "/", q(st.trim_r_c_deg, 4))
print("   gimbal minus trim from 380 s: max", q(np.maximum(st.gq_off_max_380_deg, st.gr_off_max_380_deg)),
      "| Q rms", q(st.gq_off_rms_380_deg, 4), "| R rms", q(st.gr_off_rms_380_deg, 4))
print("   whole descent: max", q(st.g_off_max_all_deg), "| Q rms", q(st.gq_off_rms_all_deg, 4), "| |gimbal| max", q(st.g_max_all_deg))
dt = pd.read_csv(R / "ei_DGEC" / "dg_traces.csv")
dt["offq"] = dt.gimbal_q_deg - dt.trim_q_deg
dt["offr"] = dt.gimbal_r_deg - dt.trim_r_deg
for t0 in (425.0, 440.0):
    x = dt[dt.t_s >= t0].groupby("run_id")
    print(f"   from {t0:.0f} s: per-run mean Q offset {q(x.offq.mean(), 4)}, R {q(x.offr.mean(), 4)}; per-run max |offset| "
          f"{q(np.maximum(x.offq.apply(lambda s: s.abs().max()), x.offr.apply(lambda s: s.abs().max())), 3)}")

# 6. estimator, DGEC against DGE
es = {a: pd.read_csv(R / f"ei_{a}" / "est_stats.csv") for a in ("DGEC", "DGE")}
deg = 180.0 / math.pi
for col, scale, nd in (("wq_err_rms_380", 1.0, 4), ("wq_err_max_380", 1.0, 3), ("aq_err_rms_380", deg, 4),
                       ("aq_true_rms_380", deg, 4), ("ar_err_rms_380", deg, 4), ("aq_err_rms_all", deg, 4)):
    print(f"6. {col:16s} DGEC {np.median(es['DGEC'][col]) * scale:.{nd}f} | DGE {np.median(es['DGE'][col]) * scale:.{nd}f}")
for a in ("DGEC", "DGE"):
    e = es[a]
    print(f"   {a} Q+R trap corrections from 380 s: median {float(((e.traps_q_c - e.traps_q_380) + (e.traps_r_c - e.traps_r_380)).median())}"
          f" | whole descent P, Q, R medians {e.traps_p_c.median()}, {e.traps_q_c.median()}, {e.traps_r_c.median()}")
