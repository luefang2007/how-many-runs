"""Arm DGECT after it flew: what aiming the thrust changed, run by run against arms DGE and DGEC.

    python -I dgect_extra.py <how-many-runs root>

Computed after flying (not forecast): touchdown speed and the landing point paired by run with DGE and with DGEC, the
hover tilt, the drift and the late wiggle, the residual drift against g tan(gimbal - aim) / 0.25, the filtered angles
against the trim, the first two minutes (the start step), and the estimator.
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


t_, d, c = res("DGECT"), res("DGE"), res("DGEC")
print("runs", len(t_), "statuses", t_.status.value_counts().to_dict(), "| soft",
      int((t_.soft_landing.astype(str).str.lower() == "true").sum()), "| udp timeouts", int(t_.udp_timeouts.sum()))

# 1. touchdown horizontal speed, paired
for name, o in (("DGE", d), ("DGEC", c)):
    dh = t_.horizontal_speed_mps - o.horizontal_speed_mps
    print(f"1. touchdown horizontal speed: DGECT - {name} {q(dh, 4)}; DGECT lower in {int((dh < 0).sum())} of {len(dh)}")
print("   DGECT", q(t_.horizontal_speed_mps, 4), "| DGE", q(d.horizontal_speed_mps, 4), "| DGEC", q(c.horizontal_speed_mps, 4))
for b in (0.0, 1.0):
    m = t_["meta.altimeter_bias_m"] == b
    print(f"   {b:+.0f} m: DGECT median {t_.horizontal_speed_mps[m].median():.4f}, max {t_.horizontal_speed_mps[m].max():.4f}")

# 2. landing point and the rest, paired
print()
for col in ("td_x_m", "td_y_m", "downrange_miss_m", "traj_rmse_m", "t_touchdown_s", "rcs_fuel_remaining_kg",
            "fuel_remaining_kg", "touchdown_speed_mps", "pitch_rmse_deg"):
    print(f"2. {col:22s} DGECT - DGE: {q(t_[col] - d[col], 3)} | DGECT - DGEC: {q(t_[col] - c[col], 3)} | DGECT {q(t_[col], 2)}")
dx = t_.td_x_m - d.td_x_m
print(f"   td_x DGECT - DGE: IQR {dx.quantile(0.25):+.2f} to {dx.quantile(0.75):+.2f} m; |dx| <= 10 m in {int((dx.abs() <= 10).sum())}"
      f" of {len(dx)}; DGEC - DGE IQR {(c.td_x_m - d.td_x_m).quantile(0.25):+.2f} to {(c.td_x_m - d.td_x_m).quantile(0.75):+.2f} m")
for b in (0.0, 1.0):
    m = t_["meta.altimeter_bias_m"] == b
    print(f"   {b:+.0f} m: td_x DGECT - DGE median {dx[m].median():+.2f} m, td_y {(t_.td_y_m - d.td_y_m)[m].median():+.2f} m")

# 3-4. hover tilt, drift and the wiggle about it, from the thinned traces (0 m and +1 m)
tr = {a: pd.read_csv(R / f"ei_{a}" / "traces.csv") for a in ("DGECT", "DGEC", "DGE")}
st = pd.read_csv(R / "ei_DGECT" / "dg_stats.csv").set_index("run_id").sort_index()
rows = []
for rid, g in tr["DGECT"].groupby("run_id"):
    g = g[g.landed == 0]
    late = g[g.t_s >= 440.0]
    other = {}
    for a in ("DGEC", "DGE"):
        h = tr[a][(tr[a].run_id == rid) & (tr[a].landed == 0)]
        other[a] = h[h.t_s >= 440.0]
    med = late.vx_mps.median()
    rows.append(dict(run_id=rid, pitch_440=late.pitch_deg.median(), pitch_440_dgec=other["DGEC"].pitch_deg.median(),
                     pitch_440_dge=other["DGE"].pitch_deg.median(), vx_440=med, wiggle=(late.vx_mps - med).abs().max(),
                     wiggle_dge=(other["DGE"].vx_mps - other["DGE"].vx_mps.median()).abs().max(),
                     vxmax_440=late.vx_mps.abs().max(), vxmax_440_dge=other["DGE"].vx_mps.abs().max()))
w = pd.DataFrame(rows).set_index("run_id").join(st)
print("\n3. hover tilt (median pitch from 440 s): DGECT", q(w.pitch_440), "deg | DGEC", q(w.pitch_440_dgec), "deg | DGE",
      q(w.pitch_440_dge), "deg")
print("   DGECT - DGEC paired:", q(w.pitch_440 - w.pitch_440_dgec), "deg | pitch + trim Q at contact:",
      q(w.pitch_440 + w.trim_q_c_deg), "deg | pitch + aim Q at contact:", q(w.pitch_440 + w.aim_q_c_deg), "deg")
print("4. drift from 440 s: vx", q(w.vx_med_440, 4), "| vy", q(w.vy_med_440, 4), "| at contact vx", q(w.vx_c, 4), "vy",
      q(w.vy_c, 4))
cf = G * np.tan(np.radians(w.gq_minus_aim_mean_440_deg)) / K
cfy = G * np.tan(np.radians(-w.gr_minus_aim_mean_440_deg)) / K
print("   lean left from 440 s (gimbal - aim mean): Q", q(w.gq_minus_aim_mean_440_deg, 4), "deg, R",
      q(w.gr_minus_aim_mean_440_deg, 4), "deg | closed form g tan(lean) / 0.25: vx", q(-cf, 4), "vy", q(-cfy, 4))
print("   correlation over runs, flown vx from 440 s vs the closed form:", round(float(np.corrcoef(w.vx_med_440, -cf)[0, 1]), 3))
print("   wiggle about the drift (max |vx - median| from 440 s): DGECT", q(w.wiggle, 4), "| DGE", q(w.wiggle_dge, 4),
      "| max |vx| from 440 s DGECT", q(w.vxmax_440, 4), "DGE", q(w.vxmax_440_dge, 4))

# 5. the filter
print("\n5. aimed with (filtered gimbal) minus the trim: from 380 s max", q(st.aim_off_trim_max_380_deg, 4),
      "| whole descent max", q(st.aim_off_trim_max_all_deg, 4), "| Q rms", q(st.aim_q_off_trim_rms_all_deg, 4),
      "| rows without an aim", int(st.aim_nan_rows.sum()), "(max per run", int(st.aim_nan_rows.max()), ")")
print("   at contact: aim Q", q(st.aim_q_c_deg, 4), "| trim Q", q(st.trim_q_c_deg, 4), "| aim R", q(st.aim_r_c_deg, 4),
      "| trim R", q(st.trim_r_c_deg, 4))
print("   gimbal minus trim from 380 s: max", q(np.maximum(st.gq_off_max_380_deg, st.gr_off_max_380_deg)),
      "| Q rms", q(st.gq_off_rms_380_deg, 4), "| whole descent max", q(st.g_off_max_all_deg))

# 6. the first two minutes (DGECT only here; against DGE and DGEC in dgect_drift_*.txt)
ae = pd.read_csv(R / "ei_DGECT" / "aim_early.csv")
first = ae.groupby("run_id").first()
for t0 in (10.0, 30.0, 120.0):
    x = ae[ae.t_s <= t0].groupby("run_id")
    used = first.rcs_propellant_kg - x.rcs_propellant_kg.last()
    print(f"6. first {t0:.0f} s: RCS used {q(used, 3)} kg | max |aim Q - trim Q| {q(x[['aim_q_deg', 'trim_q_deg']].apply(lambda s: (s.aim_q_deg - s.trim_q_deg).abs().max()), 4)} deg")

# 7. estimator, against DGEC and DGE
es = {a: pd.read_csv(R / f"ei_{a}" / "est_stats.csv") for a in ("DGECT", "DGEC", "DGE")}
deg = 180.0 / math.pi
print()
for col, scale, nd in (("wq_err_rms_380", 1.0, 4), ("wq_err_max_380", 1.0, 3), ("aq_err_rms_380", deg, 4),
                       ("aq_true_rms_380", deg, 4), ("ar_err_rms_380", deg, 4), ("aq_err_rms_all", deg, 4)):
    print(f"7. {col:16s} " + " | ".join(f"{a} {np.median(es[a][col]) * scale:.{nd}f}" for a in ("DGECT", "DGEC", "DGE")))
for a in ("DGECT", "DGEC", "DGE"):
    e = es[a]
    print(f"   {a} Q+R trap corrections from 380 s: median {float(((e.traps_q_c - e.traps_q_380) + (e.traps_r_c - e.traps_r_380)).median())}"
          f" | whole descent P, Q, R medians {e.traps_p_c.median()}, {e.traps_q_c.median()}, {e.traps_r_c.median()}")
