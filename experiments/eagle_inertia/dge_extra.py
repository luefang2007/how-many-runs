"""Extra numbers for DGE_zh.md, after the flight (not part of the forecast).

    python -I dge_extra.py <how-many-runs root>

1. Tilt and |vx| after the 40 m switch, per arm (0 m bias, medians over the 48 descents of each flight's value), as
   dg_extra.py, with DGE added.
2. DGE's estimator against the truth by phase after 380 s (results/ei_DGE/dg_traces.csv, every 5th tick): OMEGAQ minus
   the true pitch rate and AOSQ minus the gimbal's true offset acceleration; medians over the 96 runs of each run's
   rms, and the largest |error| of any run.
3. Touchdown horizontal speed, DGE against DG, flight by flight (same descents, same bias).
4. Does the late wiggle grow? |vx| and tilt maxima in 425-440 s, 440-450 s and 450 s to contact, DG and DGE (both
   biases, medians over the 96 runs).
5. DGE's trap corrections from 380 s to contact by axis (results/ei_DGE/est_stats.csv).
RCS use by phase needs the full traces in WSL: late_rcs_wsl.py DGE.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
for arm in ("A", "W2.5", "D", "DG", "DGE"):
    tr = pd.read_csv(E / "results" / f"ei_{arm}" / "traces.csv").merge(plan, on="run_id")
    tr = tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)]
    rows = []
    for f, g in tr.groupby("meta.flight"):
        g = g.sort_values("t_s")
        b, c = g[g.t_s >= 425], g[g.t_s >= 440]
        rows.append((g.pitch_deg[(g.t_s >= 395) & (g.t_s < 425)].max(), b.pitch_deg.max(), b.pitch_deg.median(),
                     c.pitch_deg.max(), b.vx_mps.abs().max(), c.vx_mps.abs().max()))
    r = np.median(np.array(rows), axis=0)
    print(f"{arm:5s} tilt max 395-425 s {r[0]:5.2f} | after 425 s: max {r[1]:5.2f}, median {r[2]:5.3f} | after 440 s max "
          f"{r[3]:5.3f} deg | |vx| max after 425 s {r[4]:.3f}, after 440 s {r[5]:.4f} m/s")

dt = pd.read_csv(E / "results" / "ei_DGE" / "dg_traces.csv")
dt["ew"] = dt.est_wq_dps - dt.true_wq_dps
dt["ea"] = np.degrees(dt.est_aq - dt.true_aq)
dt["ta"] = np.degrees(dt.true_aq)
for lo, hi in ((380, 410), (410, 425), (425, 440), (440, 1e9)):
    s = dt[(dt.t_s >= lo) & (dt.t_s < hi)]
    g = s.groupby("run_id")
    w_rms = g.ew.apply(lambda x: math.sqrt((x * x).mean()))
    a_rms = g.ea.apply(lambda x: math.sqrt((x * x).mean()))
    t_rms = g.ta.apply(lambda x: math.sqrt((x * x).mean()))
    tw_rms = g.true_wq_dps.apply(lambda x: math.sqrt((x * x).mean()))
    name = f"{lo}-{hi:.0f} s" if hi < 1e9 else f"{lo} s-contact"
    print(f"DGE estimator {name:15s} OMEGAQ error rms {w_rms.median():.4f} deg/s (true pitch rate rms {tw_rms.median():.4f}), "
          f"max |error| any run {s.ew.abs().max():.3f} | AOSQ error rms {a_rms.median():.4f} deg/s2 "
          f"(true rms {t_rms.median():.4f}), max {s.ea.abs().max():.4f}")

res = {}
for arm in ("DG", "DGE"):
    df = pd.read_csv(E / "results" / f"ei_{arm}" / "results.csv").merge(plan, on="run_id")
    res[arm] = df.set_index(["meta.flight", "meta.altimeter_bias_m"]).horizontal_speed_mps.sort_index()
d = res["DGE"] - res["DG"]
print(f"touchdown |v_h| DGE - DG, flight by flight (96 pairs): median {d.median():+.4f}, range {d.min():+.4f} to "
      f"{d.max():+.4f} m/s; DGE higher in {(d > 0).sum()} of {len(d)}; DGE max {res['DGE'].max():.4f}, DG max "
      f"{res['DG'].max():.4f} m/s")

for arm in ("DG", "DGE"):
    tr = pd.read_csv(E / "results" / f"ei_{arm}" / "traces.csv")
    tr = tr[tr.landed == 0]
    out = []
    for rid, g in tr.groupby("run_id"):
        r = []
        for lo, hi in ((425, 440), (440, 450), (450, 1e9)):
            s_ = g[(g.t_s >= lo) & (g.t_s < hi)]
            r += [s_.vx_mps.abs().max(), s_.pitch_deg.abs().max()] if len(s_) else [np.nan, np.nan]
        out.append(r)
    m = np.nanmedian(np.array(out), axis=0)
    print(f"{arm:4s} |vx| max / tilt max, median over the 96 runs: 425-440 s %.4f m/s / %.3f deg | 440-450 s %.4f / %.3f "
          "| 450 s-contact %.4f / %.3f" % tuple(m))

es = pd.read_csv(E / "results" / "ei_DGE" / "est_stats.csv")
print("DGE trap corrections from 380 s to contact, median over the 96 runs: P %.1f, Q %.1f, R %.1f (Q+R %.1f)" % (
    (es.traps_p_c - es.traps_p_380).median(), (es.traps_q_c - es.traps_q_380).median(),
    (es.traps_r_c - es.traps_r_380).median(),
    ((es.traps_q_c - es.traps_q_380) + (es.traps_r_c - es.traps_r_380)).median()))
