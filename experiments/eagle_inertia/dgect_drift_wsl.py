"""Where the landing point moved, and the lean left in the thrust (run in WSL, on the full traces):
    python dgect_drift_wsl.py ~/elodin-work/how-many-runs BASE ARM      (e.g. DGE DGECT, or DGEC DGECT)
For every descent: ARM minus BASE in x, y, vx, vy, altitude, pitch and RCS propellant used, at fixed times and at contact
(the last row before landed). Then, per arm and phase, the median over runs of the mean thrust lean the guidance did not
cancel: the gimbal angle (Q, R) minus the angle it aimed with (aim_q_deg, aim_r_deg; 0 for arms that do not aim)."""
import csv, glob, os, sys
import numpy as np
W, BASE, ARM = sys.argv[1], sys.argv[2], sys.argv[3]
KEYS = ("t", "x", "y", "vx", "vy", "alt", "pitch", "rcs", "lq", "lr")
rows = {}
for arm in (BASE, ARM):
    for f in sorted(glob.glob(f"{W}/out/ei_{arm}/trace_run_*.csv")):
        rid = os.path.basename(f)[6:-4]
        v = {k: [] for k in KEYS}
        for r in csv.DictReader(open(f)):
            if float(r["landed"]) > 0.5:
                break
            aq = float(r["aim_q_deg"]) if "aim_q_deg" in r else 0.0
            ar = float(r["aim_r_deg"]) if "aim_r_deg" in r else 0.0
            for k, c in (("t", "t_s"), ("x", "x_m"), ("y", "y_m"), ("vx", "vx_mps"), ("vy", "vy_mps"),
                         ("alt", "altitude_m"), ("pitch", "pitch_deg"), ("rcs", "rcs_propellant_kg")):
                v[k].append(float(r[c]))
            v["lq"].append(float(r["gimbal_q_deg"]) - aq if "gimbal_q_deg" in r else float("nan"))
            v["lr"].append(float(r["gimbal_r_deg"]) - ar if "gimbal_r_deg" in r else float("nan"))
        rows.setdefault(rid, {})[arm] = {k: np.array(x) for k, x in v.items()}
grid = [10, 30, 60, 90, 120, 180, 240, 300, 360, 400, 440]
d = {k: {g: [] for g in grid} for k in ("x", "y", "vx", "vy", "alt", "pitch", "rcs")}
cx, cy, crcs = [], [], []
for rid, r in sorted(rows.items()):
    if BASE not in r or ARM not in r:
        continue
    a, b = r[BASE], r[ARM]
    for g in grid:
        i, j = np.searchsorted(a["t"], g), np.searchsorted(b["t"], g)
        if i < len(a["t"]) and j < len(b["t"]):
            for k in ("x", "y", "vx", "vy", "alt", "pitch"):
                d[k][g].append(b[k][j] - a[k][i])
            d["rcs"][g].append((b["rcs"][0] - b["rcs"][j]) - (a["rcs"][0] - a["rcs"][i]))
    cx.append(b["x"][-1] - a["x"][-1]); cy.append(b["y"][-1] - a["y"][-1])
    crcs.append((b["rcs"][0] - b["rcs"][-1]) - (a["rcs"][0] - a["rcs"][-1]))
print(f"runs paired {len(cx)} ({ARM} - {BASE}; rcs = propellant used since the start)")
for g in grid:
    print(f"t {g:3d} s: x {np.median(d['x'][g]):+8.2f} m  y {np.median(d['y'][g]):+7.2f} m  vx {np.median(d['vx'][g]):+7.3f}"
          f"  vy {np.median(d['vy'][g]):+7.3f} m/s  alt {np.median(d['alt'][g]):+7.1f} m  pitch {np.median(d['pitch'][g]):+6.2f} deg"
          f"  rcs {np.median(d['rcs'][g]):+6.2f} kg  (n {len(d['x'][g])})")
print(f"contact: x median {np.median(cx):+.2f} m (range {min(cx):+.1f} to {max(cx):+.1f}; IQR {np.percentile(cx, 25):+.1f} to "
      f"{np.percentile(cx, 75):+.1f}), y median {np.median(cy):+.2f} m (range {min(cy):+.1f} to {max(cy):+.1f}); rcs used "
      f"{np.median(crcs):+.2f} kg")
phases = [(0, 10), (10, 60), (60, 120), (120, 300), (300, 400), (400, 440), (440, 470)]
for arm in (BASE, ARM):
    out = []
    for lo, hi in phases:
        mq, mr = [], []
        for rid, r in rows.items():
            if arm not in r:
                continue
            a = r[arm]
            m = (a["t"] >= lo) & (a["t"] < hi) & ~np.isnan(a["lq"])
            if m.sum() > 2:
                mq.append(float(np.mean(a["lq"][m]))); mr.append(float(np.mean(a["lr"][m])))
        if mq:
            out.append(f"{lo}-{hi} s Q {np.median(mq):+.3f} R {np.median(mr):+.3f}")
    print(f"{arm} lean not cancelled (gimbal - aim, deg; median over runs of the phase mean): " + " | ".join(out))
