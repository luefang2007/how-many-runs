"""Where the landing point moved (run in WSL, on the full traces of arms DGE and DGEC):
    python dgec_drift_wsl.py ~/elodin-work/how-many-runs
For every descent: DGEC minus DGE in x, y, vx, vy and altitude at fixed times and at contact (the last row before landed)."""
import csv, glob, os, sys
import numpy as np
W = sys.argv[1]
rows = {}
for arm in ("DGE", "DGEC"):
    for f in sorted(glob.glob(f"{W}/out/ei_{arm}/trace_run_*.csv")):
        rid = os.path.basename(f)[6:-4]
        t, x, y, vx, vy, alt = [], [], [], [], [], []
        for r in csv.DictReader(open(f)):
            if float(r["landed"]) > 0.5:
                break
            t.append(float(r["t_s"])); x.append(float(r["x_m"])); y.append(float(r["y_m"]))
            vx.append(float(r["vx_mps"])); vy.append(float(r["vy_mps"])); alt.append(float(r["altitude_m"]))
        rows.setdefault(rid, {})[arm] = {k: np.array(v) for k, v in zip(("t", "x", "y", "vx", "vy", "alt"), (t, x, y, vx, vy, alt))}
grid = [30, 60, 90, 120, 180, 240, 300, 360, 400, 440]
dx = {g: [] for g in grid}; dy = {g: [] for g in grid}; dvx = {g: [] for g in grid}; dvy = {g: [] for g in grid}
dalt = {g: [] for g in grid}
cx, cy = [], []
for rid, d in sorted(rows.items()):
    if "DGE" not in d or "DGEC" not in d:
        continue
    a, b = d["DGE"], d["DGEC"]
    for g in grid:
        i, j = np.searchsorted(a["t"], g), np.searchsorted(b["t"], g)
        if i < len(a["t"]) and j < len(b["t"]):
            dx[g].append(b["x"][j] - a["x"][i]); dy[g].append(b["y"][j] - a["y"][i])
            dvx[g].append(b["vx"][j] - a["vx"][i]); dvy[g].append(b["vy"][j] - a["vy"][i])
            dalt[g].append(b["alt"][j] - a["alt"][i])
    cx.append(b["x"][-1] - a["x"][-1]); cy.append(b["y"][-1] - a["y"][-1])
print("runs paired", len(cx))
for g in grid:
    print(f"t {g:3d} s: DGEC - DGE  x median {np.median(dx[g]):+8.2f} m  y {np.median(dy[g]):+7.2f} m  vx {np.median(dvx[g]):+7.3f}  vy {np.median(dvy[g]):+7.3f} m/s  alt {np.median(dalt[g]):+7.1f} m  (n {len(dx[g])})")
print(f"contact: x median {np.median(cx):+.2f} m (range {min(cx):+.1f} to {max(cx):+.1f}), y median {np.median(cy):+.2f} m (range {min(cy):+.1f} to {max(cy):+.1f})")
r7 = rows.get("run_0000007")
if r7:
    for arm in ("DGE", "DGEC"):
        a = r7[arm]
        pick = [np.searchsorted(a["t"], g) for g in grid]
        print(arm, "flight 7 alt", " ".join(f"{a['alt'][i]:.0f}" for i in pick if i < len(a["t"])), "| vx", " ".join(f"{a['vx'][i]:.2f}" for i in pick if i < len(a["t"])))
