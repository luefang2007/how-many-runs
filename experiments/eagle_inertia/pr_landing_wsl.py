"""Arm PR against the shipped sim (ei_base) on the 48 replay descents at 0 m: where the landing point moves.

    python pr_landing_wsl.py        (in the working copy's venv; pr_landing_wsl_out.txt is what it printed)

Reads the full traces in the working copy (out/ei_PR/trace_*.csv, out/ei_base/trace_*.csv, 24 rows a second), which
are not published, and prints the median paired difference (PR - shipped) in downrange position x, downrange velocity
and pitch at fixed times and at contact (the last row before landed).
"""
import csv
import os
import statistics

W = os.path.expanduser(os.environ.get("W", "~/elodin-work/how-many-runs"))
plan = list(csv.DictReader(open(f"{W}/campaigns/eagle_inertia/plan.csv")))
ids = [r["run_id"] for r in plan if float(r["meta.altimeter_bias_m"]) == 0.0]
marks = [30, 60, 90, 120, 200, 300, 380, 420]


def load(arm, rid):
    rows = list(csv.DictReader(open(f"{W}/out/ei_{arm}/trace_{rid}.csv")))
    out = {}
    for m in marks:
        r = min(rows, key=lambda r: abs(float(r["t_s"]) - m))
        out[m] = (float(r["x_m"]), float(r["vx_mps"]), float(r["pitch_deg"]))
    last = [r for r in rows if float(r["landed"]) < 0.5][-1]
    out["contact"] = (float(last["x_m"]), float(last["vx_mps"]), float(last["pitch_deg"]))
    return out


d = {k: ([], [], []) for k in marks + ["contact"]}
for rid in ids:
    a, b = load("PR", rid), load("base", rid)
    for k in d:
        for i in range(3):
            d[k][i].append(a[k][i] - b[k][i])
print(f"{len(ids)} descents at 0 m, PR - shipped (median, x interquartile range)")
for k, (dx, dv, dp) in d.items():
    q = statistics.quantiles(dx, n=4)
    print(f"t = {k}: x {statistics.median(dx):+.1f} m ({q[0]:+.1f} to {q[2]:+.1f}), "
          f"vx {statistics.median(dv):+.3f} m/s, pitch {statistics.median(dp):+.2f} deg")
