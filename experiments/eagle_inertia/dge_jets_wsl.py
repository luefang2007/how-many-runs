"""Where are DGE's largest pitch-rate estimate errors? From the full traces in the WSL working copy (out/ei_DGE):
    python3 dge_jets_wsl.py     (in WSL; run_dge.sh keeps out/ei_DGE there)
Per run, the largest |OMEGAQ - true pitch rate| after 380 s, and whether jets fired (RCS propellant falling) within
0.25 s of it; and the largest error at times with no jet use within about 0.6 s."""
import csv, glob, os, statistics as st
hits, quiet_max, top = 0, [], []
files = sorted(glob.glob(os.path.expanduser("~/elodin-work/how-many-runs/out/ei_DGE/trace_*.csv")))
for f in files:
    rows = []
    for r in csv.DictReader(open(f)):
        t = float(r["t_s"])
        if float(r["landed"]) > 0.5:
            break
        if t >= 379.0:
            rows.append((t, float(r["est_wq_dps"]) - float(r["true_wq_dps"]), float(r["rcs_propellant_kg"])))
    best = max((x for x in rows if x[0] >= 380.0), key=lambda x: abs(x[1]))
    near = [x for x in rows if abs(x[0] - best[0]) <= 0.25]
    firing = (max(x[2] for x in near) - min(x[2] for x in near)) > 1e-9
    hits += firing
    top.append(abs(best[1]))
    # error away from any jet use (propellant flat within +-0.5 s)
    q = 0.0
    for i, x in enumerate(rows):
        if x[0] < 380.0:
            continue
        w = [y[2] for y in rows[max(0, i - 15):i + 16]]  # +-15 rows = +-0.625 s at 24 rows/s
        if max(w) - min(w) <= 1e-9:
            q = max(q, abs(x[1]))
    quiet_max.append(q)
print(f"{len(files)} runs: largest |OMEGAQ error| after 380 s median {st.median(top):.3f}, max {max(top):.3f} deg/s; "
      f"jets firing within 0.25 s of it in {hits} runs")
print(f"largest |OMEGAQ error| with no jet use within ~0.6 s: median {st.median(quiet_max):.3f}, max {max(quiet_max):.3f} deg/s")
