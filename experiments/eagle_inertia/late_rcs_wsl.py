"""RCS propellant used by phase after 380 s, from the full traces in the WSL working copy (out/ei_<arm>).

    python -I late_rcs_wsl.py <arm>     (in WSL; run_dg.sh keeps out/ei_DG there)
"""
import csv, glob, os, statistics as st, sys
arm = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.expanduser(f"~/elodin-work/how-many-runs/out/ei_{arm}/trace_*.csv"))):
    marks = {380.0: None, 410.0: None, 425.0: None, 440.0: None}
    rc = None
    last = None
    for row in csv.DictReader(open(f)):
        t = float(row["t_s"])
        if float(row["landed"]) > 0.5:
            rc = float(row["rcs_propellant_kg"]); break
        for m in marks:
            if marks[m] is None and t >= m:
                marks[m] = float(row["rcs_propellant_kg"])
    rows.append((marks[380.0] - marks[410.0], marks[410.0] - marks[425.0], marks[425.0] - marks[440.0], marks[440.0] - rc,
                 marks[425.0] - rc))
print(arm, len(rows), "runs; RCS kg used, median (max) over runs: 380-410 s %.2f (%.2f) | 410-425 s %.2f (%.2f) | 425-440 s %.3f (%.3f) | 440 s-contact %.3f (%.3f)" % tuple(
    x for k in range(4) for x in (st.median(r[k] for r in rows), max(r[k] for r in rows))))
after = [r[4] for r in rows]
print(arm, "after 425 s to contact: max %.4f kg per run; runs with any RCS use %d of %d" % (max(after), sum(x > 1e-9 for x in after), len(after)))
