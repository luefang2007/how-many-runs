"""Write figures/data_inertia.js for figures/inertia.html.

    python -I analysis/figure_data_inertia.py .

Reads, from the how-many-runs repository given as the first argument:
  results/certify/plan.csv, results.csv, summary.json   the 3,400 certified descents
  results/nominal/plan.csv, trace_8hz.csv               the nominal descent
and checks apollo/sim.py still holds the inertia the figure assumes. Eagle's two records are typed from the Apollo 11
Mission Report, Table A-I (weight in lb, moments of inertia in slug-ft2).
"""
import csv
import json
import re
import sys
from pathlib import Path

repo = Path(sys.argv[1])
out = repo / "figures" / "data_inertia.js"

# ---------------------------------------------------------------- the simulation's inertia (apollo/sim.py)
sim = (repo / "apollo" / "sim.py").read_text(encoding="utf-8")
m = re.search(r"base_inertia_diag = jnp\.array\(\[([\d_.]+), ([\d_.]+), ([\d_.]+)\]", sim)
assert m, "base_inertia_diag not found in apollo/sim.py"
roll, pitch, yaw = (float(x.replace("_", "")) for x in m.groups())
assert (roll, pitch, yaw) == (78000.0, 72000.0, 45000.0), (roll, pitch, yaw)
assert "inertia_scale = mass / total_mass" in sim, "the inertia no longer scales with mass / lock-on mass"
assert "total_mass = dry_mass + propellant + rcs_propellant" in sim
assert "mass = dry_mass + next_prop + next_rcs_prop" in sim

# ---------------------------------------------------------------- the 3,400 certified descents
summary = json.loads((repo / "results/certify/summary.json").read_text(encoding="utf-8"))
with open(repo / "results/certify/plan.csv", newline="", encoding="utf-8") as f:
    plan = {r["run_id"]: r for r in csv.DictReader(f)}
with open(repo / "results/certify/results.csv", newline="", encoding="utf-8") as f:
    results = list(csv.DictReader(f))
assert len(plan) == len(results) == summary["total_runs"] == 3400, (len(plan), len(results), summary["total_runs"])
ok = sum(r["status"] == "ok" for r in results)
landed = sum(r["landed"].lower() == "true" for r in results)
soft = sum(r["soft_landing"].lower() == "true" for r in results)
assert ok == landed == soft == 3400, (ok, landed, soft)

runs = []
for r in sorted(results, key=lambda r: r["run_id"]):
    p = plan[r["run_id"]]
    row = [float(p["param.dry_mass_kg"]), float(p["param.propellant_kg"]), float(p["param.rcs_propellant_kg"]),
           float(r["fuel_remaining_kg"]), float(r["rcs_fuel_remaining_kg"])]
    assert all(x >= 0 for x in row) and row[3] <= row[1] and row[4] <= row[2], (r["run_id"], row)
    runs.append([round(x, 3) for x in row])

# ---------------------------------------------------------------- the nominal descent, 1 Hz, lock-on to touchdown
with open(repo / "results/nominal/plan.csv", newline="", encoding="utf-8") as f:
    nplan = list(csv.DictReader(f))
assert len(nplan) == 1
dry, prop, rcs = (float(nplan[0][k]) for k in ("param.dry_mass_kg", "param.propellant_kg", "param.rcs_propellant_kg"))
trace = [[0.0, prop, rcs]]                                 # lock-on, from the plan: the trace's first row is 1/24 s in
next_t = 1.0
with open(repo / "results/nominal/trace_8hz.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    t, landed_now = float(r["t_s"]), float(r["landed"]) > 0.5
    if t >= next_t or landed_now:
        trace.append([round(t, 3), float(r["propellant_kg"]), float(r["rcs_propellant_kg"])])
        next_t = t + 1.0
    if landed_now:
        break
assert float(rows[-1]["propellant_kg"]) == trace[-1][1] and float(rows[-1]["rcs_propellant_kg"]) == trace[-1][2], \
    "propellant changed after touchdown"

# ---------------------------------------------------------------- Eagle: Apollo 11 Mission Report, Table A-I
eagle = {
    "lb": 0.45359237, "slugft2": 1.3558179483,
    "doi": {"lb": 33401.6, "Ixx": 23480, "Iyy": 25978, "Izz": 25871},
    "landing": {"lb": 16153.2, "Ixx": 12582, "Iyy": 13667, "Izz": 16204},
}

data = {
    "stated": {"runs": summary["total_runs"], "passed": summary["passed"]},
    "checked": {"ok": ok, "landed": landed, "soft": soft},
    "base": {"roll": roll, "pitch": pitch, "yaw": yaw},
    "runs": runs,
    "nominal": {"dry": dry, "prop": prop, "rcs": rcs, "trace": trace},
    "eagle": eagle,
}
head = ("// results/certify/plan.csv, results.csv, summary.json (3,400 certified descents); results/nominal/plan.csv,\n"
        "// trace_8hz.csv (the nominal descent, 1 Hz until the first landed sample); apollo/sim.py (inertia at lock-on mass,\n"
        "// times mass / lock-on mass); Apollo 11 Mission Report, Table A-I (Eagle: lb, slug-ft2; LM Y = pitch, Z = roll,\n"
        "// X = yaw). runs: [dry kg, DPS propellant at lock-on, RCS propellant at lock-on, DPS left, RCS left].\n"
        "// nominal.trace: [t s, DPS propellant kg, RCS propellant kg]. Written by data_inertia.py.\n")
out.write_text(head + "const INERTIA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")

# a printout to compare with the page
m0 = [r[0] + r[1] + r[2] for r in runs]
mt = [r[0] + r[3] + r[4] for r in runs]
mE, iE = eagle["landing"]["lb"] * eagle["lb"], eagle["landing"]["Iyy"] * eagle["slugft2"]
ip = [pitch * b / a for a, b in zip(m0, mt)]
print(f"wrote {out} ({out.stat().st_size:,} bytes): {len(runs)} runs, nominal trace {len(trace)} samples to t = {trace[-1][0]} s")
print(f"m0 {min(m0):,.1f}-{max(m0):,.1f} kg; m_td {min(mt):,.1f}-{max(mt):,.1f} kg ({min(mt) / mE:.4f}-{max(mt) / mE:.4f} x Eagle {mE:,.1f})")
print(f"pitch at touchdown {min(ip):,.0f}-{max(ip):,.0f} kg m2 ({min(ip) / iE:.4f}-{max(ip) / iE:.4f} x Eagle {iE:,.1f})")
print(f"nominal m0 {dry + prop + rcs:,.1f}, m_td {dry + trace[-1][1] + trace[-1][2]:,.2f}")
