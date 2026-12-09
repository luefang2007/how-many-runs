"""Arm PR: the change proposed upstream (branch fix/apollo-lander-eagle-inertia, kept here as sim_pr.py).
Forecast the arm before it flies.

    python -I predict_pr.py <how-many-runs root>

The change. apollo-lander's sim.py gives the lander Eagle's moments of inertia per kilogram at lunar landing
(Apollo 11 Mission Report, Table A-I: 16,204, 13,667 and 12,582 slug-ft2 about LM Z, Y and X at 16,153.2 lb, i.e.
21,970, 18,530 and 17,059 kg m2 at 7,327 kg), times the mass, and keeps the gains. Arm A matched Eagle at the
nominal touchdown instead (7,374 kg in the sim), so this arm's inertia is A's times 7,374 / 7,327 = 1.0064 on every
axis, from start to touchdown: its loops are 0.3% slower and 0.3% less damped than A's.

1. The loop pair near touchdown, as in section 7 (s^3 + 2 zeta w s^2 + w^2 s + 0.25 w^2 = 0, pitch, w and zeta of
   the PD at the nominal touchdown inertia), for the shipped sim, arm A and this arm, at the default attitude_gain
   and across the stock spec's range (0.030 to 0.060).
2. The flights, as rules: this arm should fly as arm A did, flight by flight, and the stock spec's descents that
   fail as shipped should be the ones with a low attitude_gain (in the 30-run stock record, results/upstream_stock,
   the 7 failures are exactly the 7 lowest gains, 0.0305 to 0.0370; the lowest that landed is 0.0375).
"""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
OUT = E / "pr_prediction.json"
if OUT.exists():
    sys.exit(f"refusing to overwrite {OUT}")

I_EAGLE_PITCH, M_EAGLE = 18_530.0, 7_327.0
M_TD_NOMINAL = 7_374.0                       # the sim's nominal touchdown mass (arm A matched Eagle here)
I_PITCH_TD = {"shipped": 48_078.0, "A": I_EAGLE_PITCH, "PR": I_EAGLE_PITCH * M_TD_NOMINAL / M_EAGLE}


def pd_loop(i, gain):
    k, d = 5_500.0 * gain / 0.040, 21_000.0      # the sim's pitch gains; stiffness k / 2 per radian
    wn = np.sqrt(k / 2 / i)
    return wn, d / (2 * i * wn)


def pair(wn, z, speed_gain=0.25):
    roots = np.roots([1.0, 2 * z * wn, wn ** 2, speed_gain * wn ** 2])
    c = [r for r in roots if abs(r.imag) > 1e-9]
    if not c:
        return None
    s = c[0]
    period = 2 * np.pi / abs(s.imag)
    return {"period_s": round(float(period), 1), "each_peak_over_the_one_before": round(float(np.exp(s.real * period / 2)), 3)}


model = {}
for arm, i in I_PITCH_TD.items():
    model[arm] = {}
    for gain in (0.030, 0.0372, 0.040, 0.050, 0.060):
        wn, z = pd_loop(i, gain)
        model[arm][f"attitude_gain {gain}"] = {"omega_n": round(float(wn), 3), "zeta": round(float(z), 2), "pair": pair(wn, z)}

doc = {
    "written": datetime.now().astimezone().isoformat(timespec="seconds"),
    "arm": "PR",
    "method": __doc__,
    "model": model,
    "forecast": {
        "smoke": "plan_smoke_D.csv (descent 7 at 0 m and at +1 m): both land softly, with guidance exchanges.",
        "stock30": {
            "what": "the example's own campaign: spec.toml as shipped (30 LHS samples, seed 19690720), the PR tree",
            "soft": 30, "of": 30,
            "note": "the shipped sim lands 23 of the same 30 (results/upstream_stock)",
        },
        "stock300": {
            "what": "spec.toml with n_samples = 300 (same seed), the PR tree; then the shipped tree on the same plan",
            "PR": {"fail": 0, "max_touchdown_horizontal_speed_below_mps": 0.9},
            "shipped": {"fail_rule": "the samples with attitude_gain below 0.0372 fail and the rest land, give or take "
                                     "the samples within 0.0005 of 0.0372 (about 24% of a uniform 0.030-0.060)"},
        },
        "replay": {
            "what": "plan.csv: the 48 descents of replay at 0 m and +1 m (meta.altimeter_bias_m), traced",
            "fail": {"0 m": 0, "+1 m": 0},
            "per_flight": "touchdown horizontal speed within 0.03 m/s of arm A's twin in at least 94 of the 96",
            "median_touchdown_horizontal_speed_mps": {"0 m": "0.322 +- 0.02", "+1 m": "0.348 +- 0.02"},
            "change_from_the_1_m_paired_median_mps": "+0.027 +- 0.01",
            "swing": {"period_s": "34.5 +- 0.7", "each_peak_over_the_one_before": "0.40 +- 0.03"},
            "rcs_propellant_used_median_kg": "8.7 +- 0.3",
        },
        "sweep": {
            "what": "campaigns/altimeter/plan.csv: the same 48 descents at 21 errors from -8 to +8 m",
            "fail": 0, "of": 1008,
            "max_touchdown_horizontal_speed_mps": "0.77 +- 0.05 (arm A: 0.77, at +8 m)",
        },
    },
}
OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
digest = hashlib.sha256(OUT.read_bytes()).hexdigest()
(E / "pr_prediction.json.sha256").write_text(f"{digest}  pr_prediction.json\n", encoding="utf-8", newline="\n")
print(f"wrote {OUT.name} ({doc['written']}), sha256 {digest}")
for arm, rows in model.items():
    print(arm, json.dumps(rows["attitude_gain 0.04"]), json.dumps(rows["attitude_gain 0.03"]))
