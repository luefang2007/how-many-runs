"""Forecast the bandwidth arms before they fly.

    python -I predict_bandwidth.py <how-many-runs root> [--check]

Model (not fitted to any flight). Near the ground the guidance commands a downrange acceleration
a_cmd = clamp(HSPEED_GAIN * (target_v - v), +-0.8) - target_decel, HSPEED_GAIN = 0.25 /s
(apollo/controller/src/main.rs), with target_v = the reference speed above 40 m and 0 below it. The vehicle's
acceleration follows a_cmd through the pitch attitude loop, a second-order lag with
omega_n^2 = k / (2 I) and zeta = d / (2 sqrt(k I / 2)) (apollo/sim.py: torque = k * (quaternion vector part) - d * rate).
So the speed loop is s^3 + 2 zeta omega_n s^2 + omega_n^2 s + 0.25 omega_n^2 = 0; its complex pair is the swing.

1. Ring: period, damping and the ratio of successive extremes, from those roots.
2. Touchdown: the same loop integrated from 380 s on each descent, the reference speed from apollo/reference.py,
   the 40 m switch and the contact time from an error-free trace of the same descent. --check runs it on the two
   arms already flown (shipped loop on ei_base traces, A on ei_A traces) against what they flew; the forecast
   for the new arms uses the ei_A traces (Eagle's inertia).
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
CHECK = "--check" in sys.argv
E = ROOT / "experiments" / "eagle_inertia"
sys.path.insert(0, str(ROOT / "apollo"))
from reference import build_reference  # noqa: E402

REF = build_reference()
K, FB_MAX, TILT_ACC, SWITCH_M, CONTACT_M, DT, GUID_DT = 0.25, 0.8, 1.622 * np.tan(np.radians(30.0)), 40.0, 2.40, 1 / 120, 1 / 8
F_PITCH = 18530.0 / 48078.0
I_SHIP, K_SHIP, D_SHIP = 48078.0, 5500.0, 21000.0          # pitch, nominal touchdown, apollo/sim.py
WN_SHIP = np.sqrt(K_SHIP / 2 / I_SHIP); Z_SHIP = D_SHIP / (2 * np.sqrt(K_SHIP / 2 * I_SHIP))
ARMS = {  # name: (omega_n, zeta) of the pitch loop
    "ship": (WN_SHIP, Z_SHIP),
    "A": (np.sqrt(K_SHIP / 2 / (I_SHIP * F_PITCH)), D_SHIP / (2 * np.sqrt(K_SHIP / 2 * I_SHIP * F_PITCH))),
}
SCALES = [1.25, 1.611, 2.5, 4.2, 6.3]
for s in SCALES:
    ARMS[f"W{s:g}"] = (s * WN_SHIP, Z_SHIP)


def ring(wn, z):
    r = np.roots([1, 2 * z * wn, wn ** 2, K * wn ** 2])
    pair = [x for x in r if x.imag > 1e-9]
    if not pair:
        return {"period_s": None, "zeta": None, "ratio": None, "note": "no complex pair: the speed loop does not swing"}
    x = pair[0]
    return {"period_s": round(2 * np.pi / x.imag, 1), "zeta": round(-x.real / abs(x), 3),
            "ratio": round(float(np.exp(x.real * np.pi / x.imag)), 3)}


def fly(trace, wn, z, bias=0.0):
    """Integrate the reduced loop from the trace's first sample; contact where the trace was bias above contact."""
    t, alt, vx = trace.t_s.values, trace.altitude_m.values, trace.vx_mps.values
    t_c = float(np.interp(CONTACT_M + bias, alt[::-1], t[::-1]))           # contact time (altitude falls)
    t_sw = float(np.interp(SWITCH_M - bias, alt[::-1], t[::-1]))           # told altitude crosses 40 m
    v = vx[0]; a = (vx[min(8, len(vx) - 1)] - vx[0]) / (t[min(8, len(t) - 1)] - t[0]); ad = 0.0
    tt, a_cmd, next_g = t[0], 0.0, t[0]
    while tt < t_c:
        if tt >= next_g - 1e-12:                                            # guidance at 8 Hz, held between
            if tt < t_sw:
                tv, td = REF.horizontal_speed(tt), REF.horizontal_speed(tt) - REF.horizontal_speed(tt + 1.0)
            else:
                tv, td = 0.0, 0.0
            a_cmd = float(np.clip(K * (tv - v), -FB_MAX, FB_MAX)) - td
            a_cmd = float(np.clip(a_cmd, -TILT_ACC, TILT_ACC))
            next_g += GUID_DT
        add = wn * wn * (a_cmd - a) - 2 * z * wn * ad
        ad += add * DT; a += ad * DT; v += a * DT; tt += DT
    return abs(v), t_c


def traces(name):
    tr = pd.read_csv(E / "results" / name / "traces.csv")
    plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
    tr = tr.merge(plan, on="run_id")
    tr = tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)]
    return {int(f): g.sort_values("t_s") for f, g in tr.groupby("meta.flight")}


def flown(name):
    r = pd.read_csv(E / "results" / name / "results.csv").merge(
        pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]], on="run_id")
    return {(int(f), float(b)): float(h) for f, b, h in zip(r["meta.flight"], r["meta.altimeter_bias_m"], r.horizontal_speed_mps)}


if CHECK:
    for arm, src in (("ship", "ei_base"), ("A", "ei_A")):
        tr, fl = traces(src), flown(src)
        for bias in (0.0, 1.0):
            pred = np.array([fly(tr[f], *ARMS[arm], bias)[0] for f in range(48)])
            act = np.array([fl[(f, bias)] for f in range(48)])
            print(f"check {arm:4s} {bias:+.0f} m: model med {np.median(pred):.3f} flown med {np.median(act):.3f} "
                  f"rms {np.sqrt(np.mean((pred - act) ** 2)):.3f} max {np.abs(pred - act).max():.3f} | fail model {(pred > 1).sum()} flown {(act > 1).sum()}")
        print(f"ring {arm}: {ring(*ARMS[arm])}")
    sys.exit(0)

OUT = E / "bandwidth_prediction.json"
if OUT.exists():
    sys.exit(f"refusing to overwrite {OUT}")
trA = traces("ei_A")
arms = {}
for name in [f"W{s:g}" for s in SCALES]:
    wn, z = ARMS[name]
    per = {}
    for bias in (0.0, 1.0):
        speeds = np.array([fly(trA[f], wn, z, bias)[0] for f in range(48)])
        per[f"{bias:+.0f} m"] = {"fail": int((speeds > 1.0).sum()), "h_median": round(float(np.median(speeds)), 3),
                                 "h_max": round(float(speeds.max()), 3), "per_flight": [round(float(x), 4) for x in speeds]}
    arms[name] = {"omega_n": round(float(wn), 4), "zeta_attitude": round(float(z), 3), "ring": ring(wn, z), "touchdown": per}
doc = {
    "written": datetime.now().isoformat(timespec="seconds"),
    "arms": "APOLLO_INERTIA_VARIANT=W: Eagle's inertia (as A), the shipped loop's omega_n per axis times APOLLO_WN_SCALE, "
            "zeta unchanged (k x f x s^2, d x f x s); the plan of the first three arms (48 descents at 0 and +1 m)",
    "method": __doc__.strip(),
    "check_on_flown_arms": "see --check output saved beside this file (bandwidth_check.txt)",
    "weakest_points": [
        "The touchdown forecast integrates from 380 s on arm A's traces: a faster loop may arrive at 380 s in another state.",
        "Contact and the 40 m switch are taken from arm A's altitude traces; a faster loop may move the touchdown time.",
        "Saturation of the RCS torque (3,560 N m) is left out; the fastest arms may reach it in large attitude changes.",
        "Crossrange speed is left out (at most about 0.08 m/s at touchdown in earlier campaigns).",
    ],
    "arms_forecast": arms,
}
OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
for name, a in arms.items():
    print(name, "wn", a["omega_n"], "ring", a["ring"], "| 0 m fail", a["touchdown"]["+0 m"]["fail"], "h med", a["touchdown"]["+0 m"]["h_median"],
          "| +1 m fail", a["touchdown"]["+1 m"]["fail"], "h med", a["touchdown"]["+1 m"]["h_median"], "max", a["touchdown"]["+1 m"]["h_max"])
