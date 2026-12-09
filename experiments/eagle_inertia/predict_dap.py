"""The Luminary 099 DAP arm: measure its equivalent attitude bandwidth, then forecast the arm before it flies.

    python -I predict_dap.py <how-many-runs root> [--check] [--db DEG]

Plant (nothing fitted to a flight): Eagle at touchdown (Apollo 11 Mission Report Table A-I: 16,153.2 lb; LM Y = pitch
13,667 slug ft^2, LM Z = roll 16,204 slug ft^2), pitch and roll as rigid-body axes, the horizontal acceleration
g tan(pitch). Attitude control: lm_dap.py, the RCS jet law of Luminary 099 for powered descent with the trim gimbal
off (TJETLAW with 1/ACCS and 1/ACCONT at this mass, deadband POWERDB 1.0 deg, AOS 0), on the U and V axes every
100 ms, with the AGC's jet timing (RATELOOP, skip after a timed firing, 150 ms and 13.75 ms rules, T6 turn-offs).
+U jets turn +Q and +R, +V jets -Q and +R; per jet, Luminary's own accelerations at this mass (1JACCQ, 1JACCR) times
Eagle's inertias. Rates are the true body rates.
Guidance (apollo/controller/src/main.rs), every 125 ms as in the campaigns: a_cmd = clamp(0.25 (target_v - v), +-0.8)
- target_decel, target_v the reference speed above 40 m (told altitude) and 0 below, attitude atan(a_cmd / g) within
30 deg. 120 Hz steps; within a step the jet torque is applied for the fraction of the step the jet is on.

1. Bandwidth. Sinusoidal pitch commands, sent every 125 ms like the guidance's, at 1, 2, 3, 5 and 10 deg; the first
   harmonic of the response gives gain and phase. omega_90, the frequency where the phase reaches -90 deg, is the
   equivalent natural frequency: for the second-order loops flown so far it equals omega_n (dap_check.txt). An
   on/off law has no single bandwidth; the 3 deg value is the one compared with the flown arms (their omega_90 at
   3 deg in dap_check.txt). A pure pitch error projects onto U and V with |COEFFQ| = 0.637, so the 1.0 deg U,V
   deadband is 1.57 deg in pitch.
2. Touchdown and swing. The guidance loop above integrated from 380 s on each of the 48 descents (as in
   predict_bandwidth.py), starting from the traces of the flown arm whose omega_n is nearest omega_90 (state at
   380 s, the 40 m switch, contact).
--check runs part 2 with the simulator's PD law on the flown arms (A and the W arms) against what they flew.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
CHECK = "--check" in sys.argv
DB_DEG = float(sys.argv[sys.argv.index("--db") + 1]) if "--db" in sys.argv else 1.0
E = ROOT / "experiments" / "eagle_inertia"
sys.path.insert(0, str(ROOT / "apollo"))
sys.path.insert(0, str(E))
from reference import build_reference  # noqa: E402

REF = build_reference()
G = 1.622
K, FB_MAX, SWITCH_M, CONTACT_M = 0.25, 0.8, 40.0, 2.40
TILT_MAX = np.radians(30.0)
DT, GUID_TICKS, DAP_TICKS = 1.0 / 120.0, 15, 12
F_JET = 445.0
LB, SLUGFT2 = 0.45359237, 1.3558179483
M_TD = 16153.2 * LB
I_Q, I_R = 13_667 * SLUGFT2, 16_204 * SLUGFT2          # pitch (LM Y), roll (LM Z) at touchdown
TORQUE_CAP = 4.0 * 445.0 * 2.0                          # the simulator's PD clip, N m
F_PITCH = 18530.0 / 48078.0
WN_SHIP = np.sqrt(5500.0 / 2 / 48078.0)
Z_SHIP = 21000.0 / (2 * np.sqrt(5500.0 / 2 * 48078.0))
FLOWN = {"A": (WN_SHIP / np.sqrt(F_PITCH), Z_SHIP / np.sqrt(F_PITCH))}
for s in (1.25, 1.611, 2.5, 4.2, 6.3):
    FLOWN[f"W{s:g}"] = (s * WN_SHIP, Z_SHIP)


# ------------------------------------------------------------------------------------------------ attitude laws
class PDLaw:
    """apollo/sim.py: torque = k sin(err/2) - d rate, clipped; k, d set for (omega_n, zeta) on Eagle's pitch inertia."""

    name = "PD"

    def __init__(self, wn, z):
        self.k = 2 * I_Q * wn * wn                      # k sin(x/2) ~ (k/2) x, so omega_n^2 = k / (2 I)
        self.d = 2 * z * wn * I_Q
        self.kr = 2 * I_R * wn * wn
        self.dr = 2 * z * wn * I_R

    def reset(self):
        pass

    def step(self, tick, e_q, e_r, w_q, w_r):
        tq = np.clip(-self.k * np.sin(e_q / 2) - self.d * w_q, -TORQUE_CAP, TORQUE_CAP)
        tr = np.clip(-self.kr * np.sin(e_r / 2) - self.dr * w_r, -TORQUE_CAP, TORQUE_CAP)
        return tq, tr


class DapLaw:
    """Luminary 099 RCS law on the U and V axes: lm_dap.AxisJetTimer (TJETLAW every 100 ms with RATELOOP, the skip
    after a timed firing, the 150 ms and 13.75 ms rules) and JetState (T6 turn-offs inside a tick). The simulator
    runs lm_dap.axis_tick_xp, which test_lm_dap.py section 6 shows gives the same trajectories to 1e-13 rad.
    +U jets turn +Q and +R, +V jets -Q and +R (ROTORQUE, KALMAN_FILTER.agc:84-93); a jet's Q and R torques are
    Luminary's per-jet accelerations at this mass times Eagle's inertias, so ROT-TOUV decouples U and V as in the AGC."""

    name = "DAP"

    def __init__(self, mass=M_TD, db_deg=1.0):
        import lm_dap

        self.lm = lm_dap
        self.prm = lm_dap.accont(mass, np.radians(db_deg))
        self.acc = self.prm.accels
        self.coeffq, self.coeffr = self.acc.coeffq, self.acc.coeffr
        self.tq_jet = self.acc.q * I_Q                  # N m about Q per U or V jet
        self.tr_jet = self.acc.r * I_R                  # N m about R per U or V jet
        self.reset()

    def reset(self):
        self.tm = {ch: self.lm.AxisJetTimer(ch, self.prm) for ch in ("U", "V")}
        self.js = {ch: self.lm.JetState() for ch in ("U", "V")}
        self.jet_seconds = 0.0

    def step(self, tick, e_q, e_r, w_q, w_r):
        t0 = tick * DT
        if tick % DAP_TICKS == 0:
            eu, ev = self.lm.rot_to_uv(e_q, e_r, self.coeffq, self.coeffr)
            wu, wv = self.lm.rot_to_uv(w_q, w_r, self.coeffq, self.coeffr)
            for ch, e, ed in (("V", ev, wv), ("U", eu, wu)):      # V first, then U (QR:517-539)
                self.js[ch].apply(self.tm[ch].step(e, ed), t0)
        n = {ch: sum((b - a) * u for a, b, u in self.js[ch].segments(t0, t0 + DT)) / DT for ch in ("U", "V")}
        self.jet_seconds += (abs(n["U"]) + abs(n["V"])) * DT
        return (n["U"] - n["V"]) * self.tq_jet, (n["U"] + n["V"]) * self.tr_jet


# ------------------------------------------------------------------------------------------------ plant
def run_attitude(law, cmd_fn, t_end, theta0=0.0):
    """Pitch command from cmd_fn(t), refreshed every 125 ms; returns t, pitch, roll arrays."""
    law.reset()
    n = int(round(t_end / DT))
    tq_, tr_ = theta0, 0.0
    wq = wr = 0.0
    cmd = 0.0
    T = np.empty(n)
    P = np.empty(n)
    R = np.empty(n)
    for i in range(n):
        t = i * DT
        if i % GUID_TICKS == 0:
            cmd = cmd_fn(t)
        aq, ar = law.step(i, tq_ - cmd, tr_, wq, wr)
        wq += aq / I_Q * DT
        wr += ar / I_R * DT
        tq_ += wq * DT
        tr_ += wr * DT
        T[i], P[i], R[i] = t, tq_, tr_
    return T, P, R


def harmonic(T, Y, w, t0):
    m = T >= t0
    A = np.column_stack([np.sin(w * T[m]), np.cos(w * T[m]), np.ones(m.sum())])
    a, b, _ = np.linalg.lstsq(A, Y[m], rcond=None)[0]
    return np.hypot(a, b), np.arctan2(b, a)


def bandwidth(law, amp_deg, freqs):
    amp = np.radians(amp_deg)
    rows = []
    for w in freqs:
        period = 2 * np.pi / w
        t_end = max(5 * period, 40.0)
        T, P, _ = run_attitude(law, lambda t: amp * np.sin(w * t), t_end)
        g, ph = harmonic(T, P, w, t_end - 3 * period if 3 * period < t_end - 10 else 10.0)
        rows.append((w, g / amp, np.degrees(ph)))
    rows = np.array(rows)
    ph = np.unwrap(np.radians(rows[:, 2]))
    ph = np.degrees(ph)
    w90 = None
    for i in range(len(rows) - 1):
        if ph[i] > -90 >= ph[i + 1]:
            w90 = float(np.exp(np.interp(-90, [ph[i + 1], ph[i]], [np.log(rows[i + 1, 0]), np.log(rows[i, 0])])))
            break
    return rows, w90


def step_response(law, amp_deg, t_end=40.0):
    amp = np.radians(amp_deg)
    T, P, _ = run_attitude(law, lambda t: amp, t_end)
    def first(x):
        idx = np.where(P >= x * amp)[0]
        return float(T[idx[0]]) if len(idx) else None
    t10, t90 = first(0.1), first(0.9)
    out = {"amp_deg": amp_deg, "t10_s": t10, "t90_s": t90,
           "overshoot_deg": round(float(np.degrees(P.max() - amp)), 2),
           "final_err_deg": round(float(np.degrees(P[-1] - amp)), 2)}
    if t10 is not None and t90 is not None:
        out["rise_s"] = round(t90 - t10, 2)
    return out


# ------------------------------------------------------------------------------------------------ speed loop
def fly(trace, law, bias=0.0, record=False):
    """Guidance loop from the trace's first sample; contact where the trace was bias above contact."""
    t, alt, vx = trace.t_s.values, trace.altitude_m.values, trace.vx_mps.values
    t_c = float(np.interp(CONTACT_M + bias, alt[::-1], t[::-1]))
    t_sw = float(np.interp(SWITCH_M - bias, alt[::-1], t[::-1]))
    v = vx[0]
    a0 = (vx[min(8, len(vx) - 1)] - vx[0]) / (t[min(8, len(t) - 1)] - t[0])
    th, wq, rr, wr = np.arctan(a0 / G), 0.0, 0.0, 0.0
    law.reset()
    cmd = th
    i = 0
    tt = t[0]
    rec_t, rec_v = [], []
    while tt < t_c:
        if i % GUID_TICKS == 0:
            if tt < t_sw:
                tv, td = REF.horizontal_speed(tt), REF.horizontal_speed(tt) - REF.horizontal_speed(tt + 1.0)
            else:
                tv, td = 0.0, 0.0
            a_cmd = float(np.clip(K * (tv - v), -FB_MAX, FB_MAX)) - td
            cmd = float(np.clip(np.arctan(a_cmd / G), -TILT_MAX, TILT_MAX))
        aq, ar = law.step(i, th - cmd, rr, wq, wr)
        wq += aq / I_Q * DT
        wr += ar / I_R * DT
        th += wq * DT
        rr += wr * DT
        v += G * np.tan(th) * DT
        tt += DT
        i += 1
        if record and i % 5 == 0:
            rec_t.append(tt)
            rec_v.append(v)
    return abs(v), (np.array(rec_t), np.array(rec_v))


def ring_from(series, t0=410.0):
    sp, ra = [], []
    for t, vx in series:
        m = t >= t0
        t, vx = t[m], vx[m]
        idx = np.where(np.diff(np.sign(vx)) != 0)[0]
        cuts = [0] + list(idx + 1) + [len(vx)]
        ext = []
        for i in range(len(cuts) - 1):
            if cuts[i + 1] - cuts[i] < 3:
                continue
            j = int(np.argmax(np.abs(vx[cuts[i]:cuts[i + 1]]))) + cuts[i]
            ext.append((float(t[j]), float(vx[j])))
        e = ext[1:]
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            sp.append(t2 - t1)
            ra.append(abs(v2) / abs(v1))
    if not ra:
        return {"pairs": 0}
    lr = -np.log(np.median(ra))
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3),
            "zeta": round(float(lr / np.sqrt(np.pi ** 2 + lr ** 2)), 3)}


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


def arm_forecast(law, tr):
    out, series = {}, []
    for bias in (0.0, 1.0):
        speeds, jets = [], []
        for f in range(48):
            h, s = fly(tr[f], law, bias, record=(bias == 0.0))
            speeds.append(h)
            jets.append(getattr(law, "jet_seconds", 0.0))
            if bias == 0.0:
                series.append(s)
        speeds = np.array(speeds)
        out[f"{bias:+.0f} m"] = {"fail": int((speeds > 1.0).sum()), "h_median": round(float(np.median(speeds)), 3),
                                 "h_max": round(float(speeds.max()), 3), "per_flight": [round(float(x), 4) for x in speeds]}
        if hasattr(law, "jet_seconds"):
            # U,V jet-seconds from the trace's first sample (380 s) to contact; 445 N at Isp 290 s
            kg = np.array(jets) * F_JET / (290.0 * 9.80665)
            out[f"{bias:+.0f} m"]["rcs_kg_from_380s_median"] = round(float(np.median(kg)), 2)
    d = np.array(out["+1 m"]["per_flight"]) - np.array(out["+0 m"]["per_flight"])
    out["dh_median"] = round(float(np.median(d)), 3)
    out["ring"] = ring_from(series)
    return out


if CHECK:
    for name, (wn, z) in FLOWN.items():
        law = PDLaw(wn, z)
        tr, fl = traces(f"ei_{name}"), flown(f"ei_{name}")
        fc = arm_forecast(law, tr)
        for b in ("+0 m", "+1 m"):
            pred = np.array(fc[b]["per_flight"])
            act = np.array([fl[(f, float(b[:2]))] for f in range(48)])
            print(f"check {name:7s} {b}: model med {np.median(pred):.3f} flown med {np.median(act):.3f} "
                  f"rms {np.sqrt(np.mean((pred - act) ** 2)):.3f} | fail model {(pred > 1).sum()} flown {(act > 1).sum()}")
        print(f"check {name:7s} ring model {fc['ring']} | dh model {fc['dh_median']}")
        rows, w90 = bandwidth(law, 3.0, np.geomspace(0.05, 4.0, 24))
        print(f"check {name:7s} omega_n {wn:.4f} omega_90 at 3 deg {w90}")
    sys.exit(0)

OUT = E / "dap_prediction.json"
if OUT.exists():
    sys.exit(f"refusing to overwrite {OUT}")
law = DapLaw(M_TD, DB_DEG)
freqs = np.geomspace(0.05, 8.0, 28)
bw = {}
for amp in (1.0, 2.0, 3.0, 5.0, 10.0):
    rows, w90 = bandwidth(law, amp, freqs)
    bw[f"{amp:g} deg"] = {"omega_90": None if w90 is None else round(w90, 3),
                          "table": [[round(float(w), 4), round(float(g), 3), round(float(p), 1)] for w, g, p in rows]}
    print(f"DAP bandwidth {amp:g} deg: omega_90 {w90}  gain at 0.05 / 0.5 / 2 rad/s "
          f"{np.interp(np.log(0.05), np.log(rows[:, 0]), rows[:, 1]):.3f} / {np.interp(np.log(0.5), np.log(rows[:, 0]), rows[:, 1]):.3f}"
          f" / {np.interp(np.log(2.0), np.log(rows[:, 0]), rows[:, 1]):.3f}")
steps = [step_response(law, a) for a in (1.0, 2.0, 3.0, 10.0, 25.0)]
for s_ in steps:
    print("DAP step", s_)
w90_ref = bw["3 deg"]["omega_90"] or bw["10 deg"]["omega_90"] or 99.0
nearest = min(FLOWN, key=lambda k: abs(np.log(FLOWN[k][0]) - np.log(w90_ref)))
tr = traces(f"ei_{nearest}")
fc = arm_forecast(law, tr)
print("DAP forecast from traces of", nearest, {k: v for k, v in fc.items() if k not in ("+0 m", "+1 m")},
      "| 0 m", {k: fc["+0 m"][k] for k in ("fail", "h_median", "h_max", "rcs_kg_from_380s_median")},
      "| +1 m", {k: fc["+1 m"][k] for k in ("fail", "h_median", "h_max", "rcs_kg_from_380s_median")})
doc = {
    "written": datetime.now().isoformat(timespec="seconds"),
    "arm": f"APOLLO_INERTIA_VARIANT=D: Eagle's inertia (as A); the PD replaced by lm_dap.py (Luminary 099 RCS law, "
           f"trim gimbal off), deadband {DB_DEG:g} deg on P, U, V; same plan (48 descents at 0 and +1 m)",
    "method": __doc__.strip(),
    "jets": {"1JACCQ_rad_s2": round(law.acc.q, 6), "1JACCR_rad_s2": round(law.acc.r, 6), "1JACCU_rad_s2": round(law.acc.u, 6),
             "COEFFQ": round(law.coeffq, 5), "COEFFR": round(law.coeffr, 5),
             "torque_per_jet_Nm": {"Q": round(law.tq_jet, 1), "R": round(law.tr_jet, 1)},
             "pitch_accel_4_jets_deg_s2": round(float(np.degrees(4 * law.acc.q)), 2),
             "pitch_deadband_deg": round(float(np.degrees(law.prm.db * law.lm.LSB_ANG) / abs(law.coeffq)), 3)},
    "bandwidth": bw,
    "steps": steps,
    "flown_bins": {k: round(float(v[0]), 4) for k, v in FLOWN.items()},
    "flown_omega_90_at_3deg": {"A": 0.376, "W1.25": 0.295, "W1.611": 0.379, "W2.5": 0.583, "W4.2": 0.964, "W6.3": 1.419},
    "traces_from": nearest,
    "forecast": fc,
    "weakest_points": [
        "The trim gimbal is off (ALLOWGTS = 0), as this arm asks for on/off RCS. In powered descent Luminary most likely "
        "flew with ALLOWGTS = 1 (1/ACCS calls TIMEGMBL, AOSTASK_AND_AOSJOB.agc:345-348; TIMEGMBL sets it, "
        "TRIM_GIMBAL_CONTROL_SYSTEM.agc:349-350): the gimbal then took the small Q,R errors and 1/ACCONT widened the "
        "coast deadband by FLAT = 0.8 deg. The simulator's thrust passes through the centre of mass and has no gimbal.",
        "Rates are the true body rates; Luminary estimated them from CDU angles (0.11 deg/s steps, a trap filter that "
        "corrects only after 1.4 deg/s x 0.1 s accumulates), which adds lag and a wider limit cycle.",
        "The guidance sends an attitude every 125 ms with no rate command; Luminary's auto steering also sent rates.",
        "Pitch and roll only; the inertia is held at touchdown values over the last 80 s (about 4% heavier at 380 s).",
        "Init, the 40 m switch and contact come from the traces of the nearest flown arm, not from this arm.",
        "The DAP's 100 ms passes and the guidance's 125 ms updates start together here; in the simulator their phase "
        "is whatever the tick count gives.",
    ],
}
OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
print("written", OUT)
