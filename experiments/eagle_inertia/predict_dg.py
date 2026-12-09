"""The Luminary 099 DAP with the trim gimbal (arm DG): measure its equivalent attitude bandwidth, then forecast the
arm before it flies.

    python -I predict_dg.py <how-many-runs root> [--db DEG]

Plant (as predict_dap.py; nothing fitted to a flight): Eagle at touchdown (Apollo 11 Mission Report Table A-I:
16,153.2 lb = 7327 kg; pitch (LM Y) 13,667 slug ft^2, roll (LM Z) 16,204 slug ft^2), pitch and roll as rigid-body
axes. Added: the descent engine on the trim gimbal. Thrust T = m g (hover) acts at a pivot L = L,PVT-CG = 1.534 m
below the centre of mass (Luminary's own fit at this mass, taken as the truth); at zero gimbal the thrust passes
through the centre of mass, so there is no offset to trim. A gimbal angle gamma gives T L sin(gamma) of torque
(positive angles turn +Q and +R) and tilts the thrust: horizontal acceleration g tan(pitch - gamma_Q). The gimbal
moves at 0.2 deg/s within +-6 deg.
Attitude control: lm_dap.GtsDap, Luminary 099's powered-descent DAP with the trim gimbal. TIMEGMBL sets ALLOWGTS;
while no Q,R jet is on, GTS and RCS passes alternate on Q,R (100 ms passes): GTS runs the drive law on R then Q,
RCS runs the jet law on V then U with 1/ACCONT's FLAT (0.8 deg) and AOS; a jet still on sends Q,R to RCS. P by the
jet law. AOSTASK every 2 s (ACCDOT, K = .3 ACCDOT, TIMEGMBL, 1/ACCONT). The simulator runs lm_dap.dg_tick_xp, equal
to GtsDap every tick in closed loop (test_lm_dap.py section 8) and equal under jax.jit. AOS is the gimbal's true
offset acceleration; rates are the true body rates. Deadband 1.0 deg (POWERDB) on P, U, V.
Guidance (apollo/controller/src/main.rs), every 125 ms: a_cmd = clamp(0.25 (target_v - v), +-0.8) - target_decel,
target_v the reference speed above 40 m (told altitude) and 0 below, attitude atan(a_cmd / g) within 30 deg.
120 Hz steps; jet torque for the fraction of the step a jet is on.

1. Bandwidth. Sinusoidal pitch commands, sent every 125 ms, at 0.25, 0.5, 1, 2, 3, 5 and 10 deg; the first
   harmonic of the response gives gain and phase; omega_90 = the frequency where the phase reaches -90 deg (= omega_n
   for the second-order loops flown so far). A pure pitch error projects onto U and V at |COEFFQ| = 0.637, so the
   1.0 deg U,V deadband is 1.57 deg of pitch: below it the gimbal works alone.
2. Steps of 0.5, 1, 2, 3, 10 and 25 deg.
3. Touchdown and swing. The guidance loop from 380 s on each of the 48 descents (as predict_dap.py), from the traces
   of arm D: the same jet law and deadband without the gimbal, the flown arm closest to DG in law (state at 380 s,
   the 40 m switch, contact). Sensitivity, also written before flying: the same from the traces of the flown arm
   whose omega_90 at 3 deg is nearest DG's omega_90 at 1 deg.
"""

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
DB_DEG = float(sys.argv[sys.argv.index("--db") + 1]) if "--db" in sys.argv else 1.0
E = ROOT / "experiments" / "eagle_inertia"
sys.path.insert(0, str(ROOT / "apollo"))
sys.path.insert(0, str(E))
sys.dont_write_bytecode = True
from reference import build_reference  # noqa: E402
import lm_dap as L  # noqa: E402

REF = build_reference()
G = 1.622
K, FB_MAX, SWITCH_M, CONTACT_M = 0.25, 0.8, 40.0, 2.40
TILT_MAX = np.radians(30.0)
DT, GUID_TICKS = 1.0 / 120.0, 15
F_JET = 445.0
LB, SLUGFT2 = 0.45359237, 1.3558179483
M_TD = 16153.2 * LB
I_Q, I_R = 13_667 * SLUGFT2, 16_204 * SLUGFT2          # pitch (LM Y), roll (LM Z) at touchdown
T_HOVER = M_TD * G
L_PVT = L.lpvt_cg(M_TD)
# omega_90 at 3 deg of the flown arms, measured on this plant (dap_check.txt, dap_prediction.json)
FLOWN_W90 = {"A": 0.376, "W1.25": 0.295, "W1.611": 0.379, "W2.5": 0.583, "W4.2": 0.964, "W6.3": 1.419, "D": 1.304}


class DgLaw:
    """lm_dap.GtsDap on Q and R (P error 0), the gimbal torque T L sin(gamma) added to the jets'. Per-jet torques as
    predict_dap.DapLaw: Luminary's per-jet accelerations at this mass times Eagle's inertias."""

    name = "DG"

    def __init__(self, mass=M_TD, db_deg=1.0):
        self.mass = mass
        self.tabs = L.dg_tables(np.radians(db_deg), mass - 100.0, mass + 100.0)
        self.acc = L.accont(mass, np.radians(db_deg)).accels
        self.tq_jet = self.acc.q * I_Q
        self.tr_jet = self.acc.r * I_R
        self.tl = T_HOVER * L_PVT
        self.reset()

    def reset(self):
        self.dap = L.GtsDap(self.tabs, DT)
        self.dap.reset(self.mass, T_HOVER)
        self.jet_seconds = 0.0
        self.gq = self.gr = 0.0
        self.g_max = 0.0
        self.g_sq = 0.0
        self.ticks = 0

    def step(self, tick, e_q, e_r, w_q, w_r):
        gq, gr = self.dap.gimbal()
        tg_q, tg_r = self.tl * math.sin(gq), self.tl * math.sin(gr)
        _, n_u, n_v = self.dap.step(gq, gr, tg_q / I_Q, tg_r / I_R, 0.0, e_q, e_r, 0.0, w_q, w_r, T_HOVER, self.mass)
        self.gq, self.gr = gq, gr
        self.jet_seconds += (abs(n_u) + abs(n_v)) * DT
        self.g_max = max(self.g_max, abs(gq), abs(gr))
        self.g_sq += gq * gq
        self.ticks += 1
        return (n_u - n_v) * self.tq_jet + tg_q, (n_u + n_v) * self.tr_jet + tg_r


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
    ph = np.degrees(np.unwrap(np.radians(rows[:, 2])))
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
           "overshoot_deg": round(float(np.degrees(P.max() - amp)), 3),
           "final_err_deg": round(float(np.degrees(P[-1] - amp)), 3),
           "jet_s": round(law.jet_seconds, 2), "gimbal_max_deg": round(math.degrees(law.g_max), 2),
           "gts_passes": law.dap.cnt["gts"], "rcs_passes": law.dap.cnt["rcs"]}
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
        v += G * math.tan(th - law.gq) * DT
        tt += DT
        i += 1
        if record and i % 5 == 0:
            rec_t.append(tt)
            rec_v.append(v)
    return abs(v), (np.array(rec_t), np.array(rec_v))


def extrema(t, vx, t0=410.0):
    """analyze_dap.py's extrema: one |vx| peak per sign run after t0, the first dropped."""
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
    return ext[1:], len(idx)


def ring_from(series):
    sp, ra, late, cross = [], [], [], []
    for t, vx in series:
        e, nc = extrema(t, vx)
        cross.append(nc)
        late += [abs(v) for tt, v in e if tt >= 425.0]
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            sp.append(t2 - t1)
            ra.append(abs(v2) / abs(v1))
    out = {"crossings_med": float(np.median(cross)), "late_extremum_med": round(float(np.median(late)), 3) if late else 0.0}
    if not ra:
        return {"pairs": 0, **out}
    lr = -np.log(np.median(ra))
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3),
            "zeta": round(float(lr / np.sqrt(np.pi ** 2 + lr ** 2)), 3), **out}


def traces(name):
    tr = pd.read_csv(E / "results" / name / "traces.csv")
    plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
    tr = tr.merge(plan, on="run_id")
    tr = tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)]
    return {int(f): g.sort_values("t_s") for f, g in tr.groupby("meta.flight")}


def arm_forecast(law, tr):
    out, series = {}, []
    for bias in (0.0, 1.0):
        speeds, jets, gts, gmax, grms = [], [], [], [], []
        for f in range(48):
            h, s = fly(tr[f], law, bias, record=(bias == 0.0))
            speeds.append(h)
            jets.append(law.jet_seconds)
            c = law.dap.cnt
            gts.append(c["gts"] / max(c["gts"] + c["rcs"], 1))
            gmax.append(math.degrees(law.g_max))
            grms.append(math.degrees(math.sqrt(law.g_sq / max(law.ticks, 1))))
            if bias == 0.0:
                series.append(s)
        speeds = np.array(speeds)
        kg = np.array(jets) * F_JET / (290.0 * 9.80665)       # U,V jets from 380 s to contact; 445 N, Isp 290 s
        out[f"{bias:+.0f} m"] = {"fail": int((speeds > 1.0).sum()), "h_median": round(float(np.median(speeds)), 3),
                                 "h_max": round(float(speeds.max()), 3),
                                 "rcs_kg_from_380s_median": round(float(np.median(kg)), 2),
                                 "gts_pass_fraction_median": round(float(np.median(gts)), 3),
                                 "gimbal_max_deg_median": round(float(np.median(gmax)), 2),
                                 "gimbal_q_rms_deg_median": round(float(np.median(grms)), 3),
                                 "per_flight": [round(float(x), 4) for x in speeds]}
    d = np.array(out["+1 m"]["per_flight"]) - np.array(out["+0 m"]["per_flight"])
    out["dh_median"] = round(float(np.median(d)), 3)
    out["ring"] = ring_from(series)
    return out


def brief(fc):
    return ({k: v for k, v in fc.items() if k not in ("+0 m", "+1 m")},
            {b: {k: v for k, v in fc[b].items() if k != "per_flight"} for b in ("+0 m", "+1 m")})


if __name__ == "__main__":
    OUT = E / "dg_prediction.json"
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    law = DgLaw(M_TD, DB_DEG)
    freqs = np.geomspace(0.05, 8.0, 28)
    bw = {}
    for amp in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        rows, w90 = bandwidth(law, amp, freqs)
        bw[f"{amp:g} deg"] = {"omega_90": None if w90 is None else round(w90, 3),
                              "table": [[round(float(w), 4), round(float(g), 3), round(float(p), 1)] for w, g, p in rows]}
        gi = lambda x: np.interp(np.log(x), np.log(rows[:, 0]), rows[:, 1])  # noqa: E731
        print(f"DG bandwidth {amp:g} deg: omega_90 {w90}  gain at 0.05 / 0.25 / 0.5 / 2 rad/s "
              f"{gi(0.05):.3f} / {gi(0.25):.3f} / {gi(0.5):.3f} / {gi(2.0):.3f}", flush=True)
    steps = [step_response(law, a) for a in (0.5, 1.0, 2.0, 3.0, 10.0, 25.0)]
    for s_ in steps:
        print("DG step", s_, flush=True)
    fc = arm_forecast(law, traces("ei_D"))
    print("DG forecast from D's traces", *brief(fc), flush=True)
    w1 = bw["1 deg"]["omega_90"]
    near = min(FLOWN_W90, key=lambda k: abs(np.log(FLOWN_W90[k]) - np.log(w1))) if w1 else None
    sens = None
    if near and near != "D":
        sens = arm_forecast(law, traces(f"ei_{near}"))
        print(f"DG forecast from {near}'s traces", *brief(sens), flush=True)
    doc = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "arm": f"APOLLO_INERTIA_VARIANT=DG: Eagle's inertia (as A); attitude by lm_dap.dg_tick_xp (Luminary 099 DAP "
               f"with the trim gimbal: GTS and RCS on Q,R, RCS on P), deadband {DB_DEG:g} deg; thrust on the gimbal "
               f"(torque T L,PVT-CG sin(gamma), thrust tilted); same plan (48 descents at 0 and +1 m)",
        "method": __doc__.strip(),
        "plant": {"mass_kg": round(M_TD, 1), "thrust_N": round(T_HOVER, 1), "L_pvt_cg_m": round(L_PVT, 4),
                  "I_Q": round(I_Q, 1), "I_R": round(I_R, 1),
                  "gimbal_torque_per_deg_Nm": round(T_HOVER * L_PVT * math.sin(math.radians(1.0)), 1),
                  "pitch_accel_per_gimbal_deg_deg_s2": round(math.degrees(T_HOVER * L_PVT * math.sin(math.radians(1.0)) / I_Q), 3),
                  "ACCDOTQ_rad_s3_word": round(law.dap.acc_w["q"] * L.LSB_ACCDOT, 6),
                  "KQ_rad_s3_word": round(L._mp(law.dap.acc_w["q"], L.DGBF_W) * L.LSB_K, 6),
                  "jets": {"1JACCQ_rad_s2": round(law.acc.q, 6), "1JACCR_rad_s2": round(law.acc.r, 6),
                           "torque_per_jet_Nm": {"Q": round(law.tq_jet, 1), "R": round(law.tr_jet, 1)}}},
        "bandwidth": bw,
        "steps": steps,
        "flown_omega_90_at_3deg": FLOWN_W90,
        "traces_from": "D",
        "forecast": fc,
        "sensitivity_traces_from": near,
        "sensitivity_forecast": sens,
        "swing_rule": "Written before flying: the 33 s swing counts as back if the flown ring after 410 s "
                      "(analyze_dap.py ring_all) has a period of 25 s or more and a peak ratio of 0.2 or more "
                      "(A: 34.5 s / 0.40; x1.611: 25.5 s / 0.41; x2.5: 20.8 s / 0.21; D: 12.0 s / 0.99).",
        "weakest_points": [
            "No centre-of-mass offset: the thrust passes through the centre of mass at zero gimbal, so the gimbal "
            "only controls attitude. On Eagle the gimbal also trimmed a moving offset, which keeps AOS nonzero.",
            "AOS is the true offset acceleration of the gimbal and the rates are true; Luminary estimated both (the "
            "AOS filter every 2 s, rates from CDU angles), which adds lag. The GTS law uses them directly.",
            "L,PVT-CG from Luminary's own fit is taken as the truth; the drive is 0.2 deg/s exactly.",
            "The law is evaluated in floating point on word-quantized inputs (the AGC used double precision and "
            "SPROOT in places).",
            "Pitch and roll only, constant mass and thrust (touchdown mass, hover thrust) from 380 s.",
            "Init, the 40 m switch and contact come from D's traces (and the sensitivity arm's), not from this arm.",
        ],
    }
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (E / "dg_prediction.sha256").write_text(f"{sha} *dg_prediction.json\n", encoding="utf-8")
    print("written", OUT, sha)
