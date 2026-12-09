"""The Luminary 099 DAP with the trim gimbal and Luminary's rate and AOS estimator (arm DGE): measure its
equivalent attitude bandwidth, then forecast the arm before it flies.

    python -I predict_dge.py <how-many-runs root> [--db DEG]

Plant and guidance as predict_dg.py (nothing fitted to a flight): Eagle at touchdown (Apollo 11 Mission Report
Table A-I: 7327 kg; pitch (LM Y) 13,667 slug ft^2, roll (LM Z) 16,204 slug ft^2), pitch and roll as rigid-body axes;
hover thrust T = m g at a pivot L,PVT-CG = 1.534 m below the centre of mass on a 0.2 deg/s gimbal (+-6 deg); a gimbal
angle gives T L sin(gamma) of torque and tilts the thrust. Guidance (apollo/controller/src/main.rs), every 125 ms:
a_cmd = clamp(0.25 (target_v - v), +-0.8) - target_decel, attitude atan(a_cmd / g) within 30 deg. 120 Hz steps.
Attitude control: lm_dap.GtsDapE, as arm DG's GtsDap except that the jet laws, GTS, TIMEGMBL and 1/ACCONT get
Luminary's estimates instead of the truth: OMEGA from the IMU's CDU angles (2^15 counts a turn) through the trap
filter with the jet feed-forward (P-AXIS_RCS_AUTOPILOT.agc:144-345), AOS from the gimbal-drive feed-forward and the
trap corrections (:347-377). The plant's attitude is pitch then roll, body <- stable = R1(roll) R2(pitch), so the
CDUs are exactly CDUX = 0, CDUY = pitch, CDUZ = roll (stable member = local vertical). The simulator runs
lm_dap.dge_tick_xp, equal to GtsDapE every tick in closed loop (test_lm_dap.py section 10) and under jax.jit.
Deadband 1.0 deg (POWERDB) on P, U, V.

1. Bandwidth. Sinusoidal pitch commands, sent every 125 ms, at 0.25, 0.5, 1, 2, 3, 5 and 10 deg; omega_90 = the
   frequency where the first harmonic's phase reaches -90 deg. Arm DG's values (true rates and AOS) are in
   dg_prediction.json.
2. Steps of 0.5, 1, 2, 3, 10 and 25 deg.
3. Touchdown and swing. The guidance loop from 380 s on each of the 48 descents, from the traces of arm DG (the same
   DAP and gimbal with true rates and AOS; state at 380 s, the 40 m switch, contact). Sensitivity, also written before
   flying: the same from the traces of the flown arm whose omega_90 at 3 deg is nearest DGE's omega_90 at 1 deg.
   Also recorded per flight: how far OMEGAQ and AOSQ are from the truth from 380 s to contact.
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
# omega_90 at 3 deg of the flown arms, measured on this plant (dap_check.txt, dap_prediction.json, dg_prediction.json)
FLOWN_W90 = {"A": 0.376, "W1.25": 0.295, "W1.611": 0.379, "W2.5": 0.583, "W4.2": 0.964, "W6.3": 1.419, "D": 1.304,
             "DG": 0.926}


def cdu(a):
    """Whole CDU counts of an angle (rad), as lm_dap.cdu_counts_xp."""
    return (math.floor(a / L.CDU_LSB) + 16384) % 32768 - 16384


class DgeLaw:
    """lm_dap.GtsDapE on Q and R (P error 0), the gimbal torque T L sin(gamma) added to the jets'. Per-jet torques as
    predict_dg.DgLaw: Luminary's per-jet accelerations at this mass times Eagle's inertias."""

    name = "DGE"

    def __init__(self, mass=M_TD, db_deg=1.0):
        self.mass = mass
        self.tabs = L.dge_tables(np.radians(db_deg), mass - 100.0, mass + 100.0)
        self.acc = L.accont(mass, np.radians(db_deg)).accels
        self.tq_jet = self.acc.q * I_Q
        self.tr_jet = self.acc.r * I_R
        self.tl = T_HOVER * L_PVT
        self.reset()

    def reset(self):
        self.dap = L.GtsDapE(self.tabs, DT)
        self.dap.reset(self.mass, T_HOVER)
        self.jet_seconds = 0.0
        self.gq = self.gr = 0.0
        self.g_max = 0.0
        self.g_sq = 0.0
        self.ticks = 0
        self.w_err_max = self.w_err_sq = self.a_err_sq = self.a_err_max = 0.0

    def step(self, tick, e_q, e_r, w_q, w_r, pitch, roll):
        gq, gr = self.dap.gimbal()
        tg_q, tg_r = self.tl * math.sin(gq), self.tl * math.sin(gr)
        a_q, a_r = tg_q / I_Q, tg_r / I_R
        _, n_u, n_v = self.dap.step(gq, gr, (0, cdu(pitch), cdu(roll)), 0.0, e_q, e_r, T_HOVER, self.mass,
                                    (a_q, a_r, 0.0, w_q, w_r))
        self.gq, self.gr = gq, gr
        self.jet_seconds += (abs(n_u) + abs(n_v)) * DT
        self.g_max = max(self.g_max, abs(gq), abs(gr))
        self.g_sq += gq * gq
        self.ticks += 1
        est = self.dap.est
        dw = abs(est.omega[1] * L.LSB_RATE - w_q)
        da = abs(est.aos_word(0) * L.LSB_JUV - a_q)
        self.w_err_max = max(self.w_err_max, dw)
        self.w_err_sq += dw * dw
        self.a_err_max = max(self.a_err_max, da)
        self.a_err_sq += da * da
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
        aq, ar = law.step(i, tq_ - cmd, tr_, wq, wr, tq_, tr_)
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
    late = T >= t_end - 10.0
    out = {"amp_deg": amp_deg, "t10_s": t10, "t90_s": t90,
           "overshoot_deg": round(float(np.degrees(P.max() - amp)), 3),
           "final_err_deg": round(float(np.degrees(P[-1] - amp)), 3),
           "last10s_err_max_deg": round(float(np.degrees(np.abs(P[late] - amp).max())), 3),
           "jet_s": round(law.jet_seconds, 2), "gimbal_max_deg": round(math.degrees(law.g_max), 2),
           "gts_passes": law.dap.cnt["gts"], "rcs_passes": law.dap.cnt["rcs"],
           "traps_q": law.dap.est.traps[1], "omegaq_err_max_dps": round(math.degrees(law.w_err_max), 3)}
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
        aq, ar = law.step(i, th - cmd, rr, wq, wr, th, rr)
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
        speeds, jets, gts, gmax, grms, werr, wrms, arms, traps = [], [], [], [], [], [], [], [], []
        for f in range(48):
            h, s = fly(tr[f], law, bias, record=(bias == 0.0))
            speeds.append(h)
            jets.append(law.jet_seconds)
            c = law.dap.cnt
            gts.append(c["gts"] / max(c["gts"] + c["rcs"], 1))
            gmax.append(math.degrees(law.g_max))
            grms.append(math.degrees(math.sqrt(law.g_sq / max(law.ticks, 1))))
            werr.append(math.degrees(law.w_err_max))
            wrms.append(math.degrees(math.sqrt(law.w_err_sq / max(law.ticks, 1))))
            arms.append(math.degrees(math.sqrt(law.a_err_sq / max(law.ticks, 1))))
            traps.append(law.dap.est.traps[1] + law.dap.est.traps[2])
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
                                 "omegaq_err_max_dps_median": round(float(np.median(werr)), 3),
                                 "omegaq_err_rms_dps_median": round(float(np.median(wrms)), 4),
                                 "aosq_err_rms_dps2_median": round(float(np.median(arms)), 4),
                                 "traps_qr_median": float(np.median(traps)),
                                 "per_flight": [round(float(x), 4) for x in speeds]}
    d = np.array(out["+1 m"]["per_flight"]) - np.array(out["+0 m"]["per_flight"])
    out["dh_median"] = round(float(np.median(d)), 3)
    out["ring"] = ring_from(series)
    return out


def brief(fc):
    return ({k: v for k, v in fc.items() if k not in ("+0 m", "+1 m")},
            {b: {k: v for k, v in fc[b].items() if k != "per_flight"} for b in ("+0 m", "+1 m")})


if __name__ == "__main__":
    OUT = E / "dge_prediction.json"
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    dg_pred = json.loads((E / "dg_prediction.json").read_text(encoding="utf-8"))
    law = DgeLaw(M_TD, DB_DEG)
    freqs = np.geomspace(0.05, 8.0, 28)
    bw = {}
    for amp in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        rows, w90 = bandwidth(law, amp, freqs)
        bw[f"{amp:g} deg"] = {"omega_90": None if w90 is None else round(w90, 3),
                              "table": [[round(float(w), 4), round(float(g), 3), round(float(p), 1)] for w, g, p in rows]}
        gi = lambda x: np.interp(np.log(x), np.log(rows[:, 0]), rows[:, 1])  # noqa: E731
        print(f"DGE bandwidth {amp:g} deg: omega_90 {w90} (DG {dg_pred['bandwidth'][f'{amp:g} deg']['omega_90']})  "
              f"gain at 0.05 / 0.25 / 0.5 / 2 rad/s {gi(0.05):.3f} / {gi(0.25):.3f} / {gi(0.5):.3f} / {gi(2.0):.3f}",
              flush=True)
    steps = [step_response(law, a) for a in (0.5, 1.0, 2.0, 3.0, 10.0, 25.0)]
    for s_ in steps:
        print("DGE step", s_, flush=True)
    fc = arm_forecast(law, traces("ei_DG"))
    print("DGE forecast from DG's traces", *brief(fc), flush=True)
    w1 = bw["1 deg"]["omega_90"]
    near = min(FLOWN_W90, key=lambda k: abs(np.log(FLOWN_W90[k]) - np.log(w1))) if w1 else None
    sens = None
    if near and near != "DG":
        sens = arm_forecast(law, traces(f"ei_{near}"))
        print(f"DGE forecast from {near}'s traces", *brief(sens), flush=True)
    doc = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "arm": f"APOLLO_INERTIA_VARIANT=DGE: as DG (Eagle's inertia; Luminary 099 DAP with the trim gimbal, deadband "
               f"{DB_DEG:g} deg; thrust on the gimbal), with Luminary's rate derivation and AOS estimator "
               f"(lm_dap.dge_tick_xp): rates from the CDU angles of an IMU aligned with the landing site, AOS from the "
               f"drive feed-forward and the trap corrections; same plan (48 descents at 0 and +1 m)",
        "method": __doc__.strip(),
        "plant": {"mass_kg": round(M_TD, 1), "thrust_N": round(T_HOVER, 1), "L_pvt_cg_m": round(L_PVT, 4),
                  "I_Q": round(I_Q, 1), "I_R": round(I_R, 1),
                  "true_jerk_rad_s3": round(T_HOVER * L_PVT * L.GIMBAL_RATE / I_Q, 6),
                  "ACCDOTQ_rad_s3_word": round(law.dap.acc_w["q"] * L.LSB_ACCDOT, 6),
                  "AOS_feedforward_per_pass_vs_true": round(law.dap.acc_w["q"] * L.LSB_ACCDOT * L.CALLCODE * 64 / L.B14
                                                            / (T_HOVER * L_PVT * L.GIMBAL_RATE / I_Q * 0.1), 4),
                  "jets": {"1JACCQ_rad_s2": round(law.acc.q, 6), "1JACCR_rad_s2": round(law.acc.r, 6)},
                  "estimator": {"rate_count_dps": round(math.degrees(39 * L.LSB_RATE), 4),
                                "trap_counts": 512, "trap_angle_deg": round(math.degrees(512 * L.LSB_RATE * 0.1), 4),
                                "LMOMEGAN": L.LMOMEGAN, "LMKAOSN": L.LMKAOSN}},
        "bandwidth": bw,
        "dg_bandwidth_omega_90": {k: v["omega_90"] for k, v in dg_pred["bandwidth"].items()},
        "steps": steps,
        "flown_omega_90_at_3deg": FLOWN_W90,
        "traces_from": "DG",
        "forecast": fc,
        "sensitivity_traces_from": near,
        "sensitivity_forecast": sens,
        "swing_rule": "Written before flying: the 33 s swing counts as back if the flown ring after 410 s "
                      "(analyze_dap.py ring_all) has a period of 25 s or more and a peak ratio of 0.2 or more "
                      "(A: 34.5 s / 0.40; x1.611: 25.5 s / 0.41; x2.5: 20.8 s / 0.21; D: 12.0 s / 0.99; "
                      "DG: 2.5 s / 0.82).",
        "weakest_points": [
            "No centre-of-mass offset, as DG: at zero gimbal the thrust passes through the centre of mass, so the only "
            "offset acceleration the estimator has to find is the gimbal's own; on Eagle it also had to find a moving "
            "offset.",
            "The IMU is ideal apart from the CDU quantization (no drift, no misalignment); the stable member is the "
            "simulator's world frame; M11..M32 are recomputed every pass from the CDUs.",
            "The pad loads LMTRAP, LMOMEGAN, LMKAOSN are the values ERASABLE_ASSIGNMENTS lists for the LM alone, not "
            "Apollo 11's load. The AOS high word is the double-precision value truncated (the AGC's unnormalised words "
            "can differ by one count).",
            "The forecast plant has pitch and roll only and starts each descent at 380 s with zero estimates and the "
            "gimbal at zero; the flown arm carries the estimator's state (and any AOS error) from ignition.",
            "Init, the 40 m switch and contact come from DG's traces (and the sensitivity arm's), not from this arm.",
        ],
    }
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (E / "dge_prediction.sha256").write_text(f"{sha} *dge_prediction.json\n", encoding="utf-8")
    print("written", OUT, sha)
