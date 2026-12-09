"""The Luminary 099 DAP with the trim gimbal, Luminary's rate and AOS estimator, and Eagle's centre of gravity off the
thrust axis (arm DGEC): measure its equivalent attitude bandwidth, then forecast the arm before it flies.

    python -I predict_dgec.py <how-many-runs root> [--db DEG]

Plant and law as predict_dge.py (Eagle at touchdown, 7,327 kg; hover thrust T = m g at a pivot L,PVT-CG = 1.534 m below
the centre of mass on a 0.2 deg/s gimbal; lm_dap.GtsDapE with the estimator), plus the centre of gravity off the
thrust axis as Apollo 11 Mission Report Table A-I gives it (lm_dap.cg_offset_xp: at this mass 4.06 cm along LM Z and
1.02 cm along LM Y). The thrust torque is lm_dap.cg_torque_xp, and the gimbal starts at the trim that puts the thrust
through the centre of gravity (Q -1.52 deg, R +0.38 deg), as the simulator starts it (minutes after ignition, the GTS
would have trimmed). Crossrange is added to the speed loop: the example guidance's crossrange law
(apollo/controller/src/main.rs: a_y = clamp(0.25 (-v_y), +-0.8), roll command -atan(a_y / g)) and a_y = g tan(gr -
roll); downrange as before, a_x = g tan(pitch - gq). Positive gq tilts the thrust to body -x, positive gr to body +y.

1. Bandwidth. Sinusoidal pitch commands, sent every 125 ms, at 0.25, 0.5, 1, 2, 3, 5 and 10 deg; omega_90 = the
   frequency where the first harmonic's phase reaches -90 deg. Arm DGE's values are in dge_prediction.json.
2. Steps of 0.5, 1, 2, 3, 10 and 25 deg; and the gimbal started at 0 instead of the trim (an untrimmed start).
3. The drift in closed form. At trim the thrust leans off the body axis by the trim angles, which the guidance does
   not know. Below 40 m its downrange law is proportional on velocity (0.25/s) with the position term faded out below
   30 m, so it settles where 0.25 v = g tan(trim): v_x = g tan(1.52 deg) / 0.25, v_y = g tan(0.38 deg) / 0.25.
4. Touchdown and swing. The guidance loop from 380 s on each of the 48 descents, from the traces of arm DGE (the same
   DAP and estimator without the offset; state at 380 s, the 40 m switch, contact); sensitivity from the traces of the
   flown arm whose omega_90 at 3 deg is nearest DGEC's omega_90 at 1 deg. The swing is judged on v_x minus each
   flight's median v_x from 440 s to contact, so that a steady drift does not hide or fake an oscillation. The
   sensitivity arm is the nearest other than DGE.
"""

import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(sys.argv[1])
DB_DEG = float(sys.argv[sys.argv.index("--db") + 1]) if "--db" in sys.argv else 1.0
E = ROOT / "experiments" / "eagle_inertia"
sys.path.insert(0, str(E))
_argv = sys.argv
sys.argv = [sys.argv[0], str(ROOT)]
import predict_dge as P  # noqa: E402  (the DGE plant, law, bandwidth and step code)
sys.argv = _argv
L = P.L
G, K, FB_MAX, TILT_MAX, DT, GUID_TICKS = P.G, P.K, P.FB_MAX, P.TILT_MAX, P.DT, P.GUID_TICKS
SWITCH_M, CONTACT_M, REF = P.SWITCH_M, P.CONTACT_M, P.REF
I_Q, I_R, T_HOVER, L_PVT, M_TD = P.I_Q, P.I_R, P.T_HOVER, P.L_PVT, P.M_TD
OX, OY = L.cg_offset_xp(M_TD)
TRIM_Q, TRIM_R = (float(x) for x in L.cg_trim_xp(OX, OY, L_PVT, np))
# omega_90 at 3 deg of the flown arms, measured on this plant (dap_check.txt, dap_prediction.json, dg_prediction.json,
# dge_prediction.json)
FLOWN_W90 = dict(P.FLOWN_W90, DGE=0.851)


class DgecLaw(P.DgeLaw):
    """predict_dge.DgeLaw with the thrust torque of the offset centre of gravity; the gimbal starts at the trim (or at
    g0). Records how far the gimbal strays from the trim."""

    name = "DGEC"

    def __init__(self, mass=M_TD, db_deg=1.0, g0=None):
        self.g0 = (TRIM_Q, TRIM_R) if g0 is None else g0
        super().__init__(mass, db_deg)

    def reset(self):
        super().reset()
        self.dap.g = {"q": self.g0[0], "r": self.g0[1]}
        self.gq, self.gr = self.g0
        self.off_max = self.off_sq = 0.0

    def step(self, tick, e_q, e_r, w_q, w_r, pitch, roll):
        gq, gr = self.dap.gimbal()
        tr_g, tq_g, _ = L.cg_torque_xp(T_HOVER, L_PVT, math.sin(gq), math.sin(gr), OX, OY, np)
        a_q, a_r = tq_g / I_Q, tr_g / I_R
        _, n_u, n_v = self.dap.step(gq, gr, (0, P.cdu(pitch), P.cdu(roll)), 0.0, e_q, e_r, T_HOVER, self.mass,
                                    (a_q, a_r, 0.0, w_q, w_r))
        self.gq, self.gr = gq, gr
        self.jet_seconds += (abs(n_u) + abs(n_v)) * DT
        off = max(abs(gq - TRIM_Q), abs(gr - TRIM_R))
        self.off_max = max(self.off_max, off)
        self.off_sq += (gq - TRIM_Q) ** 2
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
        return (n_u - n_v) * self.tq_jet + tq_g, (n_u + n_v) * self.tr_jet + tr_g


def untrimmed_start(t_end=90.0):
    """Hold pitch and roll at 0 with the gimbal started at 0: how long until it reaches the trim, and the jets used."""
    law = DgecLaw(M_TD, DB_DEG, g0=(0.0, 0.0))
    T, Pp, R = P.run_attitude(law, lambda t: 0.0, t_end)
    return {"t_end_s": t_end, "pitch_err_max_deg": round(float(np.degrees(np.abs(Pp).max())), 3),
            "roll_err_max_deg": round(float(np.degrees(np.abs(R).max())), 3),
            "pitch_err_last10s_deg": round(float(np.degrees(np.abs(Pp[T >= t_end - 10]).max())), 3),
            "gimbal_q_end_deg": round(math.degrees(law.gq), 3), "gimbal_r_end_deg": round(math.degrees(law.gr), 3),
            "jet_s": round(law.jet_seconds, 2), "traps": list(law.dap.est.traps),
            "aosq_err_rms_dps2": round(math.degrees(math.sqrt(law.a_err_sq / max(law.ticks, 1))), 4)}


def fly(trace, law, bias=0.0, record=False):
    """predict_dge.fly with crossrange: the guidance loop from the trace's first sample (v_y = 0, roll 0); contact
    where the trace was bias above contact. Returns |v_h| at contact and (t, v_x, v_y)."""
    t, alt, vx = trace.t_s.values, trace.altitude_m.values, trace.vx_mps.values
    t_c = float(np.interp(CONTACT_M + bias, alt[::-1], t[::-1]))
    t_sw = float(np.interp(SWITCH_M - bias, alt[::-1], t[::-1]))
    v, vy = vx[0], 0.0
    a0 = (vx[min(8, len(vx) - 1)] - vx[0]) / (t[min(8, len(t) - 1)] - t[0])
    th, wq, rr, wr = np.arctan(a0 / G), 0.0, 0.0, 0.0
    law.reset()
    cmd, cmd_r = th, 0.0
    i = 0
    tt = t[0]
    rec_t, rec_v, rec_vy = [], [], []
    while tt < t_c:
        if i % GUID_TICKS == 0:
            if tt < t_sw:
                tv, td = REF.horizontal_speed(tt), REF.horizontal_speed(tt) - REF.horizontal_speed(tt + 1.0)
            else:
                tv, td = 0.0, 0.0
            a_cmd = float(np.clip(K * (tv - v), -FB_MAX, FB_MAX)) - td
            cmd = float(np.clip(np.arctan(a_cmd / G), -TILT_MAX, TILT_MAX))
            ay_cmd = float(np.clip(K * (-vy), -FB_MAX, FB_MAX))
            cmd_r = -float(np.arctan(ay_cmd / G))
        aq, ar = law.step(i, th - cmd, rr - cmd_r, wq, wr, th, rr)
        wq += aq / I_Q * DT
        wr += ar / I_R * DT
        th += wq * DT
        rr += wr * DT
        v += G * math.tan(th - law.gq) * DT
        vy += G * math.tan(law.gr - rr) * DT
        tt += DT
        i += 1
        if record and i % 5 == 0:
            rec_t.append(tt)
            rec_v.append(v)
            rec_vy.append(vy)
    return math.hypot(v, vy), (np.array(rec_t), np.array(rec_v), np.array(rec_vy))


def detrend(t, vx):
    """v_x minus its median from 440 s to the end (the steady drift)."""
    late = vx[t >= 440.0]
    return vx - (float(np.median(late)) if len(late) else 0.0)


def arm_forecast(law, tr):
    out, series = {}, []
    for bias in (0.0, 1.0):
        speeds, vxl, vyl, jets, gts, gmax, grms, off, offr, werr, wrms, arms, traps = ([] for _ in range(13))
        for f in range(48):
            h, (rt, rv, rvy) = fly(tr[f], law, bias, record=True)
            speeds.append(h)
            m = rt >= 440.0
            vxl.append(float(np.median(rv[m])) if m.any() else float("nan"))
            vyl.append(float(np.median(rvy[m])) if m.any() else float("nan"))
            jets.append(law.jet_seconds)
            c = law.dap.cnt
            gts.append(c["gts"] / max(c["gts"] + c["rcs"], 1))
            gmax.append(math.degrees(law.g_max))
            grms.append(math.degrees(math.sqrt(law.g_sq / max(law.ticks, 1))))
            off.append(math.degrees(law.off_max))
            offr.append(math.degrees(math.sqrt(law.off_sq / max(law.ticks, 1))))
            werr.append(math.degrees(law.w_err_max))
            wrms.append(math.degrees(math.sqrt(law.w_err_sq / max(law.ticks, 1))))
            arms.append(math.degrees(math.sqrt(law.a_err_sq / max(law.ticks, 1))))
            traps.append(law.dap.est.traps[1] + law.dap.est.traps[2])
            if bias == 0.0:
                series.append((rt, rv))
        speeds = np.array(speeds)
        kg = np.array(jets) * P.F_JET / (290.0 * 9.80665)
        out[f"{bias:+.0f} m"] = {"fail": int((speeds > 1.0).sum()), "h_median": round(float(np.median(speeds)), 3),
                                 "h_max": round(float(speeds.max()), 3), "h_min": round(float(speeds.min()), 3),
                                 "vx_after_440s_median": round(float(np.nanmedian(vxl)), 3),
                                 "vy_after_440s_median": round(float(np.nanmedian(vyl)), 3),
                                 "rcs_kg_from_380s_median": round(float(np.median(kg)), 2),
                                 "gts_pass_fraction_median": round(float(np.median(gts)), 3),
                                 "gimbal_max_deg_median": round(float(np.median(gmax)), 2),
                                 "gimbal_q_rms_deg_median": round(float(np.median(grms)), 3),
                                 "gimbal_off_trim_max_deg_median": round(float(np.median(off)), 2),
                                 "gimbal_q_off_trim_rms_deg_median": round(float(np.median(offr)), 3),
                                 "omegaq_err_max_dps_median": round(float(np.median(werr)), 3),
                                 "omegaq_err_rms_dps_median": round(float(np.median(wrms)), 4),
                                 "aosq_err_rms_dps2_median": round(float(np.median(arms)), 4),
                                 "traps_qr_median": float(np.median(traps)),
                                 "per_flight": [round(float(x), 4) for x in speeds]}
    d = np.array(out["+1 m"]["per_flight"]) - np.array(out["+0 m"]["per_flight"])
    out["dh_median"] = round(float(np.median(d)), 3)
    out["ring"] = P.ring_from([(t, detrend(t, v)) for t, v in series])  # the swing rule's ring (detrended)
    out["ring_raw"] = P.ring_from(series)
    return out


if __name__ == "__main__":
    OUT = E / "dgec_prediction.json"
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    dge_pred = json.loads((E / "dge_prediction.json").read_text(encoding="utf-8"))
    law = DgecLaw(M_TD, DB_DEG)
    drift = {"trim_q_deg": round(math.degrees(TRIM_Q), 4), "trim_r_deg": round(math.degrees(TRIM_R), 4),
             "vx_mps": round(G * math.tan(-TRIM_Q) / K, 4), "vy_mps": round(G * math.tan(TRIM_R) / K, 4)}
    drift["h_mps"] = round(math.hypot(drift["vx_mps"], drift["vy_mps"]), 4)
    print("DGEC CG offset ox", round(OX * 100, 3), "cm, oy", round(OY * 100, 3), "cm; drift in closed form", drift,
          flush=True)
    unt = untrimmed_start()
    print("DGEC untrimmed start", unt, flush=True)
    freqs = np.geomspace(0.05, 8.0, 28)
    bw = {}
    for amp in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0):
        rows, w90 = P.bandwidth(law, amp, freqs)
        bw[f"{amp:g} deg"] = {"omega_90": None if w90 is None else round(w90, 3),
                              "table": [[round(float(w), 4), round(float(g), 3), round(float(p), 1)] for w, g, p in rows]}
        print(f"DGEC bandwidth {amp:g} deg: omega_90 {w90} (DGE {dge_pred['bandwidth'][f'{amp:g} deg']['omega_90']})",
              flush=True)
    steps = []
    for a in (0.5, 1.0, 2.0, 3.0, 10.0, 25.0):
        s_ = P.step_response(law, a)
        s_["gimbal_off_trim_max_deg"] = round(math.degrees(law.off_max), 3)
        steps.append(s_)
    for s_ in steps:
        print("DGEC step", s_, flush=True)
    fc = arm_forecast(law, P.traces("ei_DGE"))
    print("DGEC forecast from DGE's traces", *P.brief(fc), flush=True)
    w1 = bw["1 deg"]["omega_90"]
    near = min((k for k in FLOWN_W90 if k != "DGE"), key=lambda k: abs(np.log(FLOWN_W90[k]) - np.log(w1))) if w1 else None
    sens = None
    if near:
        sens = arm_forecast(law, P.traces(f"ei_{near}"))
        print(f"DGEC forecast from {near}'s traces", *P.brief(sens), flush=True)
    doc = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "arm": f"APOLLO_INERTIA_VARIANT=DGEC: as DGE (Eagle's inertia; Luminary 099 DAP with the trim gimbal and "
               f"Luminary's rate and AOS estimator, deadband {DB_DEG:g} deg), with Eagle's centre of gravity off the "
               f"thrust axis (Apollo 11 Mission Report Table A-I, lm_dap.cg_offset_xp) and the gimbal starting at the "
               f"trim; same plan (48 descents at 0 and +1 m)",
        "method": __doc__.strip(),
        "plant": {"mass_kg": round(M_TD, 1), "thrust_N": round(T_HOVER, 1), "L_pvt_cg_m": round(L_PVT, 4),
                  "cg_offset_cm": {"ox_LM_Z": round(OX * 100, 3), "oy_LM_Y": round(OY * 100, 3)},
                  "cg_fit_in": {"YA": [L.CG_AY, L.CG_BY], "ZA": [L.CG_AZ, L.CG_BZ], "form": "a + b / mass_kg"},
                  "trim_deg_at_sim_start_11190kg": [round(math.degrees(float(x)), 4) for x in L.cg_trim_xp(
                      *L.cg_offset_xp(11_190.0), L.lpvt_cg(11_190.0), np)],
                  "untrimmed_offset_accel_q_dps2": round(math.degrees(T_HOVER * OX / I_Q), 4),
                  "untrimmed_offset_accel_r_dps2": round(math.degrees(T_HOVER * OY / I_R), 4)},
        "drift_closed_form": drift,
        "untrimmed_start": unt,
        "bandwidth": bw,
        "dge_bandwidth_omega_90": {k: v["omega_90"] for k, v in dge_pred["bandwidth"].items()},
        "steps": steps,
        "flown_omega_90_at_3deg": FLOWN_W90,
        "traces_from": "DGE",
        "forecast": fc,
        "sensitivity_traces_from": near,
        "sensitivity_forecast": sens,
        "swing_rule": "Written before flying: the 33 s swing counts as back if the flown ring after 410 s, on v_x "
                      "minus each flight's median v_x from 440 s to contact (analyze_dap.py, ring_detrended), has a "
                      "period of 25 s or more and a peak ratio of 0.2 or more (on raw v_x: A 34.5 s / 0.40; x1.611 "
                      "25.5 s / 0.41; x2.5 20.8 s / 0.21; D 12.0 s / 0.99; DG 2.5 s / 0.82; DGE 8.5 s / 1.29).",
        "weakest_points": [
            "The offset comes from two rows of Table A-I (DOI cutoff and landing), given to 0.1 in; between them it is "
            "modelled as a + b / mass. Slosh, tank-to-tank shifts and thrust misalignment are left out.",
            "The simulator's frame is a mirror image of the LM's (as for the jets): the offset keeps its size and axis, "
            "and its sign follows the axis labels (LM Z, forward, to body x, downrange).",
            "The drift depends on the example guidance knowing nothing of the gimbal: a guidance that aimed the thrust "
            "instead of the body axis, or had integral action, would not drift. Luminary's P66 was flown by hand.",
            "The forecast plant has pitch and roll only and starts each descent at 380 s from DGE's state (no drift "
            "yet), with zero estimates and the gimbal at trim; the flown arm has drifted since the start.",
            "Init, the 40 m switch and contact come from DGE's traces (and the sensitivity arm's), not from this arm.",
            "The guidance's position term (fading out between 150 m and 30 m) is left out, as in the earlier forecasts; "
            "with a steady drift the position error grows, and that term pushes back a little before 30 m.",
        ],
    }
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (E / "dgec_prediction.sha256").write_text(f"{sha} *dgec_prediction.json\n", encoding="utf-8")
    print("written", OUT, sha)
