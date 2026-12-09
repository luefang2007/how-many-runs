"""Arm DGECT: arm DGEC (Eagle's inertia, the Luminary 099 DAP with the trim gimbal and the rate and AOS estimator, the
centre of gravity off the thrust axis), with the example guidance aiming the thrust instead of the body axis
(patch_controller_aim.py, patch_main_aim.py). Forecast the arm before it flies.

    python -I predict_dgect.py <how-many-runs root>

Why aim and not an integrator. In the first 60 s of DGE and DGEC (full traces, all 96 runs) the downrange speed error
is -6.3 to -7.4 m/s (median), the speed feedback sits at its 0.8 m/s^2 limit 65-74% of the time and the tilt at its
82 deg cap 32-68% of it; from 120 s to 300 s both arms fly about 0.5-0.7 m/s slower than the reference (median). An
integrator over the whole descent would wind up in the first minute and act on that offset, changing the example's
nominal braking; one only below 40 m would fix the hover drift but not the 100 m. Aiming removes the cause: the
guidance does not know that the trimmed thrust leans off the body axis.

The law. The guidance low-passes the gimbal angles it is sent (time constant 20 s, updated every 125 ms with
alpha = 0.125 / 20, started at the first packet's angles, i.e. at the trim, where the simulator starts the gimbal),
then commands the attitude that puts the thrust, T (-sin gq, sin gr, c) in body axes, along its acceleration. In this
plant's small-angle frame (a_x = g tan(pitch - gq), a_y = g tan(gr - roll), as predict_dgec.py) that is a pitch
command atan(a_x / g) + lp_q and a roll command -atan(a_y / g) + lp_r. The body starts aimed (pitch atan(a0 / g) +
gq, roll gr), so that the thrust carries the trace's first acceleration.

1. The drift in closed form. At steady state lp is the gimbal's mean, so v = g tan(mean(gq) - lp) / 0.25. What is
   left is (a) the gimbal's mean offset from the trim while it hunts (DGEC flown, from 440 s: per-run mean Q offset
   within -0.007 to +0.010 deg), and (b) the filter's lag behind the trim, which moves as propellant burns: tau times
   the trim's rate at touchdown.
2. Touchdown and swing. The guidance loop from 380 s on each of the 48 descents, from the traces of arm DGE (which this
   arm should resemble: no drift, so the same 40 m switch and contact time), and as the sensitivity from those of arm
   DGEC (the same plant flown without aiming, so its descents arrive at 380 s already drifting). The swing is judged
   as in DGEC (v_x minus each flight's median from 440 s to contact).
3. The landing point and the hover tilt: written as rules below (the forecast plant starts at 380 s and has no
   position loop, so it cannot give the landing point). Aiming removes the thrust's lean for the whole descent, which
   in DGEC moved the landing point +99.8 m downrange and +24.2 m crossrange from DGE's (median over the 96 runs,
   paired by run; 41 m of it in the first 90 s). The body must still lean by the trim for the thrust to stand
   vertical, so the hover tilt stays DGEC's.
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
TAU_S = 20.0
E = ROOT / "experiments" / "eagle_inertia"
sys.path.insert(0, str(E))
_argv = sys.argv
sys.argv = [sys.argv[0], str(ROOT)]
import predict_dgec as C  # noqa: E402  (the DGEC plant and law; predict_dge's bandwidth, step and ring code)
sys.argv = _argv
P, L = C.P, C.L
G, K, FB_MAX, TILT_MAX, DT, GUID_TICKS = C.G, C.K, C.FB_MAX, C.TILT_MAX, C.DT, C.GUID_TICKS
REF = C.REF
TRIM_Q, TRIM_R = C.TRIM_Q, C.TRIM_R
AIM_REC = []


def fly_aim(trace, law, bias=0.0, record=False, tau=TAU_S):
    """predict_dgec.fly with the aiming guidance. Records, per descent, the filter against the trim and the gimbal."""
    t, alt, vx = trace.t_s.values, trace.altitude_m.values, trace.vx_mps.values
    t_c = float(np.interp(C.CONTACT_M + bias, alt[::-1], t[::-1]))
    t_sw = float(np.interp(C.SWITCH_M - bias, alt[::-1], t[::-1]))
    v, vy = vx[0], 0.0
    a0 = (vx[min(8, len(vx) - 1)] - vx[0]) / (t[min(8, len(t) - 1)] - t[0])
    law.reset()
    lp_q, lp_r = law.gq, law.gr
    th, wq, rr, wr = float(np.arctan(a0 / G)) + law.gq, 0.0, law.gr, 0.0
    cmd, cmd_r = th, rr
    alpha = min(GUID_TICKS * DT / tau, 1.0)
    i = 0
    tt = t[0]
    rec_t, rec_v, rec_vy = [], [], []
    lp_off, g_minus_lp, th_late = [], [], []
    while tt < t_c:
        if i % GUID_TICKS == 0:
            if i:
                lp_q += alpha * (law.gq - lp_q)
                lp_r += alpha * (law.gr - lp_r)
            if tt < t_sw:
                tv, td = REF.horizontal_speed(tt), REF.horizontal_speed(tt) - REF.horizontal_speed(tt + 1.0)
            else:
                tv, td = 0.0, 0.0
            a_cmd = float(np.clip(K * (tv - v), -FB_MAX, FB_MAX)) - td
            cmd = float(np.clip(np.arctan(a_cmd / G), -TILT_MAX, TILT_MAX)) + lp_q
            ay_cmd = float(np.clip(K * (-vy), -FB_MAX, FB_MAX))
            cmd_r = -float(np.arctan(ay_cmd / G)) + lp_r
            lp_off.append(max(abs(lp_q - TRIM_Q), abs(lp_r - TRIM_R)))
        aq, ar = law.step(i, th - cmd, rr - cmd_r, wq, wr, th, rr)
        wq += aq / C.I_Q * DT
        wr += ar / C.I_R * DT
        th += wq * DT
        rr += wr * DT
        v += G * math.tan(th - law.gq) * DT
        vy += G * math.tan(law.gr - rr) * DT
        if tt >= 440.0:
            g_minus_lp.append(law.gq - lp_q)
            th_late.append(th)
        tt += DT
        i += 1
        if record and i % 5 == 0:
            rec_t.append(tt)
            rec_v.append(v)
            rec_vy.append(vy)
    AIM_REC.append({"bias": bias, "lp_off_max_deg": math.degrees(max(lp_off)),
                    "lp_off_rms_deg": math.degrees(math.sqrt(sum(x * x for x in lp_off) / len(lp_off))),
                    "gq_minus_lp_mean_440_deg": math.degrees(float(np.mean(g_minus_lp))) if g_minus_lp else float("nan"),
                    "pitch_med_440_deg": -math.degrees(float(np.median(th_late))) if th_late else float("nan")})
    return math.hypot(v, vy), (np.array(rec_t), np.array(rec_v), np.array(rec_vy))


def forecast(name, law):
    AIM_REC.clear()
    C.fly = fly_aim  # predict_dgec.arm_forecast flies with its module's fly
    fc = C.arm_forecast(law, P.traces(name))
    for b in (0.0, 1.0):
        rec = [r for r in AIM_REC if r["bias"] == b]
        fc[f"{b:+.0f} m"]["aim"] = {
            "filter_off_trim_max_deg_median": round(float(np.median([r["lp_off_max_deg"] for r in rec])), 4),
            "filter_off_trim_rms_deg_median": round(float(np.median([r["lp_off_rms_deg"] for r in rec])), 4),
            "gimbal_minus_filter_mean_from_440s_deg_median": round(float(np.nanmedian(
                [r["gq_minus_lp_mean_440_deg"] for r in rec])), 4),
            "pitch_from_440s_deg_median (simulator sign)": round(float(np.nanmedian([r["pitch_med_440_deg"] for r in rec])), 3)}
    return fc


if __name__ == "__main__":
    OUT = E / "dgect_prediction.json"
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT}")
    dge_pred = json.loads((E / "dge_prediction.json").read_text(encoding="utf-8"))
    dgec_pred = json.loads((E / "dgec_prediction.json").read_text(encoding="utf-8"))
    flown = {a: json.loads((E / f"dap_flown_{a}.json").read_text(encoding="utf-8")) for a in ("DGE", "DGEC")}
    law = C.DgecLaw(C.M_TD, 1.0)

    # 1. the drift in closed form
    hunt_q = 0.010  # deg: the largest per-run mean Q offset from the trim from 440 s in DGEC flown (dgec_extra_out.txt)
    mdot = C.T_HOVER / (311.0 * 9.80665)  # kg/s at hover (DPS Isp ~311 s)
    tq_now = L.cg_trim_xp(*L.cg_offset_xp(C.M_TD), L.lpvt_cg(C.M_TD), np)
    tq_then = L.cg_trim_xp(*L.cg_offset_xp(C.M_TD + mdot * TAU_S), L.lpvt_cg(C.M_TD + mdot * TAU_S), np)
    lag = [float(a - b) for a, b in zip(tq_now, tq_then)]
    drift = {"trim_q_deg": round(math.degrees(TRIM_Q), 4), "trim_r_deg": round(math.degrees(TRIM_R), 4),
             "unaimed_vx_mps (DGEC)": round(G * math.tan(-TRIM_Q) / K, 4),
             "unaimed_vy_mps (DGEC)": round(G * math.tan(TRIM_R) / K, 4),
             "hunting_mean_offset_deg": hunt_q, "hunting_vx_mps": round(G * math.tan(math.radians(hunt_q)) / K, 5),
             "filter_lag_deg": [round(math.degrees(x), 6) for x in lag],
             "filter_lag_v_mps": [round(G * math.tan(abs(x)) / K, 6) for x in lag]}
    print("DGECT drift in closed form", drift, flush=True)

    # the step the aim adds at the start: the body starts on the unaimed command, the trim (at 11,190 kg) away
    trim0 = [float(x) for x in L.cg_trim_xp(*L.cg_offset_xp(11_190.0), L.lpvt_cg(11_190.0), np)]
    step0 = P.step_response(C.DgecLaw(C.M_TD, 1.0), math.degrees(math.hypot(*trim0)))
    print("DGECT start step (hover plant)", step0, flush=True)

    # 2. touchdown and swing
    fc = forecast("ei_DGE", law)
    print("DGECT forecast from DGE's traces", *P.brief(fc), flush=True)
    sens = forecast("ei_DGEC", law)
    print("DGECT forecast from DGEC's traces", *P.brief(sens), flush=True)

    doc = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "arm": "APOLLO_INERTIA_VARIANT=DGEC with APOLLO_GUIDANCE_AIM=1 (APOLLO_GUIDANCE_AIM_TAU_S=20): arm DGEC, the "
               "example guidance aiming the thrust (low-passed gimbal angles) instead of the body axis; same plan (48 "
               "descents at 0 and +1 m)",
        "method": __doc__.strip(),
        "tau_s": TAU_S,
        "drift_closed_form": drift,
        "start_step": {"amp_deg": round(math.degrees(math.hypot(*trim0)), 3), "trim_deg_at_11190kg":
                       [round(math.degrees(x), 4) for x in trim0], "hover_plant_response": step0},
        "traces_from": "DGE",
        "forecast": fc,
        "sensitivity_traces_from": "DGEC",
        "sensitivity_forecast": sens,
        "references": {"DGE_forecast_h_median": {b: dge_pred["forecast"][b]["h_median"] for b in ("+0 m", "+1 m")},
                       "DGEC_forecast_h_median": {b: dgec_pred["forecast"][b]["h_median"] for b in ("+0 m", "+1 m")},
                       "DGE_flown": {k: flown["DGE"][k] for k in ("h_med_0", "h_med_1", "rcs_used_med", "t_td_med")},
                       "DGEC_flown": {k: flown["DGEC"][k] for k in ("h_med_0", "h_med_1", "rcs_used_med", "t_td_med",
                                                                     "vx_med_440_med")},
                       "DGEC_minus_DGE_flown_paired_median_m": {"td_x": 99.787, "td_y": 24.193},
                       "DGEC_hover_pitch_from_440s_deg_median": 1.567},
        "rules": {
            "R1 drift": "Gone if the median over the 96 runs of each run's median v_x from 440 s to contact is within "
                        "+-0.03 m/s and of v_y within +-0.02 m/s (DGEC flown +0.176 and +0.045).",
            "R2 touchdown": "96 of 96 soft, and the median horizontal speed at contact 0.03 m/s or less at both biases "
                            "(DGEC flown 0.182 and 0.181; DGE 0.008 and 0.007).",
            "R3 landing point": "The 100 m is gone if the median over the 96 runs of touchdown x minus DGE's same run is "
                                "within +-10 m, and of touchdown y within +-5 m (DGEC: +99.8 m and +24.2 m).",
            "R4 hover tilt": "The median over the runs of each run's median pitch from 440 s is within 0.1 deg of "
                             "DGEC's +1.567 deg: the body still leans by the trim, now with the thrust vertical and no "
                             "velocity to hold it there.",
            "R5 filter": "aim_q_deg follows trim_q_deg: the median over runs of the largest |aim_q - trim_q| from 380 s "
                         "to contact under 0.1 deg.",
            "R6 swing": "As DGEC: the 33 s swing counts as back if the flown ring after 410 s, on v_x minus each "
                        "flight's median v_x from 440 s to contact (analyze_dap.py, ring_detrended), has a period of "
                        "25 s or more and a peak ratio of 0.2 or more.",
        },
        "weakest_points": [
            "The landing-point rule is a judgement, not a model output: the forecast plant starts at 380 s and has no "
            "position loop. In DGEC, 41 m of the 100 m built up in the first 90 s, while the trimmed thrust was lifting "
            "the vehicle; with aiming that lean is cancelled from the first packet, apart from the start step.",
            "The start step: the body starts on the unaimed attitude, the trim away (about 1.5 deg). The DAP takes it "
            "in a few seconds; the hover plant's step response is given, but the flown step happens at braking "
            "thrust and mass.",
            "The filter passes the slow part of the gimbal's swings about the trim (to 0.7 deg from 380 s in DGEC), "
            "so the commanded attitude moves by that much; the plant includes this coupling for pitch and roll only.",
            "The run-to-run spread of the landing point is not forecast: DGEC minus DGE ranged +33 to +185 m in x "
            "with the same median rule; without the lean the spread should narrow, but the DAP's limit cycles still "
            "differ between the arms.",
            "As in all earlier forecasts: Init, the 40 m switch and contact come from the source arm's traces; the "
            "guidance's position term is left out.",
        ],
    }
    OUT.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    (E / "dgect_prediction.sha256").write_text(f"{sha} *dgect_prediction.json\n", encoding="utf-8")
    print("written", OUT, sha)
