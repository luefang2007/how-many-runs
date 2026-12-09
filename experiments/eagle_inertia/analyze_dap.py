"""The Luminary 099 DAP arms: flown against the forecast written before each flew.

    python -I analyze_dap.py <how-many-runs root> [arm] [prediction.json]

arm D (on/off RCS, trim gimbal off): dap_prediction.json; arm DG (with the trim gimbal): dg_prediction.json, plus the
gimbal from results/ei_DG/dg_stats.csv; arm DGE (DG with Luminary's rate and AOS estimator): dge_prediction.json, plus
the gimbal (dg_stats.csv) and the estimator against the truth (est_stats.csv); arm DGEC (DGE with Eagle's centre of
gravity off the thrust axis): dgec_prediction.json, as DGE plus the gimbal against the trim and the drift, with the
swing judged on v_x minus each flight's median v_x from 440 s to contact (ring_detrended; written before DGEC flew);
arm DGECT (DGEC with the example guidance aiming the thrust instead of the body axis): dgect_prediction.json, as DGEC
plus the filtered gimbal angles the guidance aimed with (dg_stats.csv) and the six rules written before it flew (the
landing point paired by run with DGE's).
The prediction's sha256 is checked against its .sha256 file first.
Same plan as the earlier arms (48 descents at 0 m and +1 m); the flown A, W and D arms are measured with the same code.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
ARM = sys.argv[2] if len(sys.argv) > 2 else "D"
E = ROOT / "experiments" / "eagle_inertia"
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight", "param.rcs_propellant_kg"]]
PRED = E / (sys.argv[3] if len(sys.argv) > 3 else
            {"DG": "dg_prediction.json", "DGE": "dge_prediction.json",
             "DGEC": "dgec_prediction.json", "DGECT": "dgect_prediction.json"}.get(ARM, "dap_prediction.json"))
_sha = hashlib.sha256(PRED.read_bytes()).hexdigest()
_rec = PRED.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
print(PRED.name, "written", json.loads(PRED.read_text(encoding="utf-8"))["written"], "| sha256",
      "matches" if _sha == _rec else f"MISMATCH {_sha} vs {_rec}")
pred = json.loads(PRED.read_text(encoding="utf-8"))


def load(arm):
    df = pd.read_csv(E / "results" / f"ei_{arm}" / "results.csv").merge(plan, on="run_id", how="left")
    df["soft"] = df.soft_landing.astype(str).str.lower() == "true"
    df["rcs_used"] = df["param.rcs_propellant_kg"] - df.rcs_fuel_remaining_kg
    return df


def extrema(arm, t0=410.0, detrend=False):
    """One |vx| peak per sign run after t0 (the first dropped), on the 0 m descents; with detrend, on vx minus the
    flight's median vx from 440 s to contact."""
    tr = pd.read_csv(E / "results" / f"ei_{arm}" / "traces.csv").merge(plan[["run_id", "meta.altimeter_bias_m", "meta.flight"]], on="run_id")
    out = {}
    for rid, g in tr.groupby("run_id"):
        if g["meta.altimeter_bias_m"].iloc[0] != 0.0:
            continue
        g = g[g.landed == 0].sort_values("t_s")
        t, vx = g.t_s.values, g.vx_mps.values
        late = vx[t >= 440.0]
        med440 = float(np.median(late)) if len(late) else 0.0
        if detrend:
            vx = vx - med440
        m = t >= t0
        tt, vv = t[m], vx[m]
        idx = np.where(np.diff(np.sign(vv)) != 0)[0]
        cuts = [0] + list(idx + 1) + [len(vv)]
        ext = []
        for i in range(len(cuts) - 1):
            if cuts[i + 1] - cuts[i] < 3:
                continue
            j = int(np.argmax(np.abs(vv[cuts[i]:cuts[i + 1]]))) + cuts[i]
            ext.append((float(tt[j]), float(vv[j])))
        out[int(g["meta.flight"].iloc[0])] = {"ext": ext[1:], "crossings": len(idx), "t": t, "vx": vx,
                                               "pitch": g.pitch_deg.values, "vx_med_440": med440}
    return out


def ring(ex, floor=0.0):
    sp, ra = [], []
    for r in ex.values():
        e = r["ext"]
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            if abs(v1) >= floor and abs(v2) >= floor:
                sp.append(t2 - t1)
                ra.append(abs(v2) / abs(v1))
    if not ra:
        return {"pairs": 0}
    lr = -np.log(np.median(ra))
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3),
            "zeta": round(float(lr / np.sqrt(np.pi ** 2 + lr ** 2)), 3)}


def summary(arm):
    df = load(arm)
    z0 = df[df["meta.altimeter_bias_m"] == 0.0].sort_values("meta.flight")
    z1 = df[df["meta.altimeter_bias_m"] == 1.0].sort_values("meta.flight")
    d = z1.horizontal_speed_mps.values - z0.horizontal_speed_mps.values
    row = {"arm": arm, "runs": len(df), "status": df.status.value_counts().to_dict(), "udp_timeouts": int(df.udp_timeouts.sum()),
           "fail_0": int((~z0.soft).sum()), "h_med_0": round(float(z0.horizontal_speed_mps.median()), 3),
           "h_max_0": round(float(z0.horizontal_speed_mps.max()), 3),
           "fail_1": int((~z1.soft).sum()), "h_med_1": round(float(z1.horizontal_speed_mps.median()), 3),
           "h_max_1": round(float(z1.horizontal_speed_mps.max()), 3),
           "dh_med": round(float(np.median(d)), 3), "dh_absmed": round(float(np.median(np.abs(d))), 3),
           "dh_range": [round(float(d.min()), 3), round(float(d.max()), 3)],
           "rcs_used_med": round(float(df.rcs_used.median()), 2), "rcs_used_range": [round(float(df.rcs_used.min()), 1), round(float(df.rcs_used.max()), 1)],
           "t_td_med": round(float(df.t_touchdown_s.median()), 2), "pitch_rmse_med": round(float(df.pitch_rmse_deg.median()), 3),
           "vtd_med": round(float(df.touchdown_speed_mps.median()), 3), "upright_min": round(float(df.upright_dot.min()), 4),
           "reasons": df.loc[~df.soft, "failure_reason"].astype(str).value_counts().head(3).to_dict()}
    rf = E / "results" / f"ei_{arm}" / "rcs_from_380.csv"
    if rf.exists():
        r380 = pd.read_csv(rf)
        row["rcs_from_380_med"] = round(float((r380.rcs_380_kg - r380.rcs_contact_kg).median()), 2)
    if (E / "results" / f"ei_{arm}" / "traces.csv").exists():
        ex = extrema(arm)
        row["ring_all"] = ring(ex)
        row["ring_floor_0.02"] = ring(ex, 0.02)
        row["crossings_med"] = float(np.median([r["crossings"] for r in ex.values()]))
        row["first_peak_med"] = round(float(np.median([abs(r["ext"][0][1]) for r in ex.values() if r["ext"]] or [0])), 3)
        # size of the late oscillation: median |vx| extremum after 425 s (past the first swing)
        late = [abs(v) for r in ex.values() for t, v in r["ext"] if t >= 425.0]
        row["late_extremum_med"] = round(float(np.median(late)), 3) if late else 0.0
        row["vx_med_440_med"] = round(float(np.median([r["vx_med_440"] for r in ex.values()])), 4)
        exd = extrema(arm, detrend=True)
        row["ring_detrended"] = ring(exd)
        row["crossings_detrended_med"] = float(np.median([r["crossings"] for r in exd.values()]))
        lated = [abs(v) for r in exd.values() for t, v in r["ext"] if t >= 425.0]
        row["late_extremum_detrended_med"] = round(float(np.median(lated)), 4) if lated else 0.0
        return row, ex, (z0, z1)
    return row, None, (z0, z1)


rowD, exD, (z0, z1) = summary(ARM)
print(json.dumps(rowD))
fc = pred["forecast"]
p0, p1 = np.array(fc["+0 m"]["per_flight"]), np.array(fc["+1 m"]["per_flight"])
print("forecast  fail", fc["+0 m"]["fail"], fc["+1 m"]["fail"], "| h med", fc["+0 m"]["h_median"], fc["+1 m"]["h_median"],
      "| dh med", fc["dh_median"], "| ring", fc["ring"], *(["| ring raw", fc["ring_raw"]] if "ring_raw" in fc else []))
print("flown     fail", rowD["fail_0"], rowD["fail_1"], "| h med", rowD["h_med_0"], rowD["h_med_1"], "| dh med", rowD["dh_med"],
      "| ring", rowD.get("ring_all"), "| ring detrended", rowD.get("ring_detrended"))
print("per-flight rms forecast vs flown: 0 m", round(float(np.sqrt(np.mean((p0 - z0.horizontal_speed_mps.values) ** 2))), 3),
      "+1 m", round(float(np.sqrt(np.mean((p1 - z1.horizontal_speed_mps.values) ** 2))), 3),
      "| per-flight correlation 0 m", round(float(np.corrcoef(p0, z0.horizontal_speed_mps.values)[0, 1]), 3))
print("RCS from 380 s to contact: forecast (U,V jets only)", fc["+0 m"].get("rcs_kg_from_380s_median"),
      "kg | flown (P, U, V)", rowD.get("rcs_from_380_med"), "kg | whole descent flown", rowD["rcs_used_med"], "kg")
print("late vx extremum median (after 425 s):", rowD.get("late_extremum_med"), "| forecast",
      fc["ring"].get("late_extremum_med"))
back = None
if "swing_rule" in pred or ARM == "DGECT":
    rg = (rowD.get("ring_detrended") if ARM in ("DGEC", "DGECT") else rowD.get("ring_all")) or {}
    back = rg.get("pairs", 0) > 0 and rg.get("period_s", 0) >= 25.0 and rg.get("ratio", 0) >= 0.2
    print("swing rule (written before flying):", "33 s swing BACK" if back else "no 33 s swing", "| flown ring", rg)
sens = pred.get("sensitivity_forecast")
if sens:
    print(f"sensitivity forecast (traces of {pred['sensitivity_traces_from']}): h med", sens["+0 m"]["h_median"],
          sens["+1 m"]["h_median"], "| h max", sens["+0 m"]["h_max"], sens["+1 m"]["h_max"], "| dh", sens["dh_median"],
          "| ring", sens["ring"])
if ARM in ("DG", "DGE", "DGEC", "DGECT"):
    st = pd.read_csv(E / "results" / f"ei_{ARM}" / "dg_stats.csv").merge(plan, on="run_id", how="left")
    st["gts_frac_380"] = (st.gts_c - st.gts_380) / ((st.gts_c - st.gts_380) + (st.rcs_c - st.rcs_380))
    st["gts_frac_all"] = st.gts_c / (st.gts_c + st.rcs_c)
    st["na_380"] = st.na_c - st.na_380
    st["tg_380n"] = st.tg_c - st.tg_380
    dg = {"gts_pass_fraction_from_380_med": round(float(st.gts_frac_380.median()), 3),
          "gts_pass_fraction_whole_med": round(float(st.gts_frac_all.median()), 3),
          "gimbal_max_from_380_deg_med": round(float(np.maximum(st.gq_max_380_deg, st.gr_max_380_deg).median()), 2),
          "gimbal_max_from_380_deg_max": round(float(np.maximum(st.gq_max_380_deg, st.gr_max_380_deg).max()), 2),
          "gimbal_q_rms_from_380_deg_med": round(float(st.gq_rms_380_deg.median()), 3),
          "gimbal_max_whole_deg_med": round(float(st.g_max_all_deg.median()), 2),
          "gimbal_max_whole_deg_max": round(float(st.g_max_all_deg.max()), 2),
          "gimbal_q_at_380_deg_absmed": round(float(st.gq_380_deg.abs().median()), 3),
          "timegmbl_from_380_med": float(st.tg_380n.median()), "notallow_from_380_total": int(st.na_380.sum()),
          "notallow_whole_total": int(st.na_c.sum()), "allowgts_frac_from_380_min": round(float(st.allow_frac_380.min()), 4),
          "allowgts_frac_whole_med": round(float(st.allow_frac_all.median()), 4), "runs": len(st)}
    rowD["dg"] = dg
    f0 = fc["+0 m"]
    print("gimbal flown  ", dg)
    print("gimbal forecast  GTS pass fraction", f0.get("gts_pass_fraction_median"), "| gimbal max", f0.get("gimbal_max_deg_median"),
          "deg | Q gimbal rms", f0.get("gimbal_q_rms_deg_median"), "deg (from 380 s, median over flights)")
if ARM in ("DGEC", "DGECT"):
    z = st[st["meta.altimeter_bias_m"] == 0.0]
    cg = {"trim_q_start_deg_med": round(float(st.trim_q_0_deg.median()), 4), "trim_r_start_deg_med": round(float(st.trim_r_0_deg.median()), 4),
          "trim_q_380_deg_med": round(float(st.trim_q_380_deg.median()), 4), "trim_q_contact_deg_med": round(float(st.trim_q_c_deg.median()), 4),
          "trim_r_contact_deg_med": round(float(st.trim_r_c_deg.median()), 4),
          "gimbal_off_trim_max_from_380_deg_med": round(float(np.maximum(st.gq_off_max_380_deg, st.gr_off_max_380_deg).median()), 3),
          "gimbal_off_trim_max_from_380_deg_max": round(float(np.maximum(st.gq_off_max_380_deg, st.gr_off_max_380_deg).max()), 3),
          "gimbal_q_off_trim_rms_from_380_deg_med": round(float(st.gq_off_rms_380_deg.median()), 4),
          "gimbal_r_off_trim_rms_from_380_deg_med": round(float(st.gr_off_rms_380_deg.median()), 4),
          "gimbal_off_trim_max_whole_deg_med": round(float(st.g_off_max_all_deg.median()), 3),
          "gimbal_q_off_trim_rms_whole_deg_med": round(float(st.gq_off_rms_all_deg.median()), 4),
          "vx_med_440_med": [round(float(z.vx_med_440.median()), 4), round(float(st[st["meta.altimeter_bias_m"] == 1.0].vx_med_440.median()), 4)],
          "vy_med_440_med": [round(float(z.vy_med_440.median()), 4), round(float(st[st["meta.altimeter_bias_m"] == 1.0].vy_med_440.median()), 4)],
          "vx_contact_med": round(float(st.vx_c.median()), 4), "vy_contact_med": round(float(st.vy_c.median()), 4),
          "vy_contact_range": [round(float(st.vy_c.min()), 4), round(float(st.vy_c.max()), 4)],
          "vy_at_380_med": round(float(st.vy_380.median()), 4), "runs": len(st)}
    rowD["cg"] = cg
    print("offset CG flown  ", cg)
    print("offset CG forecast  drift (closed form)", pred.get("drift_closed_form"), "| vx, vy median from 440 s",
          f0.get("vx_after_440s_median"), f0.get("vy_after_440s_median"), "| gimbal off trim max",
          f0.get("gimbal_off_trim_max_deg_median"), "deg, Q rms", f0.get("gimbal_q_off_trim_rms_deg_median"), "deg")
if ARM == "DGECT":
    aim = {"aim_nan_rows_total": int(st.aim_nan_rows.sum()), "aim_nan_rows_max": int(st.aim_nan_rows.max()),
           "aim_off_trim_max_from_380_deg_med": round(float(st.aim_off_trim_max_380_deg.median()), 4),
           "aim_off_trim_max_from_380_deg_max": round(float(st.aim_off_trim_max_380_deg.max()), 4),
           "aim_off_trim_max_whole_deg_med": round(float(st.aim_off_trim_max_all_deg.median()), 4),
           "aim_q_off_trim_rms_whole_deg_med": round(float(st.aim_q_off_trim_rms_all_deg.median()), 4),
           "gq_minus_aim_mean_from_440_deg_med": round(float(st.gq_minus_aim_mean_440_deg.median()), 4),
           "gr_minus_aim_mean_from_440_deg_med": round(float(st.gr_minus_aim_mean_440_deg.median()), 4),
           "pitch_med_440_full_traces_deg_med": round(float(st.pitch_med_440_deg.median()), 4), "runs": len(st)}
    rowD["aim"] = aim
    print("aim flown  ", aim)
    print("aim forecast  ", {b: fc[b].get("aim") for b in ("+0 m", "+1 m")})
    # The rules written before flying (dgect_prediction.json "rules").
    me, base = load(ARM).set_index("run_id"), load("DGE").set_index("run_id")
    dx = (me.td_x_m - base.td_x_m.reindex(me.index)).dropna()
    dy = (me.td_y_m - base.td_y_m.reindex(me.index)).dropna()
    trl = pd.read_csv(E / "results" / f"ei_{ARM}" / "traces.csv")
    p440 = trl[(trl.landed == 0) & (trl.t_s >= 440.0)].groupby("run_id").pitch_deg.median()
    vxm, vym = float(st.vx_med_440.median()), float(st.vy_med_440.median())
    a380 = float(st.aim_off_trim_max_380_deg.median())
    rules = {
        "R1 drift": {"vx_med_440_median": round(vxm, 4), "vy_med_440_median": round(vym, 4),
                     "pass": abs(vxm) <= 0.03 and abs(vym) <= 0.02},
        "R2 touchdown": {"soft": int(me.soft.sum()), "runs": len(me), "h_med": [rowD["h_med_0"], rowD["h_med_1"]],
                         "pass": bool(me.soft.all()) and rowD["h_med_0"] <= 0.03 and rowD["h_med_1"] <= 0.03},
        "R3 landing point": {"paired_runs": len(dx), "dx_median_m": round(float(dx.median()), 2),
                             "dy_median_m": round(float(dy.median()), 2),
                             "dx_range_m": [round(float(dx.min()), 1), round(float(dx.max()), 1)],
                             "dy_range_m": [round(float(dy.min()), 1), round(float(dy.max()), 1)],
                             "pass": abs(float(dx.median())) <= 10.0 and abs(float(dy.median())) <= 5.0},
        "R4 hover tilt": {"pitch_440_median_deg": round(float(p440.median()), 3), "runs": len(p440),
                          "DGEC": 1.567, "pass": abs(float(p440.median()) - 1.567) <= 0.1},
        "R5 filter": {"aim_off_trim_max_380_median_deg": round(a380, 4), "pass": a380 < 0.1},
        "R6 swing": {"back": back, "pass (not back)": back is False},
    }
    rowD["rules"] = rules
    for k, v in rules.items():
        print("rule", k, v)
if ARM in ("DGE", "DGEC", "DGECT"):
    es = pd.read_csv(E / "results" / f"ei_{ARM}" / "est_stats.csv")
    deg = 180.0 / np.pi
    tq = (es.traps_q_c - es.traps_q_380) + (es.traps_r_c - es.traps_r_380)
    est = {"omegaq_err_rms_from_380_dps_med": round(float(es.wq_err_rms_380.median()), 4),
           "omegaq_err_max_from_380_dps_med": round(float(es.wq_err_max_380.median()), 3),
           "omegaq_err_max_from_380_dps_max": round(float(es.wq_err_max_380.max()), 3),
           "omegar_err_rms_from_380_dps_med": round(float(es.wr_err_rms_380.median()), 4),
           "omegap_err_rms_from_380_dps_med": round(float(es.wp_err_rms_380.median()), 4),
           "omegaq_err_rms_whole_dps_med": round(float(es.wq_err_rms_all.median()), 4),
           "aosq_err_rms_from_380_dps2_med": round(float(es.aq_err_rms_380.median() * deg), 4),
           "aosq_true_rms_from_380_dps2_med": round(float(es.aq_true_rms_380.median() * deg), 4),
           "aosr_err_rms_from_380_dps2_med": round(float(es.ar_err_rms_380.median() * deg), 4),
           "aosq_err_rms_whole_dps2_med": round(float(es.aq_err_rms_all.median() * deg), 4),
           "traps_qr_from_380_med": float(tq.median()), "traps_whole_med": [float(es.traps_p_c.median()),
                                                                           float(es.traps_q_c.median()),
                                                                           float(es.traps_r_c.median())],
           "runs": len(es)}
    rowD["est"] = est
    f0 = fc["+0 m"]
    print("estimator flown  ", est)
    print("estimator forecast  OMEGAQ error rms", f0.get("omegaq_err_rms_dps_median"), "deg/s, max",
          f0.get("omegaq_err_max_dps_median"), "deg/s | AOSQ error rms", f0.get("aosq_err_rms_dps2_median"),
          "deg/s2 | Q+R traps", f0.get("traps_qr_median"), "(from 380 s, median over flights)")
for arm in [a for a in ("A", "W2.5", "W4.2", "W6.3", "D", "DG", "DGE", "DGEC") if a != ARM]:
    if arm == "DGE" and ARM not in ("DGEC", "DGECT"):
        continue
    if arm == "DGEC" and ARM != "DGECT":
        continue
    r, _, _ = summary(arm)
    print(f"reference {arm:5s} h med {r['h_med_0']} / {r['h_med_1']}, dh {r['dh_med']}, ring {r['ring_all']}, rcs {r['rcs_used_med']} kg, "
          f"pitch rmse {r['pitch_rmse_med']}, t_td {r['t_td_med']}, late extremum {r.get('late_extremum_med')}"
          + (f", ring detrended {r.get('ring_detrended')}, vx med 440 {r.get('vx_med_440_med')}"
             if ARM in ("DGEC", "DGECT") else ""))
if exD:
    r = exD.get(7)
    if r is not None:
        m = r["t"] >= 400
        t, vx, p = r["t"][m], r["vx"][m], r["pitch"][m]
        pick = np.arange(0, len(t), max(1, int(round(5 / np.median(np.diff(t))))))
        print("flight 7 vx   ", " ".join(f"{vx[i]:+.2f}" for i in pick))
        print("flight 7 tilt ", " ".join(f"{p[i]:.1f}" for i in pick))
(E / f"dap_flown_{ARM}.json").write_text(json.dumps(rowD, indent=1), encoding="utf-8")
