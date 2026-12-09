"""Records for figures/swing.html: is the 33 s swing in horizontal speed the lunar module's?

    python -I figure_data_swing.py <how-many-runs root>

Twelve arms of 96 flights (the 48 replay descents, each at 0 m and at +1 m altimeter error), in the order the page
draws them: as shipped (ei_base); Eagle's inertia with the shipped gains (ei_A); Eagle's inertia with the PD loop
retuned to 1.25, 1.611, 2.5, 4.2 and 6.3 times the shipped natural frequency at the shipped damping (ei_W*); and the
Luminary 099 attitude control in five steps (ei_D, ei_DG, ei_DGE, ei_DGEC, ei_DGECT). ei_B is left out.

Per arm it writes
  strands     the 48 error-free descents' horizontal speed from T0 to touchdown: every fourth trace sample (2 Hz,
              on the traces' own clock), then the touchdown itself from results.csv
  touchdowns  all 96 flights: descent, altimeter error, touchdown time, horizontal speed at touchdown, landed or not
  swing       measured as analyze_dap.py and analyze_bandwidth.py do: on the error-free descents, one |v_x| peak per
              sign run after 410 s (runs of 3 samples or more, the first peak dropped), the period twice the median
              spacing of successive peaks and the ratio the median of |peak| over the |peak| before; for the arms with
              Eagle's centre of gravity (DGEC, DGECT) on v_x minus each flight's median v_x from 440 s to contact,
              which is what their reports use
  medians     horizontal speed at touchdown per altimeter error, the failures, the drift of DGEC
and checks every count and every figure the experiment's reports print (analysis.txt, bandwidth_flown.json, the
DAP reports), printing each against what it found; a difference is printed, not forced.
Writes figures/data_swing.js (window.RECORDS).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
OUT = ROOT / "figures" / "data_swing.js"

ARMS = [  # key, family: the example's PD loop or Luminary 099's attitude control
    ("base", "pd"), ("A", "pd"), ("W1.25", "pd"), ("W1.611", "pd"), ("W2.5", "pd"), ("W4.2", "pd"), ("W6.3", "pd"),
    ("D", "dap"), ("DG", "dap"), ("DGE", "dap"), ("DGEC", "dap"), ("DGECT", "dap"),
]
DETREND = {"DGEC", "DGECT"}
LIMIT = 1.0          # m/s, the example's horizontal speed limit at touchdown (as figure_data_sweep.py); checked below
T_SWING = 410.0      # s, where the reports start looking for peaks
T0 = 418.0           # s, where the page's strands start: every arm is past the braking and under 1.3 m/s
STEP = 4             # every fourth sample of the 8 Hz traces
DT = 0.125

# what the reports print, for the comparison only (period s, ratio, touchdown medians 0 m / +1 m)
REPORTED = {
    "base": (33.2, .681, .712, 1.095), "A": (34.5, .402, .322, .348), "W1.25": (29.2, .543, .021, .243),
    "W1.611": (25.5, .405, .110, .095), "W2.5": (20.8, .205, .001, .000), "W4.2": (19.2, .04, .0, .0),
    "W6.3": (None, None, .0, .0), "D": (12.0, .994, .054, .052), "DG": (None, None, .0008, None),
    "DGE": (None, None, .008, .007), "DGEC": (None, None, .182, .181), "DGECT": (None, None, .006, .007),
}

plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
bandwidth = {r["arm"]: r for r in json.loads((E / "bandwidth_flown.json").read_text(encoding="utf-8"))}


def extrema(tr, detrend):
    """Per error-free descent: its |v_x| peaks after T_SWING as (t, v), the first dropped (analyze_dap.extrema)."""
    out = {}
    for _, g in tr[tr["meta.altimeter_bias_m"] == 0.0].groupby("run_id"):
        g = g[g.landed == 0].sort_values("t_s")
        t, vx = g.t_s.values, g.vx_mps.values
        late = vx[t >= 440.0]
        med440 = float(np.median(late)) if len(late) else 0.0
        if detrend:
            vx = vx - med440
        m = t >= T_SWING
        tt, vv = t[m], vx[m]
        idx = np.where(np.diff(np.sign(vv)) != 0)[0]
        cuts = [0] + list(idx + 1) + [len(vv)]
        ext = []
        for i in range(len(cuts) - 1):
            if cuts[i + 1] - cuts[i] < 3:
                continue
            j = int(np.argmax(np.abs(vv[cuts[i]:cuts[i + 1]]))) + cuts[i]
            ext.append((float(tt[j]), float(vv[j])))
        out[int(g["meta.flight"].iloc[0])] = {"ext": ext[1:], "vx_med_440": med440}
    return out


def ring(ex):
    sp, ra = [], []
    for r in ex.values():
        e = r["ext"]
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            sp.append(t2 - t1)
            ra.append(abs(v2) / abs(v1))
    if not ra:
        return None
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3)}


def peaks(ex, n=3):
    """The median time and |v_x| of each descent's first n peaks (only where every descent has it)."""
    out = []
    for k in range(n):
        got = [r["ext"][k] for r in ex.values() if len(r["ext"]) > k]
        if len(got) < len(ex):
            break
        out.append([round(float(np.median([p[0] for p in got])), 2), round(float(np.median([abs(p[1]) for p in got])), 3)])
    return out


arms, rows = [], []
for key, family in ARMS:
    d = E / "results" / f"ei_{key}"
    res = pd.read_csv(d / "results.csv").merge(plan, on="run_id", how="left")
    if len(res) != 96 or res["meta.flight"].isna().any():
        raise SystemExit(f"{key}: {len(res)} flights, or one not in the plan")
    res["soft"] = res.soft_landing.astype(str).str.lower() == "true"
    for e in (0.0, 1.0):
        s = res[res["meta.altimeter_bias_m"] == e]
        if sorted(s["meta.flight"]) != list(range(48)):
            raise SystemExit(f"{key}: the flights at {e} m are not the 48 descents once each")
    if (res.status != "ok").any() or res.udp_timeouts.sum():
        raise SystemExit(f"{key}: a flight did not run cleanly")
    over = res.horizontal_speed_mps > LIMIT
    if (~res.soft & ~over).any():
        raise SystemExit(f"{key}: a flight failed without being over the horizontal speed limit")
    if (res.soft & over).any():
        raise SystemExit(f"{key}: a flight landed over the horizontal speed limit")

    tr = pd.read_csv(d / "traces.csv").merge(plan, on="run_id")
    ex = extrema(tr, key in DETREND)
    sw = ring(ex)
    pk = peaks(ex)

    strands = []
    for _, g in tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)].groupby("run_id"):
        g = g.sort_values("t_s")
        k = np.rint((g.t_s.values - g.t_s.values[0]) / DT).astype(int)
        if np.any(np.diff(k) != 1):
            raise SystemExit(f"{key}: a trace skips a sample")
        g = g[(g.t_s >= T0) & (np.rint((g.t_s - T0) / DT).astype(int) % STEP == 0)]
        r = res[res.run_id == g.run_id.iloc[0]].iloc[0]
        if r.t_touchdown_s < g.t_s.values[-1]:
            raise SystemExit(f"{key}: touchdown before the trace's last airborne sample")
        strands.append({"f": int(r["meta.flight"]), "t0": round(float(g.t_s.values[0]), 3),
                        "v": [round(float(x), 4) for x in g.horizontal_speed_mps.values],
                        "td": [round(float(r.t_touchdown_s), 3), round(float(r.horizontal_speed_mps), 4)]})
    strands.sort(key=lambda s: s["f"])
    t0s = {s["t0"] for s in strands}
    if len(t0s) != 1:
        raise SystemExit(f"{key}: the strands start at {t0s}")

    touchdowns = [{"f": int(r["meta.flight"]), "e": float(r["meta.altimeter_bias_m"]), "t": round(float(r.t_touchdown_s), 3),
                   "hs": round(float(r.horizontal_speed_mps), 6), "ok": bool(r.soft)}
                  for _, r in res.sort_values(["meta.altimeter_bias_m", "meta.flight"]).iterrows()]
    z0, z1 = res[res["meta.altimeter_bias_m"] == 0.0], res[res["meta.altimeter_bias_m"] == 1.0]
    late = [float(np.median(g[g.t_s >= 440.0].horizontal_speed_mps)) for _, g in
            tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)].groupby("run_id")]
    arm = {
        "key": key, "family": family, "strands": strands, "touchdowns": touchdowns,
        "swing": sw, "peaks": pk, "detrended": key in DETREND,
        "h_med": [round(float(z0.horizontal_speed_mps.median()), 6), round(float(z1.horizontal_speed_mps.median()), 6)],
        "h_max": round(float(res.horizontal_speed_mps.max()), 4),
        "fail": [int((~z0.soft).sum()), int((~z1.soft).sum())],
        "t_td_med": [round(float(z0.t_touchdown_s.median()), 2), round(float(z1.t_touchdown_s.median()), 2)],
        "hs_after_440_med": round(float(np.median(late)), 4),
        "vx_med_440_med": round(float(np.median([r["vx_med_440"] for r in ex.values()])), 4),
    }
    if family == "pd":
        b = bandwidth[key]
        arm["omega_n"], arm["zeta"] = b["omega_n"], b["zeta_att"]
        if sw and b.get("ring_all", {}).get("pairs") and (sw["period_s"], sw["ratio"]) != (b["ring_all"]["period_s"], b["ring_all"]["ratio"]):
            print(f"  {key}: swing {sw} differs from bandwidth_flown.json {b['ring_all']}")
    arms.append(arm)

    rp = REPORTED[key]
    rows.append(f"{key:7s} swing {('%.1f s / %.3f' % (sw['period_s'], sw['ratio'])) if sw else 'none':>16s} "
                f"(reported {('%s s / %s' % rp[:2]) if rp[0] else 'none / not given'}) | "
                f"touchdown median {arm['h_med'][0]:.4f} / {arm['h_med'][1]:.4f} (reported {rp[2]} / {rp[3]}) | "
                f"failed {arm['fail'][0]}/48 at 0 m, {arm['fail'][1]}/48 at +1 m | "
                f"touchdown {arm['t_td_med'][0]} / {arm['t_td_med'][1]} s | peaks {pk} | "
                f"hs after 440 {arm['hs_after_440_med']} | vx after 440 {arm['vx_med_440_med']}")

for r in rows:
    print(r)

OUT.write_text("window.RECORDS = " + json.dumps({
    "limit": LIMIT, "t0": T0, "dt": STEP * DT, "t_swing": T_SWING, "arms": arms,
    "sources": {"results": "experiments/eagle_inertia/results/ei_<arm>/{results,traces}.csv",
                "omega_n": "experiments/eagle_inertia/bandwidth_flown.json"},
}, separators=(",", ":")) + ";\n", encoding="utf-8")
print("wrote", OUT, f"{OUT.stat().st_size / 1024:.0f} KB:", len(arms), "arms,", sum(len(a["strands"]) for a in arms), "strands,",
      sum(len(a["touchdowns"]) for a in arms), "touchdowns")
