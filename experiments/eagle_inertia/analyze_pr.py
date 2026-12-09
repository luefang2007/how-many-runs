"""Arm PR (sim_pr.py: Eagle's moments of inertia per kg at landing, times the mass), flown against its forecast
(pr_prediction.json, written first).

    python -I analyze_pr.py <how-many-runs root>      (pr_analysis.txt is what it printed)

Reads results/ei_base, ei_A, ei_PR (the 48 replay descents at 0 and +1 m; traces for the swing), ei_A_sweep,
ei_PR_sweep and the shipped sweep (results/altimeter at the root), and the example's own campaign: results/upstream_stock
at the root (shipped, 30 runs), pr_stock30, pr_stock300 and ship_stock300 (the shipped sim on pr_stock300's plan).
Unpack the traces first (gunzip -k, as the README says).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
R = E / "results"
pred = json.loads((E / "pr_prediction.json").read_text(encoding="utf-8"))
print("forecast pr_prediction.json, written", pred["written"], "sha256",
      hashlib.sha256((E / "pr_prediction.json").read_bytes()).hexdigest()[:16])
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight", "param.rcs_propellant_kg"]]


def soft(df):
    return df.soft_landing.astype(str).str.lower() == "true"


def load(arm):
    df = pd.read_csv(R / f"ei_{arm}" / "results.csv").merge(plan, on="run_id", how="left")
    df["soft"] = soft(df)
    df["rcs_used"] = df["param.rcs_propellant_kg"] - df.rcs_fuel_remaining_kg
    return df


def extrema(arm, t0=410.0):
    """As analyze_bandwidth.py: per 0 m flight, the extremes of vx between sign changes from t0 on, the first dropped."""
    tr = pd.read_csv(R / f"ei_{arm}" / "traces.csv").merge(plan[["run_id", "meta.altimeter_bias_m", "meta.flight"]],
                                                           on="run_id")
    out = {}
    for rid, g in tr.groupby("run_id"):
        if g["meta.altimeter_bias_m"].iloc[0] != 0.0:
            continue
        g = g[g.landed == 0].sort_values("t_s")
        t, vx = g.t_s.values, g.vx_mps.values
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
        out[int(g["meta.flight"].iloc[0])] = ext[1:]
    return out


def ring(ex):
    sp, ra = [], []
    for e in ex.values():
        for (t1, v1), (t2, v2) in zip(e, e[1:]):
            sp.append(t2 - t1)
            ra.append(abs(v2) / abs(v1))
    return {"pairs": len(ra), "period_s": round(2 * float(np.median(sp)), 1), "ratio": round(float(np.median(ra)), 3)}


print("\n== replay: the 48 descents at 0 m and +1 m ==")
arms = {}
for arm in ["base", "A", "PR"]:
    df = load(arm)
    z0 = df[df["meta.altimeter_bias_m"] == 0.0].sort_values("meta.flight").reset_index(drop=True)
    z1 = df[df["meta.altimeter_bias_m"] == 1.0].sort_values("meta.flight").reset_index(drop=True)
    d = z1.horizontal_speed_mps.values - z0.horizontal_speed_mps.values
    arms[arm] = (z0, z1)
    row = {"arm": arm, "runs": len(df), "status": df.status.value_counts().to_dict(),
           "udp_timeouts": int(df.udp_timeouts.sum()), "min_udp_exchanges": int(df.udp_exchanges.min()),
           "fail": [int((~z0.soft).sum()), int((~z1.soft).sum())],
           "h_med": [round(float(z0.horizontal_speed_mps.median()), 3), round(float(z1.horizontal_speed_mps.median()), 3)],
           "h_max": [round(float(z0.horizontal_speed_mps.max()), 3), round(float(z1.horizontal_speed_mps.max()), 3)],
           "dh_med": round(float(np.median(d)), 3), "dh_absmax": round(float(np.abs(d).max()), 3),
           "dh_range": [round(float(d.min()), 3), round(float(d.max()), 3)],
           "v_td_med": round(float(df.touchdown_speed_mps.median()), 3),
           "rcs_used_med_kg": round(float(df.rcs_used.median()), 2),
           "rcs_used_range_kg": [round(float(df.rcs_used.min()), 2), round(float(df.rcs_used.max()), 2)],
           "dps_left_med_kg": round(float(df.fuel_remaining_kg.median()), 1),
           "pitch_rmse_med_deg": round(float(df.pitch_rmse_deg.median()), 3),
           "traj_rmse_med_m": round(float(df.traj_rmse_m.median()), 2),
           "t_td_med_s": round(float(df.t_touchdown_s.median()), 2)}
    if (R / f"ei_{arm}" / "traces.csv").exists():
        row["swing"] = ring(extrema(arm))
    print(json.dumps(row))
for a, b in [("PR", "A")]:
    for k, lab in ((0, "0 m"), (1, "+1 m")):
        dd = arms[a][k].horizontal_speed_mps.values - arms[b][k].horizontal_speed_mps.values
        dt = arms[a][k].t_touchdown_s.values - arms[b][k].t_touchdown_s.values
        print(f"{a} - {b} at {lab}: touchdown horizontal speed median {np.median(dd):+.4f}, max |{np.abs(dd).max():.4f}| m/s, "
              f"{int((np.abs(dd) <= 0.03).sum())} of {len(dd)} within 0.03; touchdown time median {np.median(dt):+.3f} s "
              f"(range {dt.min():+.3f} to {dt.max():+.3f})")
print("forecast:", json.dumps(pred["forecast"]["replay"]))

print("\n== sweep: the 48 descents at 21 altimeter errors from -8 to +8 m ==")
for name, path in [("shipped", ROOT / "results" / "altimeter"), ("A", R / "ei_A_sweep"), ("PR", R / "ei_PR_sweep")]:
    df = pd.read_csv(path / "results.csv")
    df["soft"] = soft(df)
    by = df.groupby("altimeter_bias_m").soft.apply(lambda s: int((~s).sum()))
    worst = df.loc[df.horizontal_speed_mps.idxmax()]
    print(f"{name:8s} runs {len(df)}, status {df.status.value_counts().to_dict()}, fail {int((~df.soft).sum())}; "
          f"fastest touchdown {worst.horizontal_speed_mps:.3f} m/s at {worst.altimeter_bias_m:+g} m; "
          f"min udp exchanges {int(df.udp_exchanges.min())}, udp timeouts {int(df.udp_timeouts.sum())}")
    print("   failures by error:", {f"{k:+g}": v for k, v in by.items() if v})
print("forecast:", json.dumps(pred["forecast"]["sweep"]))

print("\n== the example's own campaign (spec.toml), from elodin trees that differ only in sim.py ==")


def stock(path):
    df = pd.read_csv(path / "results.csv").merge(pd.read_csv(path / "plan.csv"), on="run_id", how="left")
    df["soft"] = soft(df)
    df["rcs_used"] = df["param.rcs_propellant_kg"] - df.rcs_fuel_remaining_kg
    return df


def describe(name, df):
    s = json.loads(((df.attrs.get("path")) / "summary.json").read_text()) if df.attrs.get("path") else {}
    print(f"{name:14s} runs {len(df)}, status {df.status.value_counts().to_dict()}, soft {int(df.soft.sum())}, "
          f"horizontal at touchdown median {df.horizontal_speed_mps.median():.3f} max {df.horizontal_speed_mps.max():.3f}, "
          f"vertical median {df.touchdown_speed_mps.median():.3f} max {df.touchdown_speed_mps.max():.3f} m/s; "
          f"RCS used median {df.rcs_used.median():.1f} kg ({df.rcs_used.min():.1f}-{df.rcs_used.max():.1f}); "
          f"DPS left min {df.fuel_remaining_kg.min():.1f} kg; pitch RMSE median {df.pitch_rmse_deg.median():.2f} deg; "
          f"altitude RMSE median {df.traj_rmse_m.median():.1f} m; downrange miss median {df.downrange_miss_m.median():.1f} m")
    if s:
        print(f"{'':14s} summary.json: passed {s.get('passed')}, failed {s.get('failed')}, invalid {s.get('invalid')}")


for name, path in [("shipped 30", ROOT / "results" / "upstream_stock"), ("PR 30", R / "pr_stock30"),
                   ("shipped 300", R / "ship_stock300"), ("PR 300", R / "pr_stock300")]:
    df = stock(path)
    df.attrs["path"] = path
    describe(name, df)
    if "30" in name and "300" not in name:
        print(f"{'':14s} plan sha256 {hashlib.sha256((path / 'plan.csv').read_bytes()).hexdigest()[:16]}")
s30 = stock(ROOT / "results" / "upstream_stock")
p30 = stock(R / "pr_stock30")
same = (s30.sort_values("run_id")[[c for c in s30 if c.startswith("param.")]].values
        == p30.sort_values("run_id")[[c for c in s30 if c.startswith("param.")]].values).all()
print("the PR's 30 runs have the shipped record's parameters:", bool(same))

sh, pr = stock(R / "ship_stock300"), stock(R / "pr_stock300")
pcols = [c for c in pr if c.startswith("param.")]
assert (sh.sort_values("run_id")[pcols].values == pr.sort_values("run_id")[pcols].values).all(), "plans differ"
ag = sh["param.attitude_gain"]
print(f"shipped 300: fail {int((~sh.soft).sum())}; failing gains {ag[~sh.soft].min():.4f}-{ag[~sh.soft].max():.4f}; "
      f"landing gains {ag[sh.soft].min():.4f}-{ag[sh.soft].max():.4f}")
rule = ag < 0.0372
near = (ag - 0.0372).abs() < 0.0005
print(f"   rule (fail iff attitude_gain < 0.0372): {int((rule == ~sh.soft).sum())} of 300 as forecast; "
      f"misses {int((rule != ~sh.soft).sum())}, of which within 0.0005 of 0.0372: {int(((rule != ~sh.soft) & near).sum())}")
print(f"   reasons: {sh.loc[~sh.soft, 'failure_reason'].astype(str).value_counts().to_dict()}")
print(f"PR 300: fail {int((~pr.soft).sum())}; fastest horizontal touchdown {pr.horizontal_speed_mps.max():.3f} m/s "
      f"(attitude_gain {pr.loc[pr.horizontal_speed_mps.idxmax(), 'param.attitude_gain']:.4f})")
n = len(pr)
k = int(pr.soft.sum())
if k == n:
    print(f"   all {n} landed: one-sided 95% lower bound on the landing rate {0.05 ** (1 / n):.4f}")
lo = pr["param.attitude_gain"] < 0.0372
print(f"   PR on the {int(lo.sum())} low-gain samples: horizontal median {pr.horizontal_speed_mps[lo].median():.3f}, "
      f"max {pr.horizontal_speed_mps[lo].max():.3f}; on the rest: median {pr.horizontal_speed_mps[~lo].median():.3f}, "
      f"max {pr.horizontal_speed_mps[~lo].max():.3f} m/s")
print("forecast:", json.dumps(pred["forecast"]["stock30"]), json.dumps(pred["forecast"]["stock300"]))
