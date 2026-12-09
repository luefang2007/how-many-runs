"""Extra numbers for DG_zh.md, after the flight (not part of the forecast).

    python -I dg_extra.py <how-many-runs root>

1. Tilt and |vx| after the 40 m switch, per arm (0 m bias, medians over the 48 descents of each flight's value): how
   large the attitude moves are where the gimbal flies alone.
2. On predict_dg.py's plant: 1-2.5 deg pitch sinusoids near the gimbal's omega_90, with the largest error and the
   jet-seconds per minute (do the jets help in the 2 deg range?).
RCS use by phase needs the full traces in WSL: late_rcs_wsl.py.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
E = ROOT / "experiments" / "eagle_inertia"
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
for arm in ("A", "W2.5", "D", "DG"):
    tr = pd.read_csv(E / "results" / f"ei_{arm}" / "traces.csv").merge(plan, on="run_id")
    tr = tr[(tr["meta.altimeter_bias_m"] == 0.0) & (tr.landed == 0)]
    rows = []
    for f, g in tr.groupby("meta.flight"):
        g = g.sort_values("t_s")
        b, c = g[g.t_s >= 425], g[g.t_s >= 440]
        rows.append((g.pitch_deg[(g.t_s >= 395) & (g.t_s < 425)].max(), b.pitch_deg.max(), b.pitch_deg.median(),
                     c.pitch_deg.max(), b.vx_mps.abs().max(), c.vx_mps.abs().max()))
    r = np.median(np.array(rows), axis=0)
    print(f"{arm:5s} tilt max 395-425 s {r[0]:5.2f} | after 425 s: max {r[1]:5.2f}, median {r[2]:5.2f} | after 440 s max "
          f"{r[3]:5.2f} deg | |vx| max after 425 s {r[4]:.3f}, after 440 s {r[5]:.3f} m/s")

sys.argv = [sys.argv[0], str(ROOT)]
sys.path.insert(0, str(E))
sys.dont_write_bytecode = True
import predict_dg as P  # noqa: E402

law = P.DgLaw()
for amp in (1.0, 1.5, 2.0, 2.5):
    out = []
    for w in (0.3, 0.38, 0.47, 0.6):
        period = 2 * np.pi / w
        t_end = max(5 * period, 40.0)
        T, Pp, _ = P.run_attitude(law, lambda t: math.radians(amp) * np.sin(w * t), t_end)
        g, ph = P.harmonic(T, Pp, w, t_end - 3 * period if 3 * period < t_end - 10 else 10.0)
        err = np.degrees(np.abs(Pp - math.radians(amp) * np.sin(w * T))).max()
        out.append(f"{w} rad/s: phase {np.degrees(ph):6.1f}, max err {err:.2f} deg, jets {law.jet_seconds / t_end * 60:.2f} s/min")
    print(f"sinusoid {amp} deg | " + " | ".join(out))
