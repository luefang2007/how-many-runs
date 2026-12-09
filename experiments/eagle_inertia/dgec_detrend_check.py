"""Does the pre-registered detrended ring still see the 33 s swing where it was? (arms A, W1.611, W2.5, D, DG, DGE)"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
E = Path(sys.argv[1]) / "experiments" / "eagle_inertia"
plan = pd.read_csv(E / "plan.csv")[["run_id", "meta.altimeter_bias_m", "meta.flight"]]
src = (E / "analyze_dap.py").read_text(encoding="utf-8")
ns = {"np": np, "pd": pd, "E": E, "plan": plan}
for name in ("extrema", "ring"):
    i = src.index(f"def {name}(")
    j = src.index("\ndef ", i + 5)
    exec(src[i:j], ns)
for arm in ("A", "W1.611", "W2.5", "D", "DG", "DGE"):
    if not (E / "results" / f"ei_{arm}" / "traces.csv").exists():
        print(arm, "no traces"); continue
    raw = ns["ring"](ns["extrema"](arm))
    det = ns["ring"](ns["extrema"](arm, detrend=True))
    ex = ns["extrema"](arm)
    print(f"{arm:7s} raw {raw} | detrended {det} | vx med 440 {np.median([r['vx_med_440'] for r in ex.values()]):+.4f}")
