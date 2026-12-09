"""Why the DGEC forecast has twice DGE's trap corrections: the crossrange loop (roll moves), or the offset?"""
import sys
from pathlib import Path
ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "experiments" / "eagle_inertia"))
sys.dont_write_bytecode = True
sys.argv = [sys.argv[0], str(ROOT)]
import numpy as np
import predict_dgec as C
P = C.P
tr = P.traces("ei_DGE")
out = {}
for name, law, fly in (("DGE law, DGE plant (pitch only)", P.DgeLaw(P.M_TD, 1.0), P.fly),
                       ("DGE law, crossrange loop added", P.DgeLaw(P.M_TD, 1.0), C.fly),
                       ("DGEC law, crossrange loop (the forecast)", C.DgecLaw(C.M_TD, 1.0), C.fly)):
    q, r = [], []
    for f in range(48):
        fly(tr[f], law, 0.0)
        q.append(law.dap.est.traps[1]); r.append(law.dap.est.traps[2])
    print(f"{name:42s} Q traps median {np.median(q):5.1f}, R {np.median(r):5.1f}, Q+R {np.median(np.add(q, r)):5.1f}")
