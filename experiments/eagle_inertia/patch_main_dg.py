"""Add the trim gimbal's columns to the trace of apollo/main.py, for variant DG only.

    python patch_main_dg.py <path to the WSL working copy's apollo/main.py>

Run by run_dg.sh on the working copy after each rsync; the repository's apollo/main.py is never changed. Columns
(from the lander's dg_state, lm_dap.DG_NAMES): gimbal_q_deg, gimbal_r_deg, dg_allowgts, and the running counts
dg_gts and dg_rcs (Q,R passes), dg_timegmbl (TIMEGMBL calls), dg_notallow (axes NOTALLOW stopped)."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
if "_DG_TRACE" in s:
    sys.exit(f"already patched: {p}")
assert "\r\n" not in s


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)


sub('''    "ref_pitch_deg",
]
''', '''    "ref_pitch_deg",
]
# EXPERIMENT (eagle_inertia, variant DG): the trim gimbal's state in the trace.
_DG_TRACE = os.environ.get("APOLLO_INERTIA_VARIANT", "") == "DG"
if _DG_TRACE:
    TRACE_COLUMNS += ["gimbal_q_deg", "gimbal_r_deg", "dg_allowgts", "dg_gts", "dg_rcs", "dg_timegmbl", "dg_notallow"]
''')
sub('''    if trace_path:
        read_names += ["lander.throttle", "lander.thrust"]
''', '''    if trace_path:
        read_names += ["lander.throttle", "lander.thrust"]
        if _DG_TRACE:
            read_names += ["lander.dg_state"]
''')
sub('''    if trace_path and (post_step_calls - 1) % trace_every == 0:
        _trace_row(
''', '''    if trace_path and (post_step_calls - 1) % trace_every == 0:
        _dg_vals = {}
        if _DG_TRACE:
            _dg = np.asarray(reads["lander.dg_state"], dtype=np.float64)
            _dg_vals = {"gimbal_q_deg": math.degrees(_dg[29]), "gimbal_r_deg": math.degrees(_dg[30]),
                        "dg_allowgts": _dg[16], "dg_gts": _dg[32], "dg_rcs": _dg[33], "dg_timegmbl": _dg[34],
                        "dg_notallow": _dg[35]}
        _trace_row(
''')
sub('''                "ref_pitch_deg": truth_pitch_now,
            },
        )
''', '''                "ref_pitch_deg": truth_pitch_now,
                **_dg_vals,
            },
        )
''')
p.write_text(s, encoding="utf-8")
print("patched", p)
