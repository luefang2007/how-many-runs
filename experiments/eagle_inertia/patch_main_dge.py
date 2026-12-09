"""Add the trim gimbal's and the rate and AOS estimator's columns to the trace of apollo/main.py, for variants DGE and
DGEC only.

    python patch_main_dge.py <path to the WSL working copy's apollo/main.py>

Run by run_dge.sh on the working copy after each rsync; the repository's apollo/main.py is never changed. Columns
(from the lander's dge_state, lm_dap.DGE_NAMES): as patch_main_dg.py (gimbal_q_deg, gimbal_r_deg, dg_allowgts, and the
running counts dg_gts, dg_rcs, dg_timegmbl, dg_notallow), then the estimator against the truth: est_wp_dps, est_wq_dps,
est_wr_dps (OMEGAP, Q, R) and true_wp_dps, true_wq_dps, true_wr_dps (the body rates the DAP did not see); est_aq,
est_ar (AOSQ, AOSR, rad/s^2) and true_aq, true_ar (the gimbal's offset accelerations); traps_p, traps_q, traps_r
(trap corrections so far). DGEC also: trim_q_deg, trim_r_deg (the gimbal angles that put the thrust through the
centre of gravity at this mass)."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
if "_DGE_TRACE" in s or "_DG_TRACE" in s:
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
# EXPERIMENT (eagle_inertia, variant DGE): the trim gimbal's and the rate and AOS estimator's state in the trace.
_DGE_TRACE = os.environ.get("APOLLO_INERTIA_VARIANT", "") in ("DGE", "DGEC")
_DGEC_TRACE = os.environ.get("APOLLO_INERTIA_VARIANT", "") == "DGEC"
if _DGE_TRACE:
    TRACE_COLUMNS += ["gimbal_q_deg", "gimbal_r_deg", "dg_allowgts", "dg_gts", "dg_rcs", "dg_timegmbl", "dg_notallow",
                      "est_wp_dps", "est_wq_dps", "est_wr_dps", "true_wp_dps", "true_wq_dps", "true_wr_dps",
                      "est_aq", "est_ar", "true_aq", "true_ar", "traps_p", "traps_q", "traps_r"]
if _DGEC_TRACE:
    TRACE_COLUMNS += ["trim_q_deg", "trim_r_deg"]
''')
sub('''    if trace_path:
        read_names += ["lander.throttle", "lander.thrust"]
''', '''    if trace_path:
        read_names += ["lander.throttle", "lander.thrust"]
        if _DGE_TRACE:
            read_names += ["lander.dge_state"]
''')
sub('''    if trace_path and (post_step_calls - 1) % trace_every == 0:
        _trace_row(
''', '''    if trace_path and (post_step_calls - 1) % trace_every == 0:
        _dg_vals = {}
        if _DGE_TRACE:
            # OMEGA words at pi/4 rad/s, AOS high words at pi/2 rad/s^2 (lm_dap.LSB_RATE, LSB_JUV).
            _dg = np.asarray(reads["lander.dge_state"], dtype=np.float64)
            _w = math.degrees(math.pi / 4 / 16384)
            _a = math.pi / 2 / 16384
            _dg_vals = {"gimbal_q_deg": math.degrees(_dg[29]), "gimbal_r_deg": math.degrees(_dg[30]),
                        "dg_allowgts": _dg[16], "dg_gts": _dg[32], "dg_rcs": _dg[33], "dg_timegmbl": _dg[34],
                        "dg_notallow": _dg[35],
                        "est_wp_dps": _dg[40] * _w, "est_wq_dps": _dg[41] * _w, "est_wr_dps": _dg[42] * _w,
                        "true_wp_dps": math.degrees(_dg[64]), "true_wq_dps": math.degrees(_dg[65]),
                        "true_wr_dps": math.degrees(_dg[66]),
                        "est_aq": _dg[49] * _a, "est_ar": _dg[50] * _a, "true_aq": _dg[62], "true_ar": _dg[63],
                        "traps_p": _dg[59], "traps_q": _dg[60], "traps_r": _dg[61]}
            if _DGEC_TRACE:
                _dg_vals.update({"trim_q_deg": math.degrees(_dg[70]), "trim_r_deg": math.degrees(_dg[71])})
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
