"""Give the example guidance the DAP's gimbal angles and trace what it aims with (arm DGECT).

    python patch_main_aim.py <path to the WSL working copy's apollo/main.py>

Run by run_dgect.sh after patch_main_dge.py, on the working copy; the repository's apollo/main.py is never changed.
With APOLLO_GUIDANCE_AIM=1 the state packet to the controller carries two more f64s, the gimbal angles (rad,
lander.dge_state[29] Q and [30] R), and the controller's reply two more, the low-passed angles it aimed with (see
patch_controller_aim.py), traced as aim_q_deg and aim_r_deg. Without the variable nothing changes.
"""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
if "_GUIDANCE_AIM" in s:
    sys.exit(f"already patched: {p}")
assert "_DGE_TRACE" in s, "apply patch_main_dge.py first"
assert "\r\n" not in s


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)


sub('''if _DGEC_TRACE:
    TRACE_COLUMNS += ["trim_q_deg", "trim_r_deg"]
''', '''if _DGEC_TRACE:
    TRACE_COLUMNS += ["trim_q_deg", "trim_r_deg"]
# EXPERIMENT (eagle_inertia, arm DGECT): the guidance aims the thrust instead of the body axis, from the gimbal angles.
_GUIDANCE_AIM = os.environ.get("APOLLO_GUIDANCE_AIM", "") == "1"
if _GUIDANCE_AIM:
    TRACE_COLUMNS += ["aim_q_deg", "aim_r_deg"]


def _aim_vals() -> dict[str, float]:
    if not _GUIDANCE_AIM:
        return {}
    a = bridge.last_aim if bridge is not None else (math.nan, math.nan)
    return {"aim_q_deg": math.degrees(a[0]), "aim_r_deg": math.degrees(a[1])}
''')
sub('''        self.exchanges = 0
        self.timeouts = 0
''', '''        self.exchanges = 0
        self.timeouts = 0
        self.last_aim = (math.nan, math.nan)
''')
sub('''            float(state["ref_hdecel"]),
        )
        self.state_sock.sendto(payload, ("127.0.0.1", self.state_port))
''', '''            float(state["ref_hdecel"]),
        )
        if "gimbal_q" in state:
            payload += struct.pack("<2d", float(state["gimbal_q"]), float(state["gimbal_r"]))
        self.state_sock.sendto(payload, ("127.0.0.1", self.state_port))
''')
sub('''            raw, _ = self.command_sock.recvfrom(48)
            values = struct.unpack("<6d", raw[:48])
''', '''            raw, _ = self.command_sock.recvfrom(64)
            values = struct.unpack("<6d", raw[:48])
            if len(raw) >= 64:
                self.last_aim = struct.unpack("<2d", raw[48:64])
''')
sub('''    reads = ctx.component_batch_operation(reads=read_names)
''', '''    if _GUIDANCE_AIM and "lander.dge_state" not in read_names:
        read_names += ["lander.dge_state"]
    reads = ctx.component_batch_operation(reads=read_names)
''')
sub('''            "horizontal_gain": horizontal_gain,
        }
        if bridge is None:
''', '''            "horizontal_gain": horizontal_gain,
        }
        if _GUIDANCE_AIM:
            _gim = np.asarray(reads["lander.dge_state"], dtype=np.float64)
            state["gimbal_q"] = float(_gim[29])
            state["gimbal_r"] = float(_gim[30])
        if bridge is None:
''')
sub('''                **_dg_vals,
            },
''', '''                **_dg_vals,
                **_aim_vals(),
            },
''')
p.write_text(s, encoding="utf-8")
print("patched", p)
