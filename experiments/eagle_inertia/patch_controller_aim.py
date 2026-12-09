"""Let the example guidance aim the thrust instead of the body axis (arm DGECT).

    python patch_controller_aim.py <path to the WSL working copy's apollo/controller/src/main.rs>

Run by run_dgect.sh on the working copy after each rsync; the repository's controller is never changed. With
APOLLO_GUIDANCE_AIM=1 (and a state packet carrying the DAP's gimbal angles, see patch_main_aim.py) the guidance
low-pass filters the gimbal angles (time constant APOLLO_GUIDANCE_AIM_TAU_S, default 20 s) and turns the attitude
command so that the thrust, T (-sin gq, sin gr, c) in body axes, points along the desired acceleration instead of the
body z axis. It then replies with two more f64s (the filtered angles, rad) for the trace. Without the variable, or
without the gimbal in the packet, the guidance is upstream's. `apollo-lander-controller --selftest` checks the aiming
on a grid of directions and gimbal angles and exits.
"""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
if "STATE_F64S_AIM" in s:
    sys.exit(f"already patched: {p}")
assert "\r\n" not in s


def sub(old, new):
    global s
    assert s.count(old) == 1, old[:70]
    s = s.replace(old, new)


sub("""const COMMAND_F64S: usize = 6;
""", """const COMMAND_F64S: usize = 6;
// EXPERIMENT (eagle_inertia, arm DGECT; patched into the WSL working copy only): with APOLLO_GUIDANCE_AIM=1 the state
// packet carries the DAP's gimbal angles (two more f64s) and the guidance aims the thrust instead of the body axis.
const STATE_F64S_AIM: usize = 22;
""")
sub("""    ref_hdecel: f64,
}
""", """    ref_hdecel: f64,
    time_s: f64,
    gimbal: Option<[f64; 2]>,
}
""")
sub("""    if bytes.len() < STATE_F64S * 8 {
        return None;
    }
    let mut values = [0.0_f64; STATE_F64S];
    for (idx, value) in values.iter_mut().enumerate() {
""", """    if bytes.len() < STATE_F64S * 8 {
        return None;
    }
    let count = if bytes.len() >= STATE_F64S_AIM * 8 { STATE_F64S_AIM } else { STATE_F64S };
    let mut values = [0.0_f64; STATE_F64S_AIM];
    for (idx, value) in values.iter_mut().take(count).enumerate() {
""")
sub("""        ref_hdecel: values[19],
    })
""", """        ref_hdecel: values[19],
        time_s: values[0],
        gimbal: if count == STATE_F64S_AIM { Some([values[20], values[21]]) } else { None },
    })
""")
sub("""/// Cap the thrust-vector tilt while preserving the commanded magnitude: when
""", """/// Rotate v by the unit quaternion q = [x, y, z, w] (active, Hamilton; as the simulator's `pos.angular() @ v`).
fn rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let t = [2.0 * (y * v[2] - z * v[1]), 2.0 * (z * v[0] - x * v[2]), 2.0 * (x * v[1] - y * v[0])];
    [
        v[0] + w * t[0] + (y * t[2] - z * t[1]),
        v[1] + w * t[1] + (z * t[0] - x * t[2]),
        v[2] + w * t[2] + (x * t[1] - y * t[0]),
    ]
}

/// Direction of the thrust in world axes when the body z axis is commanded along body_z (the attitude
/// quat_from_body_z gives) and the engine sits at gimbal angles gq, gr: thrust T (-sin gq, sin gr, c) in body axes.
fn thrust_dir(body_z: [f64; 3], gq: f64, gr: f64) -> [f64; 3] {
    let (sq, sr) = (gq.sin(), gr.sin());
    rotate(quat_from_body_z(body_z), [-sq, sr, (1.0 - sq * sq - sr * sr).max(0.0).sqrt()])
}

/// The body z direction that puts the thrust along `desired` at gimbal angles gq, gr (fixed-point iteration: each
/// step shrinks the error by about the gimbal angle in radians, so a few steps at the trim's 1.5 deg).
fn aim_body_z(desired: [f64; 3], gq: f64, gr: f64) -> [f64; 3] {
    let d = normalize(desired);
    let mut b = d;
    for _ in 0..60 {
        let t = thrust_dir(b, gq, gr);
        let next = normalize([b[0] + d[0] - t[0], b[1] + d[1] - t[1], b[2] + d[2] - t[2]]);
        let step = ((next[0] - b[0]).powi(2) + (next[1] - b[1]).powi(2) + (next[2] - b[2]).powi(2)).sqrt();
        b = next;
        if step < 1e-15 {
            break;
        }
    }
    b
}

/// EXPERIMENT (arm DGECT): aim the thrust, not the body axis. With the gimbal trimmed through an offset centre of
/// gravity the thrust leaves the body axis by a steady ~1.5 deg. The guidance low-passes the DAP's gimbal angles
/// (time constant tau_s, so the GTS's own seconds-long moves pass only weakly) and aims with the filtered angles.
/// Off (upstream behaviour) unless APOLLO_GUIDANCE_AIM=1 and the state packet carries the gimbal angles.
struct Aim {
    enabled: bool,
    tau_s: f64,
    lp: Option<[f64; 2]>,
    last_t: f64,
}

impl Aim {
    fn from_env() -> Aim {
        let enabled = env::var("APOLLO_GUIDANCE_AIM").map(|v| v == "1").unwrap_or(false);
        let tau_s = env::var("APOLLO_GUIDANCE_AIM_TAU_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20.0);
        Aim { enabled, tau_s, lp: None, last_t: f64::NAN }
    }

    fn body_z(&mut self, state: &State, desired: [f64; 3]) -> ([f64; 3], Option<[f64; 2]>) {
        let g = match (self.enabled, state.gimbal) {
            (true, Some(g)) => g,
            _ => return (desired, None),
        };
        let lp = match self.lp {
            None => g,
            Some(lp) => {
                let dt = state.time_s - self.last_t;
                if dt > 0.0 && dt < 1.0 {
                    let a = (dt / self.tau_s).min(1.0);
                    [lp[0] + a * (g[0] - lp[0]), lp[1] + a * (g[1] - lp[1])]
                } else if dt == 0.0 {
                    lp
                } else {
                    g // a gap or a new descent: start again from the gimbal as it is
                }
            }
        };
        self.lp = Some(lp);
        self.last_t = state.time_s;
        (aim_body_z(desired, lp[0], lp[1]), Some(lp))
    }
}

/// `--selftest`: on a grid of desired directions (tilt 0-84 deg, all azimuths) and gimbal angles up to 6 deg, the
/// aimed body axis carries the thrust onto the desired direction.
fn aim_selftest() {
    let mut worst: f64 = 0.0;
    let mut n = 0;
    for i in 0..41 {
        let tilt = (i as f64 * 2.1_f64).to_radians();
        for j in 0..12 {
            let az = (j as f64 * 30.0_f64).to_radians();
            let d = [tilt.sin() * az.cos(), tilt.sin() * az.sin(), tilt.cos()];
            for gq in [-6.0_f64, -1.52, 0.0, 0.38, 3.0, 6.0] {
                for gr in [-6.0_f64, -0.38, 0.0, 0.38, 1.52, 6.0] {
                    let (gq, gr) = (gq.to_radians(), gr.to_radians());
                    let t = thrust_dir(aim_body_z(d, gq, gr), gq, gr);
                    let err = ((t[0] - d[0]).powi(2) + (t[1] - d[1]).powi(2) + (t[2] - d[2]).powi(2)).sqrt();
                    worst = worst.max(err);
                    n += 1;
                }
            }
        }
    }
    println!("aim selftest: {} cases, worst |thrust direction - desired| {:.2e}", n, worst);
    let (gq, gr) = ((-1.517_f64).to_radians(), 0.379_f64.to_radians());
    let b = aim_body_z([0.0, 0.0, 1.0], gq, gr);
    let t = thrust_dir([0.0, 0.0, 1.0], gq, gr);
    println!(
        "Eagle's touchdown trim (gq -1.517, gr +0.379 deg): body z aimed for vertical thrust [{:+.5}, {:+.5}, {:.5}] \\
         (tilt {:.3} deg); unaimed, the thrust leans [{:+.5}, {:+.5}, {:.5}]",
        b[0], b[1], b[2], b[2].acos().to_degrees(), t[0], t[1], t[2]
    );
    if worst > 1e-9 {
        println!("aim selftest FAILED");
        std::process::exit(1);
    }
    println!("aim selftest ok");
}

/// Cap the thrust-vector tilt while preserving the commanded magnitude: when
""")
sub("""fn command(state: State, throttle_logic: &mut ThrottleLogic) -> [f64; COMMAND_F64S] {
""", """fn command(state: State, throttle_logic: &mut ThrottleLogic, aim: &mut Aim) -> ([f64; COMMAND_F64S], Option<[f64; 2]>) {
""")
sub("""    let q = quat_from_body_z(desired_acc);
    [throttle, q[0], q[1], q[2], q[3], rate_cmd]
}
""", """    let (body_z, aimed) = aim.body_z(&state, desired_acc);
    let q = quat_from_body_z(body_z);
    ([throttle, q[0], q[1], q[2], q[3], rate_cmd], aimed)
}
""")
sub("""fn main() -> io::Result<()> {
""", """fn main() -> io::Result<()> {
    if env::args().any(|a| a == "--selftest") {
        aim_selftest();
        return Ok(());
    }
""")
sub("""    let mut buf = [0_u8; STATE_F64S * 8];
    // The window opens mid-braking-burn with the DPS held at FTP.
    let mut throttle_logic = ThrottleLogic { ftp_latched: true };
    loop {
        match recv.recv_from(&mut buf) {
            Ok((n, _)) => {
                if let Some(state) = parse_state(&buf[..n]) {
                    let out = encode(command(state, &mut throttle_logic));
                    send.send_to(&out, ("127.0.0.1", command_port))?;
                }
            }
""", """    let mut buf = [0_u8; STATE_F64S_AIM * 8];
    // The window opens mid-braking-burn with the DPS held at FTP.
    let mut throttle_logic = ThrottleLogic { ftp_latched: true };
    let mut aim = Aim::from_env();
    loop {
        match recv.recv_from(&mut buf) {
            Ok((n, _)) => {
                if let Some(state) = parse_state(&buf[..n]) {
                    let (cmd, aimed) = command(state, &mut throttle_logic, &mut aim);
                    let mut out = encode(cmd).to_vec();
                    if let Some(lp) = aimed {
                        out.extend_from_slice(&lp[0].to_le_bytes());
                        out.extend_from_slice(&lp[1].to_le_bytes());
                    }
                    send.send_to(&out, ("127.0.0.1", command_port))?;
                }
            }
""")
p.write_text(s, encoding="utf-8")
print("patched", p)
