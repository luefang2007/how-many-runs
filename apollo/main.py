#!/usr/bin/env uv run
"""SITL harness for the Apollo 11 lander, instrumented for auditing.

This is `examples/apollo-lander/main.py` from Elodin (Apache-2.0, upstream commit
e4351a1; an unmodified copy is kept next to this file as `upstream_main.py`) with
four additions. None of them touches the plant (`sim.py`), the flight software
(`controller/`) or the soft-landing criterion, and the control exchange is upstream's
unless a plan asks for the fourth:

1. Extra per-run result fields: touchdown time and signed position, the time the
   guidance first commands the engine below the fixed throttle point, propellant
   burned, and the health of the UDP exchange with the flight software (how many
   guidance exchanges ran and how many timed out).
2. An optional trace (`APOLLO_TRACE_CSV=<path>`, where `{run_id}` in the path is
   replaced by the campaign run id): one row per `post_step` call, thinned by
   `APOLLO_TRACE_EVERY`, for comparing a run with the recorded Apollo 11 descent.
   Tracing reads two extra components and is off unless the variable is set.
3. The `post_step` call pattern is recorded (`tick_stride`), because the guidance
   exchange is gated on `tick % 5 == 0` and so depends on which ticks are visited.
   `APOLLO_TELEMETRY_HZ` changes the telemetry rate, and with it that pattern; it is
   unset in every campaign except the ones that test the documented guidance rate.
4. An altimeter error. A plan column `meta.altimeter_bias_m` adds a constant to the
   altitude sent to the flight software (what it is told minus what is true, in
   metres). The plant, the contact test and the scoring keep the true altitude. The
   value applied is written to the result so the record can be checked against the
   plan. Without the column the exchange is exactly upstream's.
"""

from __future__ import annotations

import csv
import json
import math
import os
import socket
import struct
from pathlib import Path

import elodin as el
import numpy as np

from sim import (
    DEFAULT_MAX_TICKS,
    DPS_FTP_THROTTLE,
    DPS_MAX_THRUST_N,
    GUIDANCE_RATE_HZ,
    LUNAR_GRAVITY,
    PARAMS,
    REFERENCE,
    SIM_TIME_STEP,
    SIMULATION_RATE_HZ,
    SOFT_HORIZONTAL_SPEED_MPS,
    SOFT_VERTICAL_SPEED_MPS,
    START_TIMESTAMP_US,
    TELEMETRY_RATE_HZ,
    UPRIGHT_DOT_MIN,
    build,
    truth_altitude,
    truth_pitch,
)

DEFAULT_STATE_PORT = 9013
DEFAULT_COMMAND_PORT = 9012
MAX_TICKS_ENV = "ELODIN_APOLLO_MAX_TICKS"
TRACE_ENV = "APOLLO_TRACE_CSV"
TRACE_EVERY_ENV = "APOLLO_TRACE_EVERY"
TELEMETRY_ENV = "APOLLO_TELEMETRY_HZ"
ALTIMETER_BIAS_META = "altimeter_bias_m"


def _interactive() -> bool:
    # Editor stays alive after max_ticks. Monte Carlo injects
    # ELODIN_MONTE_CARLO_CONTEXT (same as ELODIN_DB_PATH) and must exit.
    # elodin run / QA set ELODIN_NON_INTERACTIVE=1 (same as rc-jet).
    return (
        os.environ.get("ELODIN_MONTE_CARLO_CONTEXT") is None
        and os.environ.get("ELODIN_NON_INTERACTIVE") != "1"
    )


class SitlBridge:
    def __init__(self, throttle: float, attitude: list[float]) -> None:
        self.state_port = el.monte_carlo.port("state", DEFAULT_STATE_PORT)
        self.command_port = el.monte_carlo.port("command", DEFAULT_COMMAND_PORT)
        self.state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.command_sock.bind(("127.0.0.1", self.command_port))
        self.command_sock.settimeout(0.25)
        self.last_throttle = throttle
        self.last_attitude = list(attitude)
        self.last_rate_setpoint = 0.0
        # Audit counters (added): a timed-out exchange reuses the previous command
        # and leaves its late reply queued, so every later reply is one step stale.
        self.exchanges = 0
        self.timeouts = 0

    def step(self, state: dict[str, float | list[float]]) -> tuple[float, list[float], float]:
        world_vel = [float(x) for x in state["world_vel"]]
        world_pos = [float(x) for x in state["world_pos"]]
        payload = struct.pack(
            "<20d",
            float(state["time_s"]),
            float(state["altitude"]),
            float(state["vertical_speed"]),
            world_vel[0],
            world_vel[1],
            world_vel[2],
            float(state["mass"]),
            float(state["ref_alt"]),
            float(state["ref_rate"]),
            float(state["gravity"]),
            float(state["max_thrust"]),
            float(state["thrust_scale"]),
            float(state["track_gain"]),
            float(state["vertical_gain"]),
            float(state["horizontal_gain"]),
            world_pos[0],
            world_pos[1],
            float(state["ref_downrange"]),
            float(state["ref_hspeed"]),
            float(state["ref_hdecel"]),
        )
        self.state_sock.sendto(payload, ("127.0.0.1", self.state_port))
        self.exchanges += 1
        try:
            raw, _ = self.command_sock.recvfrom(48)
            values = struct.unpack("<6d", raw[:48])
            self.last_throttle = values[0]
            self.last_attitude = [values[1], values[2], values[3], values[4]]
            self.last_rate_setpoint = values[5]
        except (TimeoutError, socket.timeout):
            self.timeouts += 1
        return self.last_throttle, self.last_attitude, self.last_rate_setpoint


params = el.monte_carlo.params(PARAMS)
world, system = build(params)
bridge: SitlBridge | None = None
altitude_error_sum = 0.0
pitch_error_sum = 0.0
error_samples = 0
result_emitted = False

initial_altitude = float(params.get("init_altitude_m", truth_altitude(0.0)))
dry_mass = float(params.get("dry_mass_kg", 6_853.0))
initial_propellant = float(params.get("propellant_kg", 3_950.0))
thrust_scale = float(params.get("thrust_scale", 1.0))
gravity = LUNAR_GRAVITY * float(params.get("gravity_scale", 1.0))
track_gain = float(params.get("track_gain", 0.06))
vertical_gain = float(params.get("vertical_gain", 0.45))
horizontal_gain = float(params.get("horizontal_gain", 0.05))
init_pitch_deg = float(params.get("init_pitch_deg", -77.0))
max_ticks = int(os.environ.get(MAX_TICKS_ENV, str(DEFAULT_MAX_TICKS)))
# post_step runs once per telemetry frame, not once per tick. At upstream's 40 Hz
# that is every third tick, so the `tick % 5` gate below passes every 15th tick:
# guidance at 8 Hz. Setting the telemetry rate to the simulation rate restores the
# documented 24 Hz. The default is upstream's.
telemetry_rate_hz = float(os.environ.get(TELEMETRY_ENV, TELEMETRY_RATE_HZ))
guidance_period_ticks = max(1, round(SIMULATION_RATE_HZ / GUIDANCE_RATE_HZ))

# The window opens mid-braking-burn: DPS at the fixed throttle point, vehicle
# pitched back retrograde. Seed the command state to match so the first
# guidance exchanges do not command an attitude transient.
last_throttle = DPS_FTP_THROTTLE
_half_pitch = math.radians(init_pitch_deg) * 0.5
last_attitude = [0.0, math.sin(_half_pitch), 0.0, math.cos(_half_pitch)]
last_rate_setpoint = 0.0

# --- audit state (added) ---
t_throttle_down = float("nan")
t_touchdown = float("nan")
td_x = float("nan")
td_y = float("nan")
post_step_calls = 0
first_ticks: list[int] = []


def _trace_target() -> str | None:
    template = os.environ.get(TRACE_ENV)
    if not template:
        return None
    run_id = "single"
    context_path = os.environ.get("ELODIN_MONTE_CARLO_CONTEXT")
    if context_path:
        try:
            run_id = str(json.loads(Path(context_path).read_text())["run_id"])
        except (OSError, KeyError, ValueError):
            run_id = "unknown"
    return template.replace("{run_id}", run_id)


def _altimeter_bias() -> float:
    """What the flight software is told about its altitude, minus the truth (added).

    Read from the plan row's `meta.altimeter_bias_m` through the run context. A plan
    without the column gives 0.0. An unreadable context is an error, not a zero: a
    run that was planned with a bias must not fly without one.
    """
    context_path = os.environ.get("ELODIN_MONTE_CARLO_CONTEXT")
    if not context_path:
        return 0.0
    meta = json.loads(Path(context_path).read_text()).get("meta") or {}
    value = meta.get(ALTIMETER_BIAS_META, "")
    return 0.0 if value in ("", None) else float(value)


trace_path = _trace_target()
trace_every = max(1, int(os.environ.get(TRACE_EVERY_ENV, "1")))
altimeter_bias_m = _altimeter_bias()
trace_file = None
trace_writer = None
TRACE_COLUMNS = [
    "tick",
    "t_s",
    "altitude_m",
    "vertical_speed_mps",
    "horizontal_speed_mps",
    "pitch_deg",
    "propellant_kg",
    "rcs_propellant_kg",
    "x_m",
    "y_m",
    "vx_mps",
    "vy_mps",
    "throttle_cmd",
    "throttle",
    "thrust_n",
    "landed",
    "ref_altitude_m",
    "ref_rate_mps",
    "ref_hspeed_mps",
    "ref_downrange_m",
    "ref_pitch_deg",
]

controller_dir = Path(__file__).parent / "controller"
if os.environ.get("ELODIN_MONTE_CARLO_PLANNING") == "1":
    controller_binary = controller_dir / "target" / "release" / "apollo-lander-controller"
    if not controller_binary.exists():
        raise RuntimeError(
            "Apollo Rust controller binary is missing. Run the campaign [build] step "
            "(`cargo build --release --manifest-path apollo/controller/Cargo.toml`) "
            "before generating the Monte Carlo plan."
        )
    controller = el.s10.PyRecipe.process(
        name="Apollo LGC",
        cmd=str(controller_binary),
        ready=el.s10.Ready.delay(100),
        ready_timeout="1s",
    )
else:
    controller = el.s10.PyRecipe.cargo(
        name="Apollo LGC",
        path=str(controller_dir),
        ready=el.s10.Ready.delay(100),
        ready_timeout="1s",
    )
world.recipe(controller)


def _normalize_quat(q: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in q))
    if norm < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [x / norm for x in q]


def _slew_quat(current: list[float], target: list[float], max_deg: float = 3.0) -> list[float]:
    current = _normalize_quat(current)
    target = _normalize_quat(target)
    dot = sum(a * b for a, b in zip(current, target))
    if dot < 0.0:
        target = [-x for x in target]
        dot = -dot
    dot = min(max(dot, -1.0), 1.0)
    angle = 2.0 * math.acos(dot)
    max_angle = math.radians(max_deg)
    if angle <= max_angle or angle < 1e-9:
        return target
    frac = max_angle / angle
    blended = [(1.0 - frac) * a + frac * b for a, b in zip(current, target)]
    return _normalize_quat(blended)


def _trace_row(tick: int, t_s: float, values: dict[str, float]) -> None:
    global trace_file, trace_writer
    if trace_writer is None:
        Path(trace_path).parent.mkdir(parents=True, exist_ok=True)
        trace_file = open(trace_path, "w", newline="")
        trace_writer = csv.DictWriter(trace_file, fieldnames=TRACE_COLUMNS)
        trace_writer.writeheader()
    row = {"tick": tick, "t_s": f"{t_s:.6f}"}
    row.update({key: repr(float(value)) for key, value in values.items()})
    trace_writer.writerow(row)


def post_step(tick: int, ctx: el.StepContext) -> None:
    global altitude_error_sum, bridge, error_samples, last_attitude, last_rate_setpoint
    global last_throttle, pitch_error_sum, result_emitted
    global t_throttle_down, t_touchdown, td_x, td_y, post_step_calls, trace_file

    read_names = [
        "lander.world_pos",
        "lander.world_vel",
        "lander.altitude",
        "lander.vertical_speed",
        "lander.horizontal_speed",
        "lander.pitch",
        "lander.propellant",
        "lander.rcs_propellant",
        "lander.landed",
        "lander.touchdown_speed",
        "lander.touchdown_horizontal_speed",
    ]
    if trace_path:
        read_names += ["lander.throttle", "lander.thrust"]
    reads = ctx.component_batch_operation(reads=read_names)
    world_pos = np.asarray(reads["lander.world_pos"], dtype=np.float64)
    world_vel = np.asarray(reads["lander.world_vel"], dtype=np.float64)
    altitude = float(reads["lander.altitude"][0])
    vertical_speed = float(reads["lander.vertical_speed"][0])
    horizontal_speed = float(reads["lander.horizontal_speed"][0])
    pitch = float(reads["lander.pitch"][0])
    propellant = float(reads["lander.propellant"][0])
    rcs_propellant = float(reads["lander.rcs_propellant"][0])
    landed = float(reads["lander.landed"][0]) > 0.5
    touchdown_speed = float(reads["lander.touchdown_speed"][0])
    touchdown_horizontal_speed = float(reads["lander.touchdown_horizontal_speed"][0])

    t_s = tick * SIM_TIME_STEP
    real_altitude = truth_altitude(t_s)
    truth_pitch_now = truth_pitch(t_s)
    altitude_error_sum += (altitude - real_altitude) ** 2
    pitch_error_sum += (pitch - truth_pitch_now) ** 2
    error_samples += 1

    post_step_calls += 1
    if len(first_ticks) < 8:
        first_ticks.append(int(tick))
    if landed and math.isnan(t_touchdown):
        t_touchdown = t_s
        td_x = float(world_pos[4])
        td_y = float(world_pos[5])

    if tick % guidance_period_ticks == 0 and not landed:
        state = {
            "tick": float(tick),
            "time_s": t_s,
            # The flight software's altitude: the truth unless the plan adds an error.
            "altitude": altitude + altimeter_bias_m if altimeter_bias_m else altitude,
            "vertical_speed": vertical_speed,
            "world_pos": [float(x) for x in world_pos[4:7]],
            "world_vel": [float(x) for x in world_vel[3:6]],
            "mass": dry_mass + propellant + rcs_propellant,
            "propellant": propellant,
            "dry_mass": dry_mass,
            "thrust_scale": thrust_scale,
            "gravity": gravity,
            "max_thrust": DPS_MAX_THRUST_N,
            "ref_alt": REFERENCE.altitude(t_s),
            "ref_rate": REFERENCE.descent_rate(t_s),
            "ref_downrange": REFERENCE.downrange(t_s),
            "ref_hspeed": REFERENCE.horizontal_speed(t_s),
            # Feed-forward braking deceleration from the reconstructed profile.
            "ref_hdecel": REFERENCE.horizontal_speed(t_s) - REFERENCE.horizontal_speed(t_s + 1.0),
            "initial_altitude": initial_altitude,
            "track_gain": track_gain,
            "vertical_gain": vertical_gain,
            "horizontal_gain": horizontal_gain,
        }
        if bridge is None:
            bridge = SitlBridge(last_throttle, last_attitude)
        last_throttle, target_attitude, last_rate_setpoint = bridge.step(state)
        last_attitude = _slew_quat(last_attitude, target_attitude)
        if math.isnan(t_throttle_down) and last_throttle < DPS_FTP_THROTTLE - 1e-9:
            t_throttle_down = t_s

    ctx.component_batch_operation(
        writes={
            "lander.throttle_cmd": np.array([last_throttle], dtype=np.float64),
            "lander.attitude_setpoint": np.array(last_attitude, dtype=np.float64),
        }
    )

    if trace_path and (post_step_calls - 1) % trace_every == 0:
        _trace_row(
            tick,
            t_s,
            {
                "altitude_m": altitude,
                "vertical_speed_mps": vertical_speed,
                "horizontal_speed_mps": horizontal_speed,
                "pitch_deg": pitch,
                "propellant_kg": propellant,
                "rcs_propellant_kg": rcs_propellant,
                "x_m": world_pos[4],
                "y_m": world_pos[5],
                "vx_mps": world_vel[3],
                "vy_mps": world_vel[4],
                "throttle_cmd": last_throttle,
                "throttle": reads["lander.throttle"][0],
                "thrust_n": reads["lander.thrust"][0],
                "landed": 1.0 if landed else 0.0,
                "ref_altitude_m": real_altitude,
                "ref_rate_mps": REFERENCE.descent_rate(t_s),
                "ref_hspeed_mps": REFERENCE.horizontal_speed(t_s),
                "ref_downrange_m": REFERENCE.downrange(t_s),
                "ref_pitch_deg": truth_pitch_now,
            },
        )

    if not result_emitted and (landed or tick >= max_ticks - 1):
        if not landed:
            touchdown_speed = abs(vertical_speed)
            touchdown_horizontal_speed = horizontal_speed
        traj_rmse = (altitude_error_sum / max(error_samples, 1)) ** 0.5
        pitch_rmse = (pitch_error_sum / max(error_samples, 1)) ** 0.5
        upright_dot = math.cos(math.radians(abs(pitch)))
        # Horizontal distance from the targeted landing site (world origin) at touchdown.
        downrange_miss = math.hypot(float(world_pos[4]), float(world_pos[5]))
        soft_landing = (
            landed
            and touchdown_speed <= SOFT_VERTICAL_SPEED_MPS
            and touchdown_horizontal_speed <= SOFT_HORIZONTAL_SPEED_MPS
            and upright_dot >= UPRIGHT_DOT_MIN
            and propellant > 0.0
        )
        if trace_file is not None:
            trace_file.flush()
        # -1.0 marks an event that did not happen (result.json cannot carry NaN).
        audit = {
            "t_touchdown": t_touchdown if landed else -1.0,
            "td_x": td_x if landed else float(world_pos[4]),
            "td_y": td_y if landed else float(world_pos[5]),
            "t_throttle_down": -1.0 if math.isnan(t_throttle_down) else t_throttle_down,
            "prop_used": initial_propellant - propellant,
            "udp_exchanges": float(bridge.exchanges if bridge else 0),
            "udp_timeouts": float(bridge.timeouts if bridge else 0),
            "post_step_calls": float(post_step_calls),
            "tick_stride": float(first_ticks[1] - first_ticks[0]) if len(first_ticks) > 1 else 0.0,
            "altimeter_bias": altimeter_bias_m,
        }
        if os.environ.get("ELODIN_MONTE_CARLO_CONTEXT"):
            el.monte_carlo.result(
                touchdown_speed=touchdown_speed,
                horizontal_speed=touchdown_horizontal_speed,
                fuel_remaining=propellant,
                rcs_fuel_remaining=rcs_propellant,
                traj_rmse=traj_rmse,
                pitch_rmse=pitch_rmse,
                downrange_miss=downrange_miss,
                upright_dot=upright_dot,
                landed=landed,
                soft_landing=soft_landing,
                **audit,
            )
        else:
            print(
                "apollo result:",
                {
                    "landed": landed,
                    "soft_landing": soft_landing,
                    "touchdown_speed": touchdown_speed,
                    "horizontal_speed": touchdown_horizontal_speed,
                    "fuel_remaining": propellant,
                    "traj_rmse": traj_rmse,
                    "pitch_rmse": pitch_rmse,
                    "downrange_miss": downrange_miss,
                    "first_ticks": first_ticks,
                    **audit,
                },
                flush=True,
            )
        result_emitted = True


world.run(
    system,
    simulation_rate=SIMULATION_RATE_HZ,
    telemetry_rate=telemetry_rate_hz,
    default_playback_speed=30.0,
    max_ticks=max_ticks,
    db_path=params.db_path or os.environ.get("ELODIN_DB_PATH"),
    post_step=post_step,
    interactive=_interactive(),
    start_timestamp=START_TIMESTAMP_US,
    log_level="warn",
)
