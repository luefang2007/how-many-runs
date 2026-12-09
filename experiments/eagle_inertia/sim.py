import os
import math
import typing as ty
from datetime import datetime, timezone

import elodin as el
import jax
import jax.numpy as jnp
import numpy as np
from reference import build_reference
from rcs_geometry import RCS_THRUSTER_AXIS as RCS_THRUSTER_AXIS_TABLE
from rcs_geometry import RCS_THRUSTER_SIGN as RCS_THRUSTER_SIGN_TABLE
from rcs_geometry import RCS_THRUSTER_VIZ_MIN_RAW_LEVEL
from schematic import build as build_schematic

SIMULATION_RATE_HZ = 120.0
SIM_TIME_STEP = 1.0 / SIMULATION_RATE_HZ
TELEMETRY_RATE_HZ = 40.0
GUIDANCE_RATE_HZ = 24.0
PDI_START = datetime(1969, 7, 20, 20, 9, 53, 164000, tzinfo=timezone.utc)
START_TIMESTAMP_US = int(PDI_START.timestamp() * 1_000_000)

G0 = 9.80665
LUNAR_GRAVITY = 1.622
R_MOON_M = 1_737_400.0
DPS_MAX_THRUST_N = 45_040.0
DPS_MIN_THRUST_N = 4_670.0
DPS_FTP_THROTTLE = 0.925  # fixed throttle point flown through the braking phase
THROTTLE_MIN = DPS_MIN_THRUST_N / DPS_MAX_THRUST_N
THROTTLE_MAX = 1.0
RCS_THRUST_N = 445.0
RCS_ISP_S = 290.0
RCS_MOMENT_ARM_M = 2.0
RCS_AXIS_TORQUE_LIMIT_NM = 4.0 * RCS_THRUST_N * RCS_MOMENT_ARM_M
SOFT_VERTICAL_SPEED_MPS = 3.0
SOFT_HORIZONTAL_SPEED_MPS = 1.0
UPRIGHT_DOT_MIN = 0.94

# Smoothed Apollo 11 descent reference (true altitude / descent rate /
# approximate pitch / reconstructed horizontal profile) shared with the
# external guidance controller.
REFERENCE = build_reference()
REF_TIME_S = np.asarray(REFERENCE.time_s, dtype=np.float64)
REF_ALTITUDE_M = np.asarray(REFERENCE.altitude_m, dtype=np.float64)
REF_RATE_MPS = np.asarray(REFERENCE.descent_rate_mps, dtype=np.float64)
REF_PITCH_DEG = np.asarray(REFERENCE.pitch_deg, dtype=np.float64)
REF_SLANT_RANGE_M = np.asarray(REFERENCE.slant_range_m, dtype=np.float64)
REF_HSPEED_MPS = np.asarray(REFERENCE.horizontal_speed_mps, dtype=np.float64)
REF_DOWNRANGE_M = np.asarray(REFERENCE.downrange_m, dtype=np.float64)
REF_INIT_ALTITUDE = float(REF_ALTITUDE_M[0])
REF_INIT_RATE = float(REF_RATE_MPS[0])
REF_INIT_HSPEED = float(REF_HSPEED_MPS[0])
REF_INIT_DOWNRANGE = float(REF_DOWNRANGE_M[0])
# Run slightly past the data window so the gentle terminal descent reaches contact.
DEFAULT_MAX_TICKS = int(math.ceil((REFERENCE.t_end + 20.0) * SIMULATION_RATE_HZ)) + 1

# --- Visualization: GLB model scaling (units derived from the NASA assets) ---
# The Apollo LM GLB is modeled in meters (world AABB ~6.4 m footprint, ~5.0 m
# tall, Y-up), so render it at its modeled scale to be ~life-size.
LANDER_GLB_SCALE = 1.0
# KDL translate="(0, 0, -2.5)" puts footpads ≈ 2.40 m below the entity origin
# (raw ymin≈0.10). Physics contact pins the origin at this height so pads sit
# on the moon mesh at z ≈ 0. The Sea of Tranquility tile was removed; moon.glb
# is seated with under-site surface at z = 0 (see apollo-lander.kdl).
FOOTPAD_HEIGHT_M = 2.40

PARAMS = el.monte_carlo.params_spec(
    # Radar-corrected altitude at landing-radar lock-on (~38,700 ft). The
    # navigation dispersions are tight: a saturated FTP braking burn cannot
    # recover large state errors, exactly as on the real mission.
    init_altitude_m=el.monte_carlo.Param(
        float, default=REF_INIT_ALTITUDE, min=11_650.0, max=11_950.0
    ),
    init_vertical_speed_mps=el.monte_carlo.Param(
        float, default=REF_INIT_RATE, min=-32.0, max=-18.0
    ),
    # Residual orbital velocity mid-way through the P63 braking phase
    # (reconstructed ~800 m/s at radar lock).
    init_downrange_speed_mps=el.monte_carlo.Param(
        float, default=REF_INIT_HSPEED, min=784.0, max=814.0
    ),
    init_crossrange_speed_mps=el.monte_carlo.Param(float, default=0.0, min=-3.0, max=3.0),
    # Sampled offset from the reconstructed window-start downrange position.
    init_downrange_offset_m=el.monte_carlo.Param(float, default=0.0, min=-1_500.0, max=1_500.0),
    # Retrograde braking attitude (~77 deg from vertical at radar lock).
    init_pitch_deg=el.monte_carlo.Param(float, default=-77.0, min=-80.0, max=-70.0),
    dry_mass_kg=el.monte_carlo.Param(float, default=6_853.0, min=6_750.0, max=6_950.0),
    # DPS propellant remaining at the start of the telemetry window. The full
    # load was ~8,212 kg; the mission-report fuel chart shows ~4,260 kg burned
    # by radar lock-on.
    propellant_kg=el.monte_carlo.Param(float, default=3_950.0, min=3_800.0, max=4_200.0),
    rcs_propellant_kg=el.monte_carlo.Param(float, default=240.0, min=180.0, max=320.0),
    thrust_scale=el.monte_carlo.Param(float, default=1.0, min=0.98, max=1.02),
    isp_s=el.monte_carlo.Param(float, default=311.0, min=308.0, max=314.0),
    gravity_scale=el.monte_carlo.Param(float, default=1.0, min=0.998, max=1.002),
    track_gain=el.monte_carlo.Param(float, default=0.04, min=0.02, max=0.06),
    horizontal_gain=el.monte_carlo.Param(float, default=0.05, min=0.02, max=0.10),
    vertical_gain=el.monte_carlo.Param(float, default=0.45, min=0.30, max=0.60),
    attitude_gain=el.monte_carlo.Param(float, default=0.040, min=0.030, max=0.060),
    throttle_response_hz=el.monte_carlo.Param(float, default=3.0, min=2.0, max=5.0),
)

Altitude = ty.Annotated[
    jax.Array,
    el.Component("altitude", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
VerticalSpeed = ty.Annotated[
    jax.Array,
    el.Component("vertical_speed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
HorizontalSpeed = ty.Annotated[
    jax.Array,
    el.Component("horizontal_speed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
Pitch = ty.Annotated[
    jax.Array,
    el.Component("pitch", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
Throttle = ty.Annotated[
    jax.Array,
    el.Component("throttle", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
ThrottleCmd = ty.Annotated[
    jax.Array,
    el.Component(
        "throttle_cmd",
        el.ComponentType(el.PrimitiveType.F64, (1,)),
        metadata={"external_control": "true"},
    ),
]
AttitudeSetpoint = ty.Annotated[
    el.Quaternion,
    el.Component("attitude_setpoint", metadata={"external_control": "true"}),
]
Propellant = ty.Annotated[
    jax.Array,
    el.Component("propellant", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
Thrust = ty.Annotated[
    jax.Array,
    el.Component("thrust", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
RcsTorque = ty.Annotated[
    jax.Array,
    el.Component("rcs_torque", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
RcsPropellant = ty.Annotated[
    jax.Array,
    el.Component("rcs_propellant", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# EXPERIMENT variant D: the Luminary DAP's state. [0] ticks; [1:5] P, [5:9] V, [9:13] U, each (TJ register in
# T6 counts, skip flag, signed jets on, seconds to the T6 turn-off); [13] jets x on-fraction this tick.
DapState = ty.Annotated[
    jax.Array,
    el.Component("dap_state", el.ComponentType(el.PrimitiveType.F64, (16,))),
]
# EXPERIMENT variant DG: lm_dap.dg_tick_xp's state (layout in lm_dap.DG_NAMES): the jets as in D, the GTS words
# (COTROLER, INGTS, ALLOWGTS, NEGU, drives, timers, ACCDOT, AOS), the gimbal angles [29] Q, [30] R (rad), counters.
DgState = ty.Annotated[
    jax.Array,
    el.Component("dg_state", el.ComponentType(el.PrimitiveType.F64, (40,))),
]
# EXPERIMENT variant DGE: lm_dap.dge_tick_xp's state (layout in lm_dap.DGE_NAMES): DG's 40 words, then Luminary's rate
# and AOS estimator (OMEGA, TRAPED, N, AOS, AOSTERM, CDUs, jet counts, trap counts) and, for the record only, the true
# offset accelerations and body rates and the last CDU rates.
DgeState = ty.Annotated[
    jax.Array,
    el.Component("dge_state", el.ComponentType(el.PrimitiveType.F64, (72,))),
]
MainThrustViz = ty.Annotated[
    jax.Array,
    el.Component("main_thrust_viz", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
RcsTorqueViz = ty.Annotated[
    jax.Array,
    el.Component("rcs_torque_viz", el.ComponentType(el.PrimitiveType.F64, (3,))),
]
# Per-nozzle cold-gas firing level (0..1) for editor particles. Index order
# matches the RCS thruster declarations in apollo-lander.kdl.
RcsThrusterViz = ty.Annotated[
    jax.Array,
    el.Component("rcs_thruster_viz", el.ComponentType(el.PrimitiveType.F64, (16,))),
]
# Regolith ground-effect level (0..1) for the world-fixed dust emitter in the
# editor: plume impingement on the surface, i.e. throttle scaled by proximity
# below DUST_ONSET_ALT_M. Cuts off with the engine, like the real thing.
DustViz = ty.Annotated[
    jax.Array,
    el.Component("dust_viz", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Height above the surface (pad AGL) at which the DPS plume starts scouring
# regolith. Apollo crews reported dust from ~30 m; sheets thicken in the last
# ~10 m. Measured as entity altitude minus FOOTPAD_HEIGHT_M.
DUST_ONSET_AGL_M = 30.0
RCS_THRUSTER_AXIS = jnp.array(RCS_THRUSTER_AXIS_TABLE, dtype=jnp.int32)
RCS_THRUSTER_SIGN = jnp.array(RCS_THRUSTER_SIGN_TABLE, dtype=jnp.float64)
Landed = ty.Annotated[
    jax.Array,
    el.Component("landed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
TouchdownSpeed = ty.Annotated[
    jax.Array,
    el.Component("touchdown_speed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
TouchdownHorizontalSpeed = ty.Annotated[
    jax.Array,
    el.Component("touchdown_horizontal_speed", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Landing-radar slant range replay (truth ghost only); during the pitched-back
# braking phase it visibly exceeds the true altitude.
SlantRange = ty.Annotated[
    jax.Array,
    el.Component("slant_range", el.ComponentType(el.PrimitiveType.F64, (1,))),
]
# Marker scoping the truth-replay playback system to the lander_truth entity.
TruthMarker = ty.Annotated[
    jax.Array,
    el.Component("truth_marker", el.ComponentType(el.PrimitiveType.F64, (1,))),
]


@el.dataclass
class StaticSceneObject(el.Archetype):
    world_pos: el.WorldPos


def truth_altitude(t_s: float) -> float:
    return float(np.interp(t_s, REF_TIME_S, REF_ALTITUDE_M))


def truth_velocity(t_s: float) -> float:
    return float(np.interp(t_s, REF_TIME_S, REF_RATE_MPS))


def truth_pitch(t_s: float) -> float:
    """Smoothed, approximate LM pitch-from-vertical from the inner gimbal angle.

    The source CSV reports PGNS stable-member gimbal angles; a rigorous vehicle
    attitude reconstruction needs the mission REFSMMAT we do not have, so this is
    an illustrative attitude trend (the LM pitches back to brake, then uprights).
    """

    return abs(float(np.interp(t_s, REF_TIME_S, REF_PITCH_DEG)))


def truth_quat(t_s: float) -> np.ndarray:
    pitch = -math.radians(truth_pitch(t_s))
    s = math.sin(pitch * 0.5)
    c = math.cos(pitch * 0.5)
    return np.array([0.0, s, 0.0, c], dtype=np.float64)


def _quat_from_pitch_deg(deg: float) -> el.Quaternion:
    return el.Quaternion.from_axis_angle(jnp.array([0.0, 1.0, 0.0]), jnp.deg2rad(deg))


def build(params: el.monte_carlo.Params) -> tuple[el.World, el.System]:
    world = el.World()

    init_altitude = float(params.get("init_altitude_m", REF_INIT_ALTITUDE))
    init_vertical_speed = float(params.get("init_vertical_speed_mps", REF_INIT_RATE))
    init_downrange_speed = float(params.get("init_downrange_speed_mps", REF_INIT_HSPEED))
    init_crossrange_speed = float(params.get("init_crossrange_speed_mps", 0.0))
    init_downrange = REF_INIT_DOWNRANGE + float(params.get("init_downrange_offset_m", 0.0))
    init_pitch = float(params.get("init_pitch_deg", -77.0))
    dry_mass = float(params.get("dry_mass_kg", 6_853.0))
    propellant = float(params.get("propellant_kg", 3_950.0))
    rcs_propellant = float(params.get("rcs_propellant_kg", 240.0))
    thrust_scale = float(params.get("thrust_scale", 1.0))
    isp = float(params.get("isp_s", 311.0))
    gravity_scale = float(params.get("gravity_scale", 1.0))
    attitude_gain = float(params.get("attitude_gain", 0.040))
    throttle_response_hz = float(params.get("throttle_response_hz", 3.0))
    total_mass = dry_mass + propellant + rcs_propellant
    # Representative LM inertia tensor: roughly a 7m tall, 4m wide vehicle. The
    # DPS is treated as gimbaled through the moving CG; RCS provides control torque.
    base_inertia_diag = jnp.array([78_000.0, 72_000.0, 45_000.0], dtype=jnp.float64)
    # EXPERIMENT (experiments/eagle_inertia): APOLLO_INERTIA_VARIANT = "" | "A" | "B" | "W".
    # A: inertia scaled per axis so the nominal touchdown equals Eagle's (Table A-I).
    # B: as A, with the PD gains scaled by the same factors (same omega_n and zeta).
    # W: as A, with the shipped loop's omega_n times APOLLO_WN_SCALE and its zeta times APOLLO_ZETA_SCALE.
    # D: as A, with the PD replaced by the Luminary 099 RCS jet law (lm_dap.py), deadband APOLLO_DAP_DB_DEG.
    # DG: as D, with the trim gimbal: the descent engine on a 0.2 deg/s gimbal and Luminary's GTS law (lm_dap.py).
    # DGE: as DG, with Luminary's rate derivation and AOS estimator: the DAP sees estimates, not the true rates and AOS.
    # DGEC: as DGE, with Eagle's centre of gravity off the thrust axis (Table A-I; lm_dap.cg_offset_xp), the gimbal
    # starting at the trim that puts the thrust through it.
    _variant = os.environ.get("APOLLO_INERTIA_VARIANT", "")
    _eagle_factor = jnp.array([21_970.0 / 52_084.0, 18_530.0 / 48_078.0, 17_059.0 / 30_049.0], dtype=jnp.float64)
    if _variant in ("A", "B", "W", "D", "DG", "DGE", "DGEC"):
        base_inertia_diag = base_inertia_diag * _eagle_factor
    landed_inertia = jnp.array([1.0e9, 1.0e9, 1.0e9], dtype=jnp.float64)
    rcs_k = jnp.array([4_500.0, 5_500.0, 4_500.0], dtype=jnp.float64) * (attitude_gain / 0.040)
    # Damping sized for ~0.85 damping ratio against the proportional gains so
    # the large braking-phase attitude commands do not overshoot.
    rcs_d = jnp.array([19_000.0, 21_000.0, 19_000.0], dtype=jnp.float64)
    if _variant == "B":
        rcs_k = rcs_k * _eagle_factor
        rcs_d = rcs_d * _eagle_factor
    if _variant == "W":
        _s_w = float(os.environ.get("APOLLO_WN_SCALE", "1"))
        _s_z = float(os.environ.get("APOLLO_ZETA_SCALE", "1"))
        rcs_k = rcs_k * _eagle_factor * _s_w**2
        rcs_d = rcs_d * _eagle_factor * _s_w * _s_z
    rcs_limit = jnp.array([RCS_AXIS_TORQUE_LIMIT_NM] * 3, dtype=jnp.float64)
    response_alpha = min(max(throttle_response_hz * SIM_TIME_STEP, 0.0), 1.0)
    lunar_g = LUNAR_GRAVITY * gravity_scale
    if _variant in ("DG", "DGE", "DGEC"):
        import lm_dap

        # 1/ACCS + 1/ACCONT per LEMMASS word, with and without ALLOWGTS; the DAP starts with 1/ACCS done at this
        # mass and the fixed-throttle thrust, ALLOWGTS 0 until the first AOSTASK, gimbal at 0. DGE: plus the 1JACC
        # words for the jet feed-forward, and STARTDAP's estimator (zeros, N = 2; old CDUs at the first pass).
        _dge = _variant in ("DGE", "DGEC")
        _dg_tab = (lm_dap.dge_tables if _dge else lm_dap.dg_tables)(
            math.radians(float(os.environ.get("APOLLO_DAP_DB_DEG", "1.0")))
        )
        _dg_init = jnp.asarray(
            (lm_dap.dge_initial_state if _dge else lm_dap.dg_initial_state)(
                _dg_tab, total_mass, DPS_FTP_THROTTLE * DPS_MAX_THRUST_N * thrust_scale
            ),
            dtype=jnp.float64,
        )
        if _variant == "DGEC":
            # The simulation starts mid-braking, minutes after ignition: the gimbal already holds the trim at this
            # mass (as the GTS would have left it), so the thrust passes through the centre of gravity.
            _cg_trim = lm_dap.cg_trim_xp(*lm_dap.cg_offset_xp(total_mass), lm_dap.lpvt_cg(total_mass), np)
            _dg_init = _dg_init.at[29].set(float(_cg_trim[0])).at[30].set(float(_cg_trim[1]))

    initial_attitude = _quat_from_pitch_deg(init_pitch)
    world.spawn(
        [
            el.Body(
                world_pos=el.SpatialTransform(
                    angular=initial_attitude,
                    linear=jnp.array([init_downrange, 0.0, init_altitude], dtype=jnp.float64),
                ),
                world_vel=el.SpatialMotion(
                    angular=jnp.zeros(3, dtype=jnp.float64),
                    linear=jnp.array(
                        [init_downrange_speed, init_crossrange_speed, init_vertical_speed],
                        dtype=jnp.float64,
                    ),
                ),
                inertia=el.SpatialInertia(total_mass, base_inertia_diag),
            ),
            el.C(Altitude, jnp.array([init_altitude], dtype=jnp.float64)),
            el.C(VerticalSpeed, jnp.array([init_vertical_speed], dtype=jnp.float64)),
            el.C(
                HorizontalSpeed, jnp.array([jnp.hypot(init_downrange_speed, init_crossrange_speed)])
            ),
            # Pitch telemetry is unsigned tilt-from-vertical (see derive_telemetry).
            el.C(Pitch, jnp.array([abs(init_pitch)], dtype=jnp.float64)),
            # The window opens mid-braking-burn with the DPS at the fixed
            # throttle point.
            el.C(Throttle, jnp.array([DPS_FTP_THROTTLE], dtype=jnp.float64)),
            el.C(ThrottleCmd, jnp.array([DPS_FTP_THROTTLE], dtype=jnp.float64)),
            el.C(AttitudeSetpoint, initial_attitude),
            el.C(Propellant, jnp.array([propellant], dtype=jnp.float64)),
            el.C(RcsPropellant, jnp.array([rcs_propellant], dtype=jnp.float64)),
            el.C(Thrust, jnp.array([0.0], dtype=jnp.float64)),
            el.C(RcsTorque, jnp.zeros(3, dtype=jnp.float64)),
            el.C(MainThrustViz, jnp.zeros(3, dtype=jnp.float64)),
            el.C(RcsTorqueViz, jnp.zeros(3, dtype=jnp.float64)),
            el.C(RcsThrusterViz, jnp.zeros(16, dtype=jnp.float64)),
            el.C(DustViz, jnp.zeros(1, dtype=jnp.float64)),
            el.C(Landed, jnp.array([0.0], dtype=jnp.float64)),
            el.C(TouchdownSpeed, jnp.array([0.0], dtype=jnp.float64)),
            el.C(TouchdownHorizontalSpeed, jnp.array([0.0], dtype=jnp.float64)),
        ]
        + ([el.C(DapState, jnp.zeros(16, dtype=jnp.float64))] if _variant == "D" else [])
        + ([el.C(DgState, _dg_init)] if _variant == "DG" else [])
        + ([el.C(DgeState, _dg_init)] if _variant in ("DGE", "DGEC") else []),
        name="lander",
    )

    # The truth vehicle is a kinematic ghost: no el.Body, so gravity and the
    # six-dof integrator never touch it. truth_playback drives it every tick.
    world.spawn(
        [
            StaticSceneObject(
                el.WorldPos(
                    angular=el.Quaternion(truth_quat(0.0)),
                    linear=jnp.array(
                        [REF_INIT_DOWNRANGE, 30.0, REF_INIT_ALTITUDE], dtype=jnp.float64
                    ),
                )
            ),
            el.C(TruthMarker, jnp.array([1.0], dtype=jnp.float64)),
            el.C(Altitude, jnp.array([REF_INIT_ALTITUDE], dtype=jnp.float64)),
            el.C(VerticalSpeed, jnp.array([truth_velocity(0.0)], dtype=jnp.float64)),
            el.C(HorizontalSpeed, jnp.array([REF_INIT_HSPEED], dtype=jnp.float64)),
            el.C(SlantRange, jnp.array([float(REF_SLANT_RANGE_M[0])], dtype=jnp.float64)),
            el.C(Pitch, jnp.array([truth_pitch(0.0)], dtype=jnp.float64)),
        ],
        name="lander_truth",
    )

    @el.map
    def engine_response(
        throttle: Throttle, throttle_cmd: ThrottleCmd, prop: Propellant, landed: Landed
    ) -> tuple[Throttle, Thrust]:
        cmd = jnp.clip(throttle_cmd[0], THROTTLE_MIN, THROTTLE_MAX)
        actual = throttle[0] + (cmd - throttle[0]) * response_alpha
        active = jnp.logical_and(prop[0] > 0.0, landed[0] < 0.5)
        actual = jnp.where(active, actual, 0.0)
        thrust = actual * DPS_MAX_THRUST_N * thrust_scale
        return jnp.array([actual], dtype=jnp.float64), jnp.array([thrust], dtype=jnp.float64)

    @el.map
    def mass_props(
        thrust: Thrust,
        torque: RcsTorque,
        prop: Propellant,
        rcs_prop: RcsPropellant,
        landed: Landed,
    ) -> tuple[Propellant, RcsPropellant, el.Inertia]:
        dps_burn = thrust[0] / (isp * G0) * SIM_TIME_STEP
        rcs_force_equivalent = jnp.sum(jnp.abs(torque)) / RCS_MOMENT_ARM_M
        rcs_burn = rcs_force_equivalent / (RCS_ISP_S * G0) * SIM_TIME_STEP
        next_prop = jnp.maximum(prop[0] - dps_burn, 0.0)
        next_rcs_prop = jnp.maximum(rcs_prop[0] - rcs_burn, 0.0)
        mass = dry_mass + next_prop + next_rcs_prop
        inertia_scale = mass / total_mass
        inertia = jnp.where(landed[0] > 0.5, landed_inertia, base_inertia_diag * inertia_scale)
        return (
            jnp.array([next_prop], dtype=jnp.float64),
            jnp.array([next_rcs_prop], dtype=jnp.float64),
            el.SpatialInertia(mass, inertia),
        )

    @el.map
    def attitude_control(
        pos: el.WorldPos, vel: el.WorldVel, setpoint: AttitudeSetpoint, landed: Landed
    ) -> RcsTorque:
        q_err = pos.angular().inverse() * setpoint
        err = q_err.vector()
        sign = jnp.where(err[3] >= 0.0, 1.0, -1.0)
        body_rate = pos.angular().inverse() @ vel.angular()
        torque = sign * err[:3] * rcs_k - body_rate * rcs_d
        torque = jnp.clip(torque, -rcs_limit, rcs_limit)
        return jnp.where(landed[0] > 0.5, jnp.zeros(3, dtype=jnp.float64), torque)

    if _variant == "D":
        # TJETLAW on P, U, V every 100 ms (12 ticks) with the AGC's jet timing (lm_dap.axis_tick_xp, the same
        # results as AxisJetTimer + JetState), 1/ACCS + 1/ACCONT at the current mass (LEMMASS word), AOS 0,
        # trim gimbal off. Body X = LM Z (R), Y = LM Y (Q), Z = LM X (P). Rates are the true body rates.
        import lm_dap

        _dap_tab = lm_dap.sim_tables(math.radians(float(os.environ.get("APOLLO_DAP_DB_DEG", "1.0"))))
        _dap_lem0 = float(_dap_tab["lem0"])
        _dap_last = float(len(_dap_tab["U"]) - 1)
        _dap_words = {ax: jnp.asarray(_dap_tab[ax], dtype=jnp.float64) for ax in "PUV"}
        _dap_cq = jnp.asarray(_dap_tab["coeffq"], dtype=jnp.float64)
        _dap_cr = jnp.asarray(_dap_tab["coeffr"], dtype=jnp.float64)
        _dap_ref = _dap_tab["ref"]
        # One jet's torque: Luminary's per-jet accelerations at Eagle's touchdown mass (Table A-I, 16,153.2 lb)
        # times Eagle's inertias there, which are this variant's inertias at the nominal touchdown.
        _dap_acc = lm_dap.jet_accels(16_153.2 * 0.45359237)
        _tau_r = _dap_acc.r * 21_970.0
        _tau_q = _dap_acc.q * 18_530.0
        _tau_p = _dap_acc.p * 17_059.0
        _jet_kg_s = RCS_THRUST_N / (RCS_ISP_S * G0)

        @el.map
        def attitude_control_dap(
            pos: el.WorldPos,
            vel: el.WorldVel,
            setpoint: AttitudeSetpoint,
            landed: Landed,
            inertia: el.Inertia,
            dap: DapState,
        ) -> tuple[RcsTorque, DapState]:
            q_err = pos.angular().inverse() * setpoint
            v = q_err.vector()
            sgn = jnp.where(v[3] >= 0.0, 1.0, -1.0)
            vv = sgn * v[:3]
            s = jnp.linalg.norm(vv)
            # E = actual - desired (the AGC's sign): minus the rotation from actual to desired, body axes.
            err = -vv * (2.0 * jnp.arctan2(s, sgn * v[3])) / jnp.maximum(s, 1e-12)
            rate = pos.angular().inverse() @ vel.angular()
            is_pass = jnp.mod(dap[0], 12.0) == 0.0
            mass = jnp.sum(inertia.mass())
            idx = jnp.clip(jnp.floor(mass / 4.0) - _dap_lem0, 0.0, _dap_last).astype(jnp.int32)
            eu, ev = lm_dap.rot_to_uv(err[1], err[0], _dap_cq[idx], _dap_cr[idx])
            wu, wv = lm_dap.rot_to_uv(rate[1], rate[0], _dap_cq[idx], _dap_cr[idx])

            def axis(i, e, w, name):
                st = (dap[i], dap[i + 1], dap[i + 2], dap[i + 3])
                return lm_dap.axis_tick_xp(
                    st, is_pass, e, w, _dap_ref.axis(name), jnp, SIM_TIME_STEP, words=_dap_words[name][idx]
                )

            st_p, n_p = axis(1, err[2], rate[2], "P")
            st_v, n_v = axis(5, ev, wv, "V")
            st_u, n_u = axis(9, eu, wu, "U")
            flying = landed[0] < 0.5
            n_p = jnp.where(flying, n_p, 0.0)
            n_v = jnp.where(flying, n_v, 0.0)
            n_u = jnp.where(flying, n_u, 0.0)
            # +U jets turn +Q and +R, +V jets -Q and +R (ROTORQUE, KALMAN_FILTER.agc:84-93).
            torque = jnp.stack([(n_u + n_v) * _tau_r, (n_u - n_v) * _tau_q, n_p * _tau_p])
            state = jnp.concatenate(
                [
                    jnp.stack([dap[0] + 1.0]),
                    jnp.stack(st_p),
                    jnp.stack(st_v),
                    jnp.stack(st_u),
                    jnp.stack([jnp.abs(n_p) + jnp.abs(n_v) + jnp.abs(n_u), dap[14], dap[15]]),
                ]
            )
            return torque.astype(jnp.float64), state.astype(jnp.float64)

        @el.map
        def mass_props_dap(
            thrust: Thrust,
            dap: DapState,
            prop: Propellant,
            rcs_prop: RcsPropellant,
            landed: Landed,
        ) -> tuple[Propellant, RcsPropellant, el.Inertia]:
            dps_burn = thrust[0] / (isp * G0) * SIM_TIME_STEP
            rcs_burn = dap[13] * _jet_kg_s * SIM_TIME_STEP  # jets x on-fraction, 445 N each
            next_prop = jnp.maximum(prop[0] - dps_burn, 0.0)
            next_rcs_prop = jnp.maximum(rcs_prop[0] - rcs_burn, 0.0)
            mass = dry_mass + next_prop + next_rcs_prop
            inertia_scale = mass / total_mass
            inertia = jnp.where(landed[0] > 0.5, landed_inertia, base_inertia_diag * inertia_scale)
            return (
                jnp.array([next_prop], dtype=jnp.float64),
                jnp.array([next_rcs_prop], dtype=jnp.float64),
                el.SpatialInertia(mass, inertia),
            )

    if _variant == "DG":
        # Luminary 099's powered-descent DAP with the trim gimbal, per tick (lm_dap.dg_tick_xp, equal to
        # lm_dap.GtsDap every tick): TIMEGMBL sets ALLOWGTS; while no Q,R jet is on, GTS and RCS passes alternate on
        # Q,R (GTS: the drive law on R then Q; RCS: TJETLAW on V then U with FLAT 0.8 deg and AOS); P by TJETLAW;
        # AOSTASK every 2 s (1/ACCS, ACCDOT, TIMEGMBL, 1/ACCONT). The engine pivots L,PVT-CG (Luminary's fit) below
        # the centre of mass, so at zero gimbal the thrust passes through it; a gimbal angle gives T L sin(angle) of
        # torque (positive angles turn +Q, +R) and tilts the thrust (apply_main_thrust_dg). The gimbal moves at
        # 0.2 deg/s within +-6 deg. AOS = that offset acceleration, rates = the true body rates.
        # Body X = LM Z (R), Y = LM Y (Q), Z = LM X (P).
        _dg_jt = {k: (jnp.asarray(v, dtype=jnp.float64) if isinstance(v, np.ndarray) else v) for k, v in _dg_tab.items()}
        _dg_acc = lm_dap.jet_accels(16_153.2 * 0.45359237)
        _dg_tau_r = _dg_acc.r * 21_970.0
        _dg_tau_q = _dg_acc.q * 18_530.0
        _dg_tau_p = _dg_acc.p * 17_059.0
        _dg_jet_kg_s = RCS_THRUST_N / (RCS_ISP_S * G0)

        @el.map
        def attitude_control_dg(
            pos: el.WorldPos,
            vel: el.WorldVel,
            setpoint: AttitudeSetpoint,
            landed: Landed,
            inertia: el.Inertia,
            thrust: Thrust,
            dg: DgState,
        ) -> tuple[RcsTorque, DgState]:
            q_err = pos.angular().inverse() * setpoint
            v = q_err.vector()
            sgn = jnp.where(v[3] >= 0.0, 1.0, -1.0)
            vv = sgn * v[:3]
            s = jnp.linalg.norm(vv)
            # E = actual - desired (the AGC's sign): minus the rotation from actual to desired, body axes.
            err = -vv * (2.0 * jnp.arctan2(s, sgn * v[3])) / jnp.maximum(s, 1e-12)
            rate = pos.angular().inverse() @ vel.angular()
            mass = jnp.sum(inertia.mass())
            inertia_now = base_inertia_diag * (mass / total_mass)
            gq, gr = lm_dap.gimbal_angles(dg, jnp, SIM_TIME_STEP)
            tl = thrust[0] * lm_dap.lpvt_cg(mass)
            a_q = tl * jnp.sin(gq) / inertia_now[1]
            a_r = tl * jnp.sin(gr) / inertia_now[0]
            state, n_p, n_u, n_v = lm_dap.dg_tick_xp(
                dg, gq, gr, a_q, a_r, err[2], err[1], err[0], rate[2], rate[1], rate[0], thrust[0], mass,
                _dg_jt, jnp, SIM_TIME_STEP,
            )
            flying = landed[0] < 0.5
            n_p = jnp.where(flying, n_p, 0.0)
            n_v = jnp.where(flying, n_v, 0.0)
            n_u = jnp.where(flying, n_u, 0.0)
            # +U jets turn +Q and +R, +V jets -Q and +R (ROTORQUE, KALMAN_FILTER.agc:84-93).
            torque = jnp.stack([(n_u + n_v) * _dg_tau_r, (n_u - n_v) * _dg_tau_q, n_p * _dg_tau_p])
            state = state.at[13].set(jnp.abs(n_p) + jnp.abs(n_v) + jnp.abs(n_u))
            return torque.astype(jnp.float64), state.astype(jnp.float64)

        @el.map
        def mass_props_dg(
            thrust: Thrust,
            dg: DgState,
            prop: Propellant,
            rcs_prop: RcsPropellant,
            landed: Landed,
        ) -> tuple[Propellant, RcsPropellant, el.Inertia]:
            dps_burn = thrust[0] / (isp * G0) * SIM_TIME_STEP
            rcs_burn = dg[13] * _dg_jet_kg_s * SIM_TIME_STEP  # jets x on-fraction, 445 N each
            next_prop = jnp.maximum(prop[0] - dps_burn, 0.0)
            next_rcs_prop = jnp.maximum(rcs_prop[0] - rcs_burn, 0.0)
            mass = dry_mass + next_prop + next_rcs_prop
            inertia_scale = mass / total_mass
            inertia = jnp.where(landed[0] > 0.5, landed_inertia, base_inertia_diag * inertia_scale)
            return (
                jnp.array([next_prop], dtype=jnp.float64),
                jnp.array([next_rcs_prop], dtype=jnp.float64),
                el.SpatialInertia(mass, inertia),
            )

        @el.map
        def apply_main_thrust_dg(
            thrust: Thrust, force: el.Force, pos: el.WorldPos, inertia: el.Inertia, dg: DgState
        ) -> el.Force:
            # Pivot at (0, 0, -L) in body axes: thrust T (-sin gq, sin gr, ...) there gives torque T L (sin gr, sin gq, 0).
            sq, sr = jnp.sin(dg[29]), jnp.sin(dg[30])
            t = thrust[0]
            tl = t * lm_dap.lpvt_cg(jnp.sum(inertia.mass()))
            f_body = t * jnp.stack([-sq, sr, jnp.sqrt(jnp.maximum(1.0 - sq * sq - sr * sr, 0.0))])
            tau_body = jnp.stack([tl * sr, tl * sq, 0.0 * tl])
            return force + el.SpatialForce(linear=pos.angular() @ f_body, torque=pos.angular() @ tau_body)

    if _variant in ("DGE", "DGEC"):
        # As DG, with Luminary 099's rate derivation and offset estimator in the loop (lm_dap.dge_tick_xp, equal to
        # lm_dap.GtsDapE every tick). Every 100 ms pass the DAP reads the CDU angles of an IMU whose stable member is
        # the world frame (x downrange, y crossrange, z up; 2^15 counts a turn), derives the body rates through the
        # trap filter with the jet feed-forward, and estimates AOS from the gimbal-drive feed-forward and the trap
        # corrections; the jet laws, GTS, TIMEGMBL and 1/ACCONT use those estimates. The true offset accelerations
        # and body rates go into the state for the record only. Errors from the setpoint as in D and DG.
        # Body X = LM Z (R), Y = LM Y (Q), Z = LM X (P).
        # DGEC: the centre of gravity sits off the thrust axis by lm_dap.cg_offset_xp(mass) (Table A-I), so the thrust
        # torque is lm_dap.cg_torque_xp (zero at the trim angles, written to state slots 70, 71 for the record).
        _cg = _variant == "DGEC"
        _dg_jt = {k: (jnp.asarray(v, dtype=jnp.float64) if isinstance(v, np.ndarray) else v) for k, v in _dg_tab.items()}
        _dg_acc = lm_dap.jet_accels(16_153.2 * 0.45359237)
        _dg_tau_r = _dg_acc.r * 21_970.0
        _dg_tau_q = _dg_acc.q * 18_530.0
        _dg_tau_p = _dg_acc.p * 17_059.0
        _dg_jet_kg_s = RCS_THRUST_N / (RCS_ISP_S * G0)
        _ex = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64)
        _ey = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
        _ez = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64)

        @el.map
        def attitude_control_dge(
            pos: el.WorldPos,
            vel: el.WorldVel,
            setpoint: AttitudeSetpoint,
            landed: Landed,
            inertia: el.Inertia,
            thrust: Thrust,
            dge: DgeState,
        ) -> tuple[RcsTorque, DgeState]:
            q_err = pos.angular().inverse() * setpoint
            v = q_err.vector()
            sgn = jnp.where(v[3] >= 0.0, 1.0, -1.0)
            vv = sgn * v[:3]
            s = jnp.linalg.norm(vv)
            # E = actual - desired (the AGC's sign): minus the rotation from actual to desired, body axes.
            err = -vv * (2.0 * jnp.arctan2(s, sgn * v[3])) / jnp.maximum(s, 1e-12)
            rate = pos.angular().inverse() @ vel.angular()
            mass = jnp.sum(inertia.mass())
            inertia_now = base_inertia_diag * (mass / total_mass)
            gq, gr = lm_dap.gimbal_angles(dge, jnp, SIM_TIME_STEP)
            if _cg:
                l_pvt = lm_dap.lpvt_cg(mass)
                ox, oy = lm_dap.cg_offset_xp(mass)
                tau_r, tau_q, _ = lm_dap.cg_torque_xp(thrust[0], l_pvt, jnp.sin(gq), jnp.sin(gr), ox, oy, jnp)
                a_q = tau_q / inertia_now[1]
                a_r = tau_r / inertia_now[0]
            else:
                tl = thrust[0] * lm_dap.lpvt_cg(mass)
                a_q = tl * jnp.sin(gq) / inertia_now[1]
                a_r = tl * jnp.sin(gr) / inertia_now[0]
            att = pos.angular()
            cdu = lm_dap.cdu_counts_xp(att @ _ex, att @ _ey, att @ _ez, jnp)
            state, n_p, n_u, n_v = lm_dap.dge_tick_xp(
                dge, gq, gr, cdu, err[2], err[1], err[0], thrust[0], mass, _dg_jt, jnp, SIM_TIME_STEP,
                (a_q, a_r, rate[2], rate[1], rate[0]),
            )
            flying = landed[0] < 0.5
            n_p = jnp.where(flying, n_p, 0.0)
            n_v = jnp.where(flying, n_v, 0.0)
            n_u = jnp.where(flying, n_u, 0.0)
            # +U jets turn +Q and +R, +V jets -Q and +R (ROTORQUE, KALMAN_FILTER.agc:84-93).
            torque = jnp.stack([(n_u + n_v) * _dg_tau_r, (n_u - n_v) * _dg_tau_q, n_p * _dg_tau_p])
            state = state.at[13].set(jnp.abs(n_p) + jnp.abs(n_v) + jnp.abs(n_u))
            if _cg:
                trim_q, trim_r = lm_dap.cg_trim_xp(ox, oy, l_pvt, jnp)
                state = state.at[70].set(trim_q).at[71].set(trim_r)
            return torque.astype(jnp.float64), state.astype(jnp.float64)

        @el.map
        def mass_props_dge(
            thrust: Thrust,
            dge: DgeState,
            prop: Propellant,
            rcs_prop: RcsPropellant,
            landed: Landed,
        ) -> tuple[Propellant, RcsPropellant, el.Inertia]:
            dps_burn = thrust[0] / (isp * G0) * SIM_TIME_STEP
            rcs_burn = dge[13] * _dg_jet_kg_s * SIM_TIME_STEP  # jets x on-fraction, 445 N each
            next_prop = jnp.maximum(prop[0] - dps_burn, 0.0)
            next_rcs_prop = jnp.maximum(rcs_prop[0] - rcs_burn, 0.0)
            mass = dry_mass + next_prop + next_rcs_prop
            inertia_scale = mass / total_mass
            inertia = jnp.where(landed[0] > 0.5, landed_inertia, base_inertia_diag * inertia_scale)
            return (
                jnp.array([next_prop], dtype=jnp.float64),
                jnp.array([next_rcs_prop], dtype=jnp.float64),
                el.SpatialInertia(mass, inertia),
            )

        @el.map
        def apply_main_thrust_dge(
            thrust: Thrust, force: el.Force, pos: el.WorldPos, inertia: el.Inertia, dge: DgeState
        ) -> el.Force:
            # As apply_main_thrust_dg: pivot at (0, 0, -L) in body axes. DGEC: at (-ox, -oy, -L) from the centre of gravity.
            sq, sr = jnp.sin(dge[29]), jnp.sin(dge[30])
            t = thrust[0]
            f_body = t * jnp.stack([-sq, sr, jnp.sqrt(jnp.maximum(1.0 - sq * sq - sr * sr, 0.0))])
            if _cg:
                m_now = jnp.sum(inertia.mass())
                ox, oy = lm_dap.cg_offset_xp(m_now)
                tau_body = jnp.stack(lm_dap.cg_torque_xp(t, lm_dap.lpvt_cg(m_now), sq, sr, ox, oy, jnp))
            else:
                tl = t * lm_dap.lpvt_cg(jnp.sum(inertia.mass()))
                tau_body = jnp.stack([tl * sr, tl * sq, 0.0 * tl])
            return force + el.SpatialForce(linear=pos.angular() @ f_body, torque=pos.angular() @ tau_body)

    @el.map
    def lunar_gravity(force: el.Force, inertia: el.Inertia, vel: el.WorldVel) -> el.Force:
        # Flat-world stand-in for the orbital centrifugal relief: a vehicle
        # moving horizontally at v needs v^2/R less thrust to hold altitude.
        # At the braking-phase ~830 m/s this is ~0.40 m/s^2 (a quarter of
        # lunar gravity) and it is what made the real P63 fuel budget close.
        v_h_sq = jnp.sum(vel.linear()[:2] ** 2)
        g_eff = jnp.maximum(lunar_g - v_h_sq / R_MOON_M, 0.0)
        return force + el.SpatialForce(
            linear=jnp.array([0.0, 0.0, -1.0], dtype=jnp.float64) * g_eff * inertia.mass()
        )

    @el.map
    def apply_main_thrust(thrust: Thrust, force: el.Force, pos: el.WorldPos) -> el.Force:
        thrust_body = jnp.array([0.0, 0.0, thrust[0]], dtype=jnp.float64)
        return force + el.SpatialForce(linear=pos.angular() @ thrust_body)

    @el.map
    def apply_rcs_torque(torque: RcsTorque, force: el.Force, pos: el.WorldPos) -> el.Force:
        return force + el.SpatialForce(torque=pos.angular() @ torque)

    @el.map
    def ground_contact(
        pos: el.WorldPos,
        vel: el.WorldVel,
        landed: Landed,
        touchdown_speed: TouchdownSpeed,
        touchdown_horizontal_speed: TouchdownHorizontalSpeed,
    ) -> tuple[el.WorldPos, el.WorldVel, Landed, TouchdownSpeed, TouchdownHorizontalSpeed]:
        altitude = pos.linear()[2]
        vertical_speed = vel.linear()[2]
        # Pad bottoms are FOOTPAD_HEIGHT_M below the entity origin (KDL translate).
        contact = altitude <= FOOTPAD_HEIGHT_M
        was_landed = landed[0] > 0.5
        landed_now = jnp.logical_or(was_landed, contact)
        # Latch impact speeds on the contact tick, before velocity is zeroed.
        first_contact = jnp.logical_and(~was_landed, contact)
        impact_speed = jnp.where(first_contact, jnp.abs(vertical_speed), touchdown_speed[0])
        impact_horizontal = jnp.where(
            first_contact,
            jnp.linalg.norm(vel.linear()[:2]),
            touchdown_horizontal_speed[0],
        )
        linear_pos = jnp.where(landed_now, pos.linear().at[2].set(FOOTPAD_HEIGHT_M), pos.linear())
        linear_vel = jnp.where(landed_now, jnp.zeros(3, dtype=jnp.float64), vel.linear())
        angular_vel = jnp.where(landed_now, jnp.zeros(3, dtype=jnp.float64), vel.angular())
        return (
            el.SpatialTransform(linear=linear_pos, angular=pos.angular()),
            el.SpatialMotion(linear=linear_vel, angular=angular_vel),
            jnp.array([jnp.where(landed_now, 1.0, 0.0)], dtype=jnp.float64),
            jnp.array([impact_speed], dtype=jnp.float64),
            jnp.array([impact_horizontal], dtype=jnp.float64),
        )

    @el.map
    def derive_telemetry(
        pos: el.WorldPos, vel: el.WorldVel
    ) -> tuple[Altitude, VerticalSpeed, HorizontalSpeed, Pitch]:
        body_up = pos.angular() @ jnp.array([0.0, 0.0, 1.0], dtype=jnp.float64)
        pitch = jnp.rad2deg(jnp.arccos(jnp.clip(body_up[2], -1.0, 1.0)))
        return (
            jnp.array([pos.linear()[2]], dtype=jnp.float64),
            jnp.array([vel.linear()[2]], dtype=jnp.float64),
            jnp.array([jnp.linalg.norm(vel.linear()[:2])], dtype=jnp.float64),
            jnp.array([pitch], dtype=jnp.float64),
        )

    @el.map
    def thrust_visualization(
        thrust: Thrust, torque: RcsTorque, pos: el.WorldPos
    ) -> tuple[MainThrustViz, RcsTorqueViz, RcsThrusterViz, DustViz]:
        torque_norm = torque / RCS_AXIS_TORQUE_LIMIT_NM
        raw_per_thruster = jnp.maximum(0.0, torque_norm[RCS_THRUSTER_AXIS] * RCS_THRUSTER_SIGN)
        # Particle visibility is nonlinear: keep the physics torque unchanged,
        # but make small attitude-control pulses visible in the editor.
        per_thruster = jnp.where(
            raw_per_thruster > RCS_THRUSTER_VIZ_MIN_RAW_LEVEL,
            jnp.sqrt(raw_per_thruster),
            0.0,
        )
        throttle_fraction = thrust[0] / DPS_MAX_THRUST_N
        # Ground-effect dust: plume impingement = throttle × proximity of the
        # pads to the surface. Zero above onset AGL; once landed, hold a brief
        # residual so the sheet is visible at contact (engine may already be
        # near idle).
        pad_agl = jnp.maximum(pos.linear()[2] - FOOTPAD_HEIGHT_M, 0.0)
        proximity = jnp.clip((DUST_ONSET_AGL_M - pad_agl) / DUST_ONSET_AGL_M, 0.0, 1.0)
        dust = jnp.sqrt(proximity) * jnp.maximum(throttle_fraction, 0.15 * proximity)
        return (
            jnp.array([0.0, 0.0, throttle_fraction], dtype=jnp.float64),
            torque_norm,
            per_thruster,
            jnp.array([dust], dtype=jnp.float64),
        )

    ref_time = jnp.asarray(REF_TIME_S)
    ref_altitude = jnp.asarray(REF_ALTITUDE_M)
    ref_rate = jnp.asarray(REF_RATE_MPS)
    ref_pitch = jnp.asarray(REF_PITCH_DEG)
    ref_slant = jnp.asarray(REF_SLANT_RANGE_M)
    ref_hspeed = jnp.asarray(REF_HSPEED_MPS)
    ref_downrange = jnp.asarray(REF_DOWNRANGE_M)

    @el.system
    def truth_playback(
        tick: el.Query[el.SimulationTick],
        truth: el.Query[TruthMarker],
    ) -> el.Query[el.WorldPos, Altitude, VerticalSpeed, HorizontalSpeed, SlantRange, Pitch]:
        """Replay the recorded Apollo 11 descent on the kinematic truth ghost."""

        t_s = tick[0] * SIM_TIME_STEP
        altitude = jnp.interp(t_s, ref_time, ref_altitude)
        rate = jnp.interp(t_s, ref_time, ref_rate)
        hspeed = jnp.interp(t_s, ref_time, ref_hspeed)
        slant = jnp.interp(t_s, ref_time, ref_slant)
        downrange = jnp.interp(t_s, ref_time, ref_downrange)
        pitch_deg = jnp.abs(jnp.interp(t_s, ref_time, ref_pitch))
        attitude = el.Quaternion.from_axis_angle(
            jnp.array([0.0, 1.0, 0.0]), -jnp.deg2rad(pitch_deg)
        )
        pose = el.SpatialTransform(
            angular=attitude,
            linear=jnp.array([downrange, 30.0, altitude]),
        )
        return truth.map(
            (el.WorldPos, Altitude, VerticalSpeed, HorizontalSpeed, SlantRange, Pitch),
            lambda _marker: (
                pose,
                jnp.array([altitude]),
                jnp.array([rate]),
                jnp.array([hspeed]),
                jnp.array([slant]),
                jnp.array([pitch_deg]),
            ),
        )

    world.schematic(build_schematic(), "apollo-lander.kdl")

    if _variant == "D":
        non_effectors = engine_response | attitude_control_dap | mass_props_dap | thrust_visualization
    elif _variant == "DG":
        non_effectors = engine_response | attitude_control_dg | mass_props_dg | thrust_visualization
    elif _variant in ("DGE", "DGEC"):
        non_effectors = engine_response | attitude_control_dge | mass_props_dge | thrust_visualization
    else:
        non_effectors = engine_response | attitude_control | mass_props | thrust_visualization
    if _variant == "DG":
        effectors = lunar_gravity | apply_main_thrust_dg | apply_rcs_torque
    elif _variant in ("DGE", "DGEC"):
        effectors = lunar_gravity | apply_main_thrust_dge | apply_rcs_torque
    else:
        effectors = lunar_gravity | apply_main_thrust | apply_rcs_torque
    return (
        world,
        truth_playback
        | non_effectors
        | el.six_dof(sys=effectors, integrator=el.Integrator.SemiImplicit)
        | ground_contact
        | derive_telemetry,
    )
