"""Apollo 11 LM RCS jet-firing law, ported from Luminary 099 (SI units).

Ported code (file:line in the Luminary099 directory of chrislgarry/Apollo-11)
    TJETLAW ........... TJET_LAW.agc:91-503             phase-plane jet-time law
    1/ACCS F(MASS) .... AOSTASK_AND_AOSJOB.agc:109-258  jet accelerations vs mass
    1/ACCONT .......... AOSTASK_AND_AOSJOB.agc:592-1059 48-word block TJETLAW indexes
    ROT-TOUV .......... Q,R-AXES_RCS_AUTOPILOT.agc:778-803
    jet timing ........ Q,R-AXES_RCS_AUTOPILOT.agc:517-706, P-AXIS_RCS_AUTOPILOT.agc:830-963,
                        KALMAN_FILTER.agc:37-83 (RATELOOP carry-over of TJ)
    trim gimbal (GTS) . TRIM_GIMBAL_CONTROL_SYSTEM.agc:44-440, QR:59-63, 437-466,
                        PAX:387-447, AOS:255-348 (see the GTS section below)
    rate and AOS ...... P-AXIS_RCS_AUTOPILOT.agc:52-57, 138-377, KALMAN_FILTER.agc:37-93,
    estimator           DAPIDLER_PROGRAM.agc:96-165 (see the estimator section below)
    constants ......... FIXED_FIXED_CONSTANT_POOL.agc, CONTROLLED_CONSTANTS.agc
Shortened below to TJET, AOS, QR, PAX, KAL, ERAS (ERASABLE_ASSIGNMENTS.agc).

Case: undocked LM with descent stage, DPS burning (DRIFTBIT = 0), AUTO, no jet failures,
no translation (SENSETYP = 0), ALLOWGTS = 0, AOS input (0 in use).  The drift and
GTS-near variants (FLAT > 0) and nonzero AOS are implemented as options because they
only change 1/ACCONT's outputs.  GtsDap and dg_tick_xp add the trim gimbal: ALLOWGTS set
by TIMEGMBL, GTS and RCS passes on Q,R, AOS from the gimbal's offset acceleration.
GtsDapE and dge_tick_xp add Luminary's estimator: rates derived from the IMU's CDU angles
with the jet-fed trap filter, AOS from the drive feed-forward and the trap corrections.

Fixed point
    Every quantity is an AGC single-precision word ("count"; one count = scale/2**14)
    and the AGC arithmetic is reproduced: MP keeps the high word truncated toward zero,
    DV truncates, DEC constants are the assembled 14-bit values.  Inputs are quantized
    on entry (E truncated to pi/2**14 rad, EDOT to (pi/4)/2**14 rad/s, both saturated
    at full scale); jet times come out in T6 counts of 0.625 ms.

Sign conventions
    E = actual - desired attitude about the axis, EDOT = actual - desired body rate
    (QERRCALC QR:474-500, PURGENCY PAX:923-926, QRAXIS PAX:1043-1050).  A positive jet
    time fires the jets that give positive angular acceleration about the axis
    (+P, +U, +V).  +U jets accelerate +Q and +R, +V jets accelerate -Q and +R
    (ROTORQUE KAL:84-93).  U, V errors and rates come from Q, R through ROT-TOUV.

The phase plane
    TJETLAW reflects the lower half plane: if EDOT <= 0 (zero included) it negates E and
    EDOT and remembers a negative sense (TJET:100-116), so everything below is written
    for EDOT >= 0, where E > 0 means the error is growing.  a = acceleration of the jets
    that would fire (2 jets unless SENSETYP asks for 1), ACOAST = assumed deceleration
    while coasting (AMIN = pi/128 rad/s^2 = 1.41 deg/s^2 when AOS = 0).

    Rough laws (scaling escapes, TJET:426-503; always 2 jets):
      |E| >= pi/16 (11.25 deg)
        RUFLAW2  E >= +11.25 deg: fire to a rate of 6.5 deg/s back toward zero,
                 TJ = (6.5 deg/s + EDOT)/a.
        RUFLAW1  E <= -11.25 deg (moving toward zero): above 6.5 deg/s brake to
                 6.5 deg/s, below it accelerate to 6.5 deg/s.
      |E| < 11.25 deg and EDOT >= pi/32 (5.625 deg/s)
        RUFLAW3  coast while E + EDOT^2/(2a) <= FIREDB, else fire a full period.
      Computed times run up to 4 s; anything over 150 ms keeps the jets on to the next
      100 ms pass, which recomputes.

    Fine law (|E| < 11.25 deg, EDOT < 5.625 deg/s):
      FIREFCT = FIREDB - E - EDOT^2/(2a), distance to the firing parabola (TJET:177-187).
      Zone 1   FIREFCT + FLAT <= 0 (past the firing parabola): brake and reverse.
               TJ = TTOAXIS + dt, TTOAXIS = EDOT/a, dt^2/2 = H,
               H = (FIREFCT + FLAT - AXISDIST) * ACCFUN, ACCFUN = -1/(a (1 + a/ACOAST)):
               after the burn a coast at ACOAST would stop at E = FIREDB - AXISDIST.
               sqrt is replaced by chords: dt = H/.025 below 50 ms, H/.1 + .0375 above;
               a total over 150 ms gives FULLTIME (TJET:367-414).
      Zones 2,3  FIREFCT + FLAT > 0 >= FIREFCT, a strip of width FLAT before the parabola,
               only when FLAT > 0 (drifting flight or GTS near): zone 2 fires TTOAXIS
               (null the rate); zone 3 (TTOAXIS <= ZONE3LIM) fires one 7.5 ms minimum
               impulse (TJET:341-365).
      Zone 4   FIREFCT > 0 and E + EDOT^2/(2 ACOAST) + COASTDB > 0: coast, unless the
               jets are already firing against EDOT and the target is still reachable
               (TJET:201-235).
      Zone 5   E + EDOT^2/(2 ACOAST) + COASTDB <= 0: coasting at ACOAST the vehicle would
               stop short of -COASTDB (outside the deadband, too slow toward it): fire
               toward the deadband for t with t^2 + 2 TTOAXIS t - 2H = 0,
               H = (that function) * ACCFUN, approximated by H/(TTOAXIS + .025) below
               50 ms and (H + .00375)/(TTOAXIS + .1) to 150 ms; longer gives FULLTIME
               (TJET:237-323).
      Computed times <= 20 ms are dropped (CHKMINTJ TJET:416-423); FULLTIME = 250 ms
      (TJET:277-280) only guarantees the jets stay on past the next pass.

    With AOS = 0, powered, no GTS: FLAT = 0 so zones 2 and 3 cannot occur; FIREDB =
    COASTDB = DB, AXISDIST = 0, ACOAST = AMIN, and the zone-4 keep-firing branch never
    fires (it needs AXISDIST > FIREFCT > 0).

Public API
    jet_accels(mass_kg)                        -> JetAccels (1JACCP/Q/R/U/V, COEFFQ/R, EPSILON)
    accont(mass_kg, db_rad, aos_u, aos_v)      -> DapParams (per-axis 16-slot blocks, FLAT,
                                                  ZONE3LIM, ACCSWU/V)
    rot_to_uv(q, r, coeffq, coeffr)            -> (u, v)
    tjetlaw(e, edot, axis, prm, sensetyp=0)    -> TJetOut (scalar, mirrors the AGC branches)
    tjetlaw_xp(e, edot, axis_prm, xp, ...)     -> TJetOut of arrays (branch-free; numpy or
                                                  jax.numpy with float64 -> identical results)
    AxisJetTimer, JetState                     -> per-pass jet timing for closed-loop use
    sim_tables(db_rad), axis_tick_xp(...)      -> the RCS law per simulator tick (variant D)
    lpvt_cg(mass_kg)                           -> L,PVT-CG, engine pivot to centre of mass (m)
    gts_negu(theta, omega, alpha, k)           -> the GTS drive law's NEGU (scalar; _xp twin)
    uv_words(aos_w, j1u, db, flat)             -> 1/ACCONT's U or V block (scalar; _xp twin)
    dg_tables(db_rad), dg_initial_state(...)   -> per-mass tables and the start state
    GtsDap                                     -> the DAP with the trim gimbal, scalar reference
    gimbal_angles(s, xp, dt), dg_tick_xp(...)  -> the same per simulator tick, branch-free
                                                  (numpy or jax.numpy; variant DG)
    cdu_counts_xp(bx, by, bz, xp)              -> CDUX, CDUY, CDUZ of a body attitude
    RateEstimator, est_pass_xp(...)            -> the rate and AOS estimator per pass
    dge_tables, dge_initial_state, GtsDapE,    -> GtsDap with the estimator, scalar and per
    dge_tick_xp(...)                              simulator tick (variant DGE)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import NamedTuple, Optional

# ---------------------------------------------------------------------------------------
# AGC fixed-point helpers
# ---------------------------------------------------------------------------------------

B14 = 16384  # counts in a full-scale fraction (sign + 14 bits)


def _dec(x: float) -> int:
    """Assembled value of 'DEC x' in counts (rounded to nearest)."""
    n = int(math.floor(abs(x) * B14 + 0.5))
    return -n if x < 0 else n


def _dec2(x: float) -> int:
    """Assembled value of '2DEC x' as one 28-bit integer (high word * 2**14 + low word)."""
    n = int(math.floor(abs(x) * B14 * B14 + 0.5))
    return -n if x < 0 else n


def _tdiv(n: int, d: int) -> int:
    """Integer quotient truncated toward zero (AGC DV, and MP high word with d = 2**14)."""
    q = abs(n) // abs(d)
    return q if (n < 0) == (d < 0) else -q


def _mp(a: int, b: int) -> int:
    """High word of AGC MP / SQUARE: a*b/2**14 truncated toward zero."""
    return _tdiv(a * b, B14)


def _round_away(x: float) -> int:
    n = int(math.floor(abs(x) + 0.5))
    return -n if x < 0 else n


# ---------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------

# FIXED_FIXED_CONSTANT_POOL.agc
POSMAX = 0o37777       # 16383                                   (:36)
NEGMAX = -POSMAX       # BIT15 read as a number                  (:259)
BIT4, BIT5, BIT6 = 8, 16, 32                                     # (:54-56)
BIT8, BIT9, BIT11, BIT12, BIT13, BIT14 = 128, 256, 1024, 2048, 4096, 8192   # (:46-52)
NEG2 = -2              # OCT 77775                               (:215)
M1_8 = -2048           # "-1/8" OCT 73777                        (:206)

# Scales: value of a full-scale fraction (1.0); one count = scale / 2**14.
SC_E = math.pi              # E on entry to TJETLAW, rad                (TJET:118)
SC_ANG = math.pi / 4        # fine E, DB, FIREDB, COASTDB, AXISDIST, FLAT, FIREFCT, rad
SC_RATE = math.pi / 4       # EDOT, rad/s                               (TJET:134)
SC_INV = 2 ** 7 / math.pi   # 1/ANET, 1/ACOAST, ACCFCTZ1/Z5, s^2/rad    (TJET:253, AOS:947)
SC_TJ = 4.0                 # jet time inside TJETLAW, s                (TJET:280-285)
SC_T6 = 10.24               # TJP/TJU/TJV and TIME6, s                  (TJET:510-511)
SC_JPQR = math.pi / 4       # 1JACC, 1JACCQ, 1JACCR, rad/s^2            (ERAS:1855-1857)
SC_JUV = math.pi / 2        # 1JACCU, 1JACCV, AOSU, AOSV, rad/s^2       (ERAS:1858-1859, 1870-1873)
SC_MASS = 2.0 ** 16         # LEMMASS, kg (4 kg per count)              (AOS:274, CONTROLLED_CONSTANTS:220-222)

LSB_E = SC_E / B14
LSB_ANG = SC_ANG / B14
LSB_RATE = SC_RATE / B14
LSB_INV = SC_INV / B14
LSB_TJ = SC_TJ / B14
T6_LSB = SC_T6 / B14        # 0.000625 s

# TJET_LAW.agc constants (:507-526)
AXISDIFF = {"P": -16, "U": 0, "V": 16}   # block offset of each axis from U (:507-509)
AXISCTR = {"P": -1, "U": 0, "V": 1}      # (:45-47)
SENSOR = 0o14400            # 6400 = 4 s / 10.24 s (:510)
M3DEG = _dec(-.06667)       # -1092  -3 deg at 45 deg (:512)
M0112A8 = _dec(-.00141)     # -23    -.01125 s^2 at 8 (:513)
P1AT4 = _dec(.025)          # 410    .1 s at 4 (:514)
P1AT2 = _dec(.05)           # 819    .1 s at 2 (:515)
P0375AT4 = _dec(.00938)     # 154    .0375 s at 4 (:516)
M025AT2 = _dec(-.0125)      # -205   -.025 s at 2 (:517)
M025AT4 = _dec(-.00625)     # -102   -.025 s at 4 (:518)
M05AT2 = _dec(-.025)        # -410   -.05 s at 2 (:519)
M15AT2 = _dec(-.075)        # -1229  -.15 s at 2 (:520)
P00375A8 = _dec2(.00375 / 8)  # 125829 = 2DEC .00375 B-3, .00375 s^2 at 8 (:521)
MTJMAX = _dec(-.0375)       # -614   -150 ms at 4 s (:523)
TJMIN = _dec(.005)          # 82     20 ms at 4 s (:524)
MTJMIN = _dec(-.005)        # -82    (:525)
RUFRATE = _dec(.1444)       # 2366   6.5 deg/s at pi/4 (:526)
FULLTIME = BIT11            # 1024 = 250 ms at 4 s (:280)
ZONE3IMP = BIT6             # 32 = 7.8125 ms at 4 s -> 12 T6 counts = 7.5 ms (:362)

# P-AXIS_RCS_AUTOPILOT.agc
MFOURDEG = _dec(-.08888)    # -1456  -4 deg at 45 deg (:964)
M160MST6 = -256             # (:963)
P150MST6 = 240              # (:1026)
M136MST6 = -218             # (:1009)
MINTIMES = 22               # +-22 T6 counts, 13.75 ms (:1037-1038)
# Q,R-AXES_RCS_AUTOPILOT.agc
TJMINT6 = 22                # +TJMINT6, 13.75 ms (:706)
M150MS = -240               # -150MS (:708)
# KALMAN_FILTER.agc
M100MST6 = -160             # (:95)

# AOSTASK_AND_AOSJOB.agc 1/ACCS, 1/ACCONT constants
ZONE3MAX = _dec(.004375)    # 72   17.5 ms at 4 s (:1054)
FLATVAL = _dec(.01778)      # 291  0.8 deg at pi/4 (:1055)
M03RS2 = -256               # -.03R/S2 = OCT 77377 = -pi/128 at pi/2 = -AMIN (:1056)
P0125RS = BIT8              # .0125RS = AMIN/2 (:1058)
INV03 = POSMAX              # 1/.03 = 1/AMIN at 2^7/pi (:1059)
M1875 = _dec(-.18750)       # -3072 (:581)
C35356 = _dec(.35356)       # 5793 (:463)
C7071 = _dec(.70711)        # 11585 (:465)
CM7071 = _dec(-.70711)      # -11585 (:466)
MEPSMAX = _dec(-.42265)     # -6925 (:467)
# Descent curve fits 1JACC = A/(MASS + C) + B (:417-449): A is 2DEC, B and C are DEC.
_DESC_COEF = {               # A (rad/s^2 * 2^16 kg at pi/4), B (pi/4), C (2^16 kg)
    "P": (.0059347674, .002989, .008721),    # :429, :444, :445
    "Q": (.0014979264, .018791, -.068163),   # :431, :446, :447
    "R": (.0010451889, .021345, -.066027),   # :433, :448, :449
}
HIDESCNT = _dec(15300 / SC_MASS)   # 3825   max descent LM mass (CONTROLLED_CONSTANTS:221)
LODESCNT = _dec(1750 / SC_MASS)    # 438    min descent stage alone (CONTROLLED_CONSTANTS:222)
FULLAPS_KG = 5050.0                # nominal full ascent mass (CONTROLLED_CONSTANTS:206); used
                                   # here as the default for the HIASCENT pad load (ERAS:1681)

# Deadbands (DAP_INTERFACE_SUBROUTINES.agc)
POWERDB = _dec(.02222)      # 364 = 0.99976 deg; set by PFLITEDB (:102-107, :111), called
                            # from P63 (THE_LUNAR_LANDING.agc:227-229)
NARROWDB = 0o155            # 0.3 deg (:108)
WIDEDB = 0o3434             # 5.0 deg (:110)
POWERDB_RAD = POWERDB * LSB_ANG

# Branch codes returned in TJetOut.branch (the terminal step that set TJ)
BR_COAST = 0       # COASTTJ by decision (TJET:206-211, 216-220, 225-232, 490-492)
BR_FULL_TT = 1     # Z123COMP: TTOAXIS > 150 ms -> FULLTIME (TJET:335-338)
BR_FULL_Z1 = 2     # zone 1: .5(.15 - TTOAXIS)^2 <= H -> FULLTIME (TJET:381-388)
BR_Z1_F3 = 3       # zone 1 FORMULA3 H/.025 + TTOAXIS (TJET:392-395, 410-414)
BR_Z1_LONG = 4     # zone 1 H/.1 + TTOAXIS + .0375 (TJET:400-406)
BR_ZONE2 = 5       # TJ = TTOAXIS (TJET:359-360)
BR_ZONE3 = 6       # one-jet minimum impulse, or 0 if EDOT = 0 (TJET:361-365)
BR_Z5_F1 = 7       # zone 5 FORMULA1 (TJET:258-265, 301-308)
BR_Z5_F2 = 8       # zone 5 FORMULA2 (TJET:267-275, 312-323)
BR_Z5_FULL = 9     # zone 5 over 150 ms -> FULLTIME (TJET:277-280)
BR_RUF_CALC = 10   # RUFLAW12 computed time (TJET:445-458)
BR_RUF_FULL = 11   # RUFLAW12 >= 4 s, or RUFLAW2 overflow -> FULLTIME (TJET:448-453, 473-475)
BR_R3_FIRE = 12    # RUFLAW3 above the switching curve -> FULLTIME (TJET:493)
BR_MINZERO = 13    # computed time <= 20 ms -> 0 (CHKMINTJ TJET:419-421)
BRANCH_NAMES = {
    BR_COAST: "coast", BR_FULL_TT: "FULLTIME (TTOAXIS>150ms)", BR_FULL_Z1: "FULLTIME (zone 1)",
    BR_Z1_F3: "zone1 FORMULA3", BR_Z1_LONG: "zone1 H/.1+T+.0375", BR_ZONE2: "zone2 TTOAXIS",
    BR_ZONE3: "zone3 min impulse", BR_Z5_F1: "zone5 FORMULA1", BR_Z5_F2: "zone5 FORMULA2",
    BR_Z5_FULL: "FULLTIME (zone 5)", BR_RUF_CALC: "RUFLAW12 time", BR_RUF_FULL: "FULLTIME (rough)",
    BR_R3_FIRE: "RUFLAW3 fire", BR_MINZERO: "<=20 ms dropped",
}
# Zone codes returned in TJetOut.zone: 1-5 fine-law zones (zone 4 includes the keep-firing
# continuation), 10 RUFLAW1 below 6.5 deg/s (SMALRATE), 11 RUFLAW1 above it, 12 RUFLAW2,
# 13 RUFLAW3.
ZONE_NAMES = {1: "zone 1", 2: "zone 2", 3: "zone 3", 4: "zone 4", 5: "zone 5",
              10: "RUFLAW1 accel", 11: "RUFLAW1 brake", 12: "RUFLAW2", 13: "RUFLAW3"}

# ---------------------------------------------------------------------------------------
# Jet accelerations (1/ACCS)
# ---------------------------------------------------------------------------------------


class JetAccels(NamedTuple):
    p: float            # 1JACC  rad/s^2, one P jet (P-axis acceleration)
    q: float            # 1JACCQ rad/s^2, Q acceleration of one U or V jet
    r: float            # 1JACCR rad/s^2, R acceleration of one U or V jet
    u: float            # 1JACCU rad/s^2, U-axis acceleration of one U jet
    v: float            # 1JACCV (= 1JACCU)
    coeffq: float       # COEFFQ (ROT-TOUV), negative
    coeffr: float       # COEFFR
    epsilon: float      # EPSILON = 1 - IQ/IR
    mass_used_kg: float  # LEMMASS after the AGC mass limits (4 kg resolution if quantized)
    words: dict         # AGC words (counts) when quantize=True, else {}


def jet_accels(mass_kg: float, *, hiascent_kg: float = FULLAPS_KG,
               quantize: bool = True) -> JetAccels:
    """1/ACCS for the undocked LM with the descent stage (AOS:109-258).

    quantize=True reproduces the AGC words (assembled constants, DV/MP truncation);
    quantize=False evaluates the same formulas in floating point with the decimal
    constants (smooth in mass).  hiascent_kg is the HIASCENT pad load (ERAS:1681), which
    only sets the lower mass limit LODESCNT + HIASCENT (AOS:159-164).
    """
    lo_lim = LODESCNT + _dec(hiascent_kg / SC_MASS)
    if not quantize:
        m = min(max(mass_kg, lo_lim * 4.0), HIDESCNT * 4.0)
        f = {k: (a / (m / SC_MASS + c) + b) * SC_JPQR for k, (a, b, c) in _DESC_COEF.items()}
        jq, jr = f["Q"], f["R"]
        if jq > jr:
            eps = min(1.0 - jr / jq, .42265)
            cr = .70711 + .35356 * eps
            cq = (eps - 1.0) * cr
        else:
            eps = min(1.0 - jq / jr, .42265)
            cq = -.70711 - .35356 * eps
            cr = (1.0 - eps) * -cq
        ju = -cq * jq + cr * jr
        return JetAccels(f["P"], jq, jr, ju, ju, cq, cr, eps, m, {})

    # LEMMASS = high word of MASS (DP at 2^16 kg) for the undocked LM (AOS:111-117)
    lem = int(math.floor(mass_kg * B14 / SC_MASS))
    if HIDESCNT - lem <= 0:          # AOS:155-158 -> MASSFIX (143): LEMMASS = HIDESCNT
        lem = HIDESCNT
    elif lo_lim - lem > 0:           # AOS:159-164 -> MASSFIX: LEMMASS = LODESCNT + HIASCENT
        lem = lo_lim
    w = {}
    rem = 0
    for ax in ("R", "Q", "P"):       # STCTR loop J = 2, 1, 0 (AOS:171-195)
        a, b, c = _DESC_COEF[ax]
        a_dp, b_w, c_w = _dec2(a), _dec(b), _dec(c)
        mc = lem + c_w               # AOS:177-180 MASS + C
        q = _tdiv(a_dp, mc)          # AOS:182-186 DCA INERCONA; DV MPAC+2
        rem = a_dp - q * mc          # DV remainder stays in L
        w["1JACC" + ("" if ax == "P" else ax)] = q + b_w   # AOS:187-190 AD INERCONB
    jp, jq, jr = w["1JACC"], w["1JACCQ"], w["1JACCR"]
    diff = jq - jr                   # COMMEQS AOS:200-201
    if diff > 0:                     # AOS:202-203 (BZMF BIGIQ not taken: IR > IQ)
        # AOS:204-206 DV 1JACCQ; L still holds the remainder of the last F(MASS) DV.
        eps = _tdiv(diff * B14 + rem, jq)
        if eps + MEPSMAX > 0:        # AOS:207-211 limit .42265
            eps = -MEPSMAX
        cr = _mp(eps, C35356) + C7071          # AOS:212-216
        cq = _mp(-POSMAX + eps, cr)            # AOS:217-221
    else:
        # BIGIQ AOS:223-242.  Not reached by the descent fit inside the mass limits;
        # the L carry is ignored here.
        meps = _tdiv(diff * B14, jr)
        if -meps + MEPSMAX > 0:
            meps = MEPSMAX
        cq = _mp(meps, C35356) + CM7071        # AOS:233-237
        cr = _mp(-meps + NEGMAX, cq)           # AOS:238-242
        eps = -meps
    t1 = _mp(-cq, jq)                          # JACCUV AOS:243-246
    ju = _mp(_mp(cr, jr) + t1, BIT14)          # AOS:247-254 rescaled pi/4 -> pi/2
    w.update({"1JACCU": ju, "1JACCV": ju, "EPSILON": eps, "COEFFQ": cq, "COEFFR": cr,
              "LEMMASS": lem})
    return JetAccels(jp * SC_JPQR / B14, jq * SC_JPQR / B14, jr * SC_JPQR / B14,
                     ju * SC_JUV / B14, ju * SC_JUV / B14, cq / B14, cr / B14, eps / B14,
                     lem * SC_MASS / B14, w)


def rot_to_uv(q, r, coeffq, coeffr):
    """ROT-TOUV (QR:778-803): Q,R components -> non-orthogonal U,V components.

    Returns (u, v) = (-COEFFQ*Q + COEFFR*R, COEFFQ*Q + COEFFR*R): the A register (U,
    :796-797) and the L register (V, :789-791, :802).  Plain arithmetic, so it works on
    floats, numpy and jax arrays.  The AGC also truncates each product to 2**-14 of full
    scale and saturates the sums at full scale (:793-795, :800-801); not done here.
    """
    return -coeffq * q + coeffr * r, coeffq * q + coeffr * r


# ---------------------------------------------------------------------------------------
# 1/ACCONT: the TJETLAW parameter block
# ---------------------------------------------------------------------------------------

# Slot k of an axis block is the word at 1/ANET1 + k + AXISDIFF(axis), i.e. BLOCKTOP + 16 +
# AXISDIFF + k (ERAS:1894-1910).  "m"/"p" = jets giving minus/plus torque about the axis.
# TJETLAW reads slots 0-3 and 6-9 with ADRSDIF2 (= ADRSDIF1, +2 for max jets, -2 in zone 5
# when EDOT <= 0) and slots 4-5, 10-15 with ADRSDIF1 (0 if EDOT > 0, 1 if EDOT <= 0).
SLOT_TABLE = (
    # slot, field name, AGC name, unit, meaning
    (0, "inv_anet_min_m", "1/ANET1", "s2/rad", "1/accel, min jets, minus jets"),
    (1, "inv_anet_min_p", "1/ANET1+1", "s2/rad", "1/accel, min jets, plus jets"),
    (2, "inv_anet_max_m", "1/ANET1+2", "s2/rad", "1/accel, max jets, minus jets"),
    (3, "inv_anet_max_p", "1/ANET1+3", "s2/rad", "1/accel, max jets, plus jets"),
    (4, "inv_acoast_edot_pos", "1/ACOAST", "s2/rad", "1/coast decel, EDOT>0"),
    (5, "inv_acoast_edot_neg", "1/ACOAST+1", "s2/rad", "1/coast decel, EDOT<=0"),
    (6, "accfun_min_m", "ACCFCTZ1", "s2/rad", "-1/(a(1+a/ACOAST)), min, minus jets"),
    (7, "accfun_min_p", "ACCFCTZ1+1", "s2/rad", "same, min jets, plus jets"),
    (8, "accfun_max_m", "ACCFCTZ1+2", "s2/rad", "same, max jets, minus jets"),
    (9, "accfun_max_p", "ACCFCTZ1+3", "s2/rad", "same, max jets, plus jets"),
    (10, "firedb_edot_pos", "FIREDB", "rad", "firing deadband, EDOT>0 (DB1)"),
    (11, "firedb_edot_neg", "FIREDB+1", "rad", "firing deadband, EDOT<=0 (DB2)"),
    (12, "coastdb_edot_pos", "COASTDB", "rad", "coast deadband, EDOT>0 (DB4)"),
    (13, "coastdb_edot_neg", "COASTDB+1", "rad", "coast deadband, EDOT<=0 (DB3)"),
    (14, "axisdist_edot_pos", "AXISDIST", "rad", "DB1-DB3+FLAT"),
    (15, "axisdist_edot_neg", "AXISDIST+1", "rad", "DB2-DB4+FLAT"),
)
# Usage: EDOT>0 zones 1-3 and EDOT<=0 zone 5 fire minus jets (slots 0/2, 6/8); EDOT<=0
# zones 1-3 and EDOT>0 zone 5 fire plus jets (slots 1/3, 7/9).  For P, slots 0, 1, 6, 7
# hold ACCSWU, ACCSWV, FLAT, ZONE3LIM (ERAS:1905-1910) and are never read by TJETLAW
# because the P axis always uses max jets.


@dataclass(frozen=True)
class AxisParams:
    axis: str           # "P", "U" or "V"
    words: tuple        # 16 AGC words (counts), see SLOT_TABLE
    flat: int           # FLAT word, pi/4 rad
    zone3lim: int       # ZONE3LIM word, 4 s (0 here when 1/ACCONT did not write it)
    accsw: int          # ACCSWU/ACCSWV: +1, 0, -1 (0 for P)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for _, name, *_ in SLOT_TABLE}


for _slot, _name, _agc, _unit, _desc in SLOT_TABLE:
    _scale = LSB_INV if _unit == "s2/rad" else LSB_ANG
    setattr(AxisParams, _name, property(
        lambda self, k=_slot, s=_scale: self.words[k] * s,
        doc=f"slot {_slot} ({_agc}): {_desc} [{_unit}]"))


@dataclass(frozen=True)
class DapParams:
    P: AxisParams
    U: AxisParams
    V: AxisParams
    flat: int                   # FLAT word (pi/4 rad)
    zone3lim: Optional[int]     # ZONE3LIM word (4 s); None = not written by 1/ACCONT
    accels: JetAccels
    db: int                     # DB word (pi/4 rad)
    aos_u: int                  # AOSU word actually used (pi/2 rad/s^2)
    aos_v: int
    drift: bool
    allowgts: bool

    def axis(self, a) -> AxisParams:
        if isinstance(a, int):
            a = {-1: "P", 0: "U", 1: "V"}[a]
        return getattr(self, a.upper())

    @property
    def flat_rad(self) -> float:
        return self.flat * LSB_ANG

    @property
    def zone3lim_s(self) -> Optional[float]:
        return None if self.zone3lim is None else self.zone3lim * LSB_TJ

    def summary(self) -> str:
        d = math.degrees
        acc = self.accels
        aw = acc.words
        lines = []
        if aw:
            lines.append(f"LEMMASS word {aw['LEMMASS']} = {acc.mass_used_kg:.0f} kg; DB word "
                         f"{self.db} = {d(self.db * LSB_ANG):.5f} deg")
            for key, val, sc in (("1JACC", acc.p, "pi/4"), ("1JACCQ", acc.q, "pi/4"),
                                 ("1JACCR", acc.r, "pi/4"), ("1JACCU", acc.u, "pi/2")):
                lines.append(f"  {key:7s} word {aw[key]:5d} ({sc}) = {val:.6f} rad/s^2 per jet"
                             f" = {d(val):.4f} deg/s^2; 2 jets {d(2 * val):.4f} deg/s^2")
            lines.append(f"  EPSILON {aw['EPSILON']} = {acc.epsilon:.5f}; COEFFQ {aw['COEFFQ']}"
                         f" = {acc.coeffq:.5f}; COEFFR {aw['COEFFR']} = {acc.coeffr:.5f}")
        lines.append(f"FLAT word {self.flat} = {d(self.flat_rad):.4f} deg; ZONE3LIM "
                     + ("not written by 1/ACCONT (stale register, unreachable while FLAT = 0)"
                        if self.zone3lim is None else
                        f"word {self.zone3lim} = {self.zone3lim_s * 1e3:.3f} ms")
                     + f"; ACCSWU {self.U.accsw}, ACCSWV {self.V.accsw}; AOSU/V words "
                     f"{self.aos_u}/{self.aos_v}")
        lines.append(f"{'slot':>4} {'field':22s} {'AGC':11s} " + "".join(
            f"{ax + ' word':>8} {ax + ' value':>14}" for ax in "PUV"))
        for slot, name, agc, unit, _ in SLOT_TABLE:
            row = f"{slot:4d} {name:22s} {agc:11s} "
            for ax in "PUV":
                ap = self.axis(ax)
                v = ap.words[slot]
                if unit == "s2/rad":
                    txt = f"{v * LSB_INV:9.4f} s2/r"
                else:
                    txt = f"{d(v * LSB_ANG):9.5f} deg"
                row += f"{v:8d} {txt:>14}"
            lines.append(row)
        lines.append("Derived (U max = 2 jets, U min = 1 jet; P always 2 jets):")
        for ax in "PUV":
            ap = self.axis(ax)
            parts = []
            for slot, lab in ((2, "a_max-"), (3, "a_max+"), (0, "a_min-"), (1, "a_min+"),
                              (4, "ACOAST(EDOT>0)"), (5, "ACOAST(EDOT<=0)")):
                if ax == "P" and slot in (0, 1):
                    continue
                parts.append(f"{lab} {d(1.0 / (ap.words[slot] * LSB_INV)):.4f}")
            lines.append(f"  {ax}: " + ", ".join(parts) + " deg/s^2")
        return "\n".join(lines)


def _invert(x: int) -> int:
    """INVERT (AOS:942-947): BIT9 (1 at 2^6), L = 0, DV x -> 1/x at 2^7/pi for x at pi/2."""
    if x <= BIT9:   # improper DV (only ANET = AMIN exactly, NETNEG); saturate
        return POSMAX
    return _tdiv(BIT9 * B14, x)


def _do1net(ratio: int, anet: int) -> tuple:
    """DO1/NET+ and DOACCFUN (AOS:968-979).  ratio = ANET/ACOAST at 2^6 (A on entry),
    anet = ANET at pi/2.  Returns (1/ANET, ACCFUN), both at 2^7/pi."""
    fun = ratio + BIT9                 # :968 1 + ANET/ACOAST at 2^6
    inv = _invert(anet)                # :969-973
    return inv, _tdiv(-BIT9 * inv, fun)  # :974-978 (-1/ANET at 2^13/pi) / (1 + ANET/ACOAST)


def _bothaxes(aos: int, j1u: int, db: int, dbval2: int, dbval3: int, flatemp: int):
    """BOTHAXES for one of U, V (AOS:659-850).  Returns (10 temp words, DB1..DB4, AXDSTEM
    pair, ACCSW).  Temp slot k = 1/ATEM1 + k (AOS:1015-1019) = block slot k."""
    s = 1 if aos < 0 else 0            # SIGNAOS (:659-668); -SIGNAOS indexes by -s
    a = abs(aos)                       # ABSAOS
    t = [0] * 10
    dbb = {1: db, 2: db, 3: None, 4: None}   # :670-672 DB1 = DB2 = DB
    if a + M03RS2 <= 0:                # :674-677 |AOS| <= AMIN -> NOTMUCH
        t[4] = t[5] = INV03            # :745-748 ACOAST = AMIN both ways
        if flatemp <= 0:               # :750-751 (DBs not computed in drift / GTS)
            if P0125RS + (a + M03RS2) <= 0:   # :753-756 |AOS| <= AMIN/2 -> NOAOS
                dbb[3] = dbb[4] = db           # :766-768
            else:                              # SOMEAOS :758-764
                dbb[3 if s == 0 else 4] = dbval3          # INDEX -SIGNAOS; TS DBB3: DB/2
                dbb[4 if s == 0 else 3] = 2 * dbval3      # AD A; INDEX SIGNAOS; TS DBB4: DB
        overflow = False
    else:                              # BIGAOS :678-743
        if flatemp <= 0:               # :678-679 CCS FLATEMP
            k = 2 if s == 0 else 1     # :681-684 INDEX -SIGNAOS; ADS DBB2 -> 2 DB
            dbb[k] += db
            # :685-686 INDEX SIGNAOS; TS DBB4.  ADS left the sum in A, so this stores 2 DB;
            # the listing's comment says "DB4(3) = 1 DB".  Implemented as coded.
            dbb[4 if s == 0 else 3] = dbb[k]
            if a + M1875 <= 0:         # :687-690
                x = 2 * (2 * (2 * -a) + BIT14)   # :693-697 1 - 8 ABSAOS
                db1 = _mp(x, db)                 # :698-699
            else:
                db1 = -dbval3                    # :691 -.5 DB
            dbb[1 + s] = db1                     # :700-701 INDEX SIGNAOS; TS DBB1
            dbb[3 if s == 0 else 4] = dbval2     # :702-704 INDEX -SIGNAOS; TS DBB3: -.75 DB
        x98 = _mp(a, BIT12) + a                  # SKIPDB1 :706-709 (9/8) ABSAOS
        t[5 - s] = _invert(x98)                  # :710-712 1/ACOAST opposed by AOS
        t[4 + s] = INV03                         # :713-715 1/AMIN
        overflow = a + j1u + j1u + BIT9 > POSMAX  # :717-722
    if overflow:                                 # :724-743 rescale to pi
        anet_pi = _mp(a, BIT14) + j1u
        fun = anet_pi + BIT8
        inv = _mp(_invert(anet_pi), BIT14)
        accfun = _tdiv(-BIT8 * inv, fun)
    else:                                        # SKIPDB2 :770-774 CL1/NET+
        inv, accfun = _do1net(a + j1u + j1u, a + j1u + j1u)
    t[9 - s] = accfun                  # ACCTHERE :776-777 Z5TEM+2 (max, aided by AOS)
    t[3 - s] = inv                     # :778-780 1/ATEM2+2
    x = a + j1u + BIT9                 # :782-786
    anet = (POSMAX if x > POSMAX else x) + M03RS2   # :787-790
    inv, accfun = _do1net(anet, anet)  # :791
    t[7 - s] = accfun                  # :793-794 Z5TEM (min, aided)
    t[1 - s] = inv                     # :795-797 1/ATEM2
    anet = -a + j1u + j1u              # :799-801 max, opposed by AOS
    accsw = 0                          # 1/ANET- :954-955 LXCH ACCSW with L = 0
    if anet + M03RS2 <= 0:             # :956-959 -> NETNEG :981-984: ANET = AMIN
        anet = -M03RS2
    inv, accfun = _do1net(_mp(anet, t[5 - s]), anet)   # 1/NETMIN :960-963
    t[8 + s] = accfun                  # :803-805 Z1TEM+2 (L keeps it)
    l_save = accfun
    t[2 + s] = inv                     # :806-808 1/ATEM1+2
    anet = -a + j1u                    # :809-811 min, opposed
    if anet + M03RS2 <= 0:             # :812-814 -> FIXMIN :986-1000
        accsw = 1 if s == 1 else -1    # :986-989
        t[6 + s] = l_save              # no failures: CA L; STMIN- stores the max values
        t[0 + s] = inv
    else:
        inv, accfun = _do1net(_mp(anet, t[5 - s]), anet)   # :816 TC 1/NETMIN
        t[6 + s] = accfun              # STMIN- :817-821
        t[0 + s] = inv
    # jet-failure substitutions :823-841 omitted (no failures)
    if dbb[3] is None or dbb[4] is None:
        axd = (None, None)
    else:                              # DBFUN :843-850
        axd = (dbb[1] - dbb[3] + flatemp, dbb[2] - dbb[4] + flatemp)
    return t, dbb, axd, accsw


def accont(mass_kg: float, db_rad: float, aos_u: float = 0.0, aos_v: float = 0.0, *,
           drift: bool = False, allowgts: bool = False, accels: Optional[JetAccels] = None,
           hiascent_kg: float = FULLAPS_KG) -> DapParams:
    """1/ACCONT (AOS:592-931): all TJETLAW parameters for P, U, V.

    db_rad: deadband (PFLITEDB sets POWERDB_RAD, 0.99976 deg, in P63).  aos_u, aos_v:
    offset accelerations along U, V (rad/s^2; the AGC forms them from AOSQ, AOSR with
    ROT-TOUV, :603-609).  drift: DRIFTBIT = 1 (coasting flight).  allowgts: ALLOWGTS > 0.
    accels: jet accelerations to use instead of jet_accels(mass_kg) (must carry AGC words).
    """
    acc = accels if accels is not None else jet_accels(mass_kg, hiascent_kg=hiascent_kg)
    if not acc.words:
        raise ValueError("accont needs quantized JetAccels (jet_accels(..., quantize=True))")
    j1p, j1u = acc.words["1JACC"], acc.words["1JACCU"]
    db = _round_away(db_rad / LSB_ANG)
    au = int(math.trunc(aos_u / (SC_JUV / B14)))
    av = int(math.trunc(aos_v / (SC_JUV / B14)))
    # DBVAL1-3 :593-601
    dbq = _mp(db, BIT13)               # .25 DB in L
    dbval3 = dbq + dbq                 # .50 DB
    dbval2 = -db + dbq                 # -.75 DB
    # FLAT, ZONE3LIM :612-625
    drifter = 1 if drift else 0
    flatemp = FLATVAL if drifter + (1 if allowgts else 0) > 0 else 0   # :614-620
    z3tem = None                       # :621-622 BZF DOPAXIS skips the Z3TEM store
    if flatemp != 0:
        z3tem = ZONE3MAX if drifter else 0                             # :623-625
    # P axis :627-649 (1JACC at pi/4 is the 2-jet acceleration at pi/2)
    funtem = j1p + BIT9                                   # :627-630
    inv_p = _invert(j1p)                                  # :632-637
    paccfun = _tdiv(-BIT9 * inv_p, funtem)                # :639-645
    if drifter:                                           # :652-654 zero AOSU,V in drift
        au = av = 0
    tu, dbu, axu, swu = _bothaxes(au, j1u, db, dbval2, dbval3, flatemp)
    tv, dbv, axv, swv = _bothaxes(av, j1u, db, dbval2, dbval3, flatemp)
    flat = flatemp                                        # :887-888 DXCH FLATEMP; DXCH FLAT
    z3 = z3tem if z3tem is not None else 0

    def uv_words(t, dbb, axd):
        if flat > 0:                                      # :900-901 -> DRFDB :917-931
            return tuple(t) + (db, db, db + flat, db + flat, 0, 0)
        return tuple(t) + (dbb[1], dbb[2], dbb[4], dbb[3], axd[0], axd[1])   # :903-914

    pw = (swu, swv, inv_p, inv_p, INV03, INV03, flat, z3, paccfun, paccfun,   # :636-649
          db, db, db + flat, db + flat, 0, 0)                                 # :890-898
    return DapParams(
        P=AxisParams("P", pw, flat, z3, 0),
        U=AxisParams("U", uv_words(tu, dbu, axu), flat, z3, swu),
        V=AxisParams("V", uv_words(tv, dbv, axv), flat, z3, swv),
        flat=flat, zone3lim=z3tem, accels=acc, db=db, aos_u=au, aos_v=av,
        drift=bool(drift), allowgts=bool(allowgts))


# ---------------------------------------------------------------------------------------
# TJETLAW, scalar
# ---------------------------------------------------------------------------------------


class TJetOut(NamedTuple):
    tj: object          # signed jet time, s (T6 counts * 0.625 ms); + = plus-torque jets
    n_jets: object      # jets to fire: U/V 2 or 1 (NUMBERT, FEEDBACK QR:672-681);
                        # P 2 or 4 (HEADTJET PAX:950-962); 0 when tj = 0
    firefct: object     # FIREFCT, rad (NEGMAX = -45 deg after a rough law)
    tj_t6: object       # signed jet time in T6 counts (the TJP/TJU/TJV word)
    numbert: object     # NUMBERT (4 = max jets; 0/1 = -X/+X single jets)
    zone: object        # see ZONE_NAMES
    branch: object      # see BRANCH_NAMES


def _ret(tj4, rs, numbert, firefct, zone, branch, ap):
    """RETURNTJ (TJET:284-297) plus the jet count."""
    tj6 = _mp(tj4, rs * SENSOR)            # :284-287 sign and 4 s -> 10.24 s
    if ap.axis != "P" and tj6 * ap.accsw > 0:  # :288-296 MP ACCSWU: L = TJ*ACCSW
        numbert = 4
    if tj6 == 0:
        n = 0
    elif ap.axis == "P":                   # HEADTJET PAX:950-962
        n = 4 if (-firefct + MFOURDEG > 0 and abs(tj6) - 1 + M160MST6 > 0) else 2
    else:
        n = 2 if numbert > 3 else 1        # FEEDBACK QR:672-681
    return tj6, n, firefct, numbert, zone, branch


def _chkmin(tj4, rs, numbert, firefct, zone, branch, ap):
    """CHKMINTJ (TJET:419-423)."""
    if tj4 + MTJMIN <= 0:
        return _ret(0, rs, numbert, firefct, zone, BR_MINZERO, ap)
    return _ret(tj4, rs, numbert, firefct, zone, branch, ap)


def _tjet_int(E: int, ED: int, ap: AxisParams, sensetyp: int, tj6p: int):
    """TJETLAW on AGC words.  E at pi, ED at pi/4, tj6p = current TJETU word (T6)."""
    w = ap.words
    # :96-98 ADRSDIF1 = AXISDIFF(AXISCTR): selects this axis's block (ap.words).
    # :100-116 EDOT <= 0 (BZMF takes +0 and -0): reflect, ADRSDIF1 += 1, ROTSENSE < 0.
    if ED <= 0:
        E, ED, k1, rs = -E, -ED, 1, -1
    else:
        k1, rs = 0, 1
    k2 = k1                                         # ADRSDIF2 (:103-104, :113-114)
    ehi = _mp(E, BIT5)                              # :122-128 E/1024 (E at pi)
    if ehi != 0:
        if ehi > 0:                                 # RUFLAW2 :470-475
            rs = -rs                                # RUFSETUP :497-502
            s = RUFRATE + ED                        # :471-472
            if s > POSMAX:                          # :473-475 TS A overflow
                return _ret(FULLTIME, rs, 4, NEGMAX, 12, BR_RUF_FULL, ap)
            delta, zone = s, 12
        else:                                       # RUFLAW1 :438-443
            d = ED - RUFRATE
            if d <= 0:                              # SMALRATE :460-468
                k2 = k1 + (1 if rs > 0 else -1)
                delta, zone = -d, 10
            else:
                rs = -rs                            # :442 RUFSETUP
                delta, zone = d, 11
        p = delta * w[2 + k2]                       # RUFLAW12 :445-447 at 32 s
        if _tdiv(p, B14) + M1_8 >= 0:               # :448-453 >= 4 s -> FULLTIME
            return _ret(FULLTIME, rs, 4, NEGMAX, zone, BR_RUF_FULL, ap)
        return _chkmin(_tdiv(8 * p, B14), rs, 4, NEGMAX, zone, BR_RUF_CALC, ap)  # :454-458
    E4 = _mp(BIT13, E * BIT5)                       # SCALEE :129-132 E at pi/4 (= 4E)
    edhi = _mp(ED, BIT4)                            # :138-144 EDOT/2048
    if edhi != 0:                                   # RUFLAW3 :478-493
        rs = -rs
        x = _mp(E4 - w[10 + k1], BIT11)             # :479-483 (E - FIREDB) at 4 pi
        y = _mp(_mp(ED, ED), w[2 + k1])             # :484-489 EDOT^2 .5/ANET at 4 pi
        if y + x <= 0:
            return _ret(0, rs, 4, NEGMAX, 13, BR_COAST, ap)
        return _ret(FULLTIME, rs, 4, NEGMAX, 13, BR_R3_FIRE, ap)
    ED32 = ED * BIT4                                # SCALEDOT :148 EDOT at pi/32
    EDOTSQ = _mp(_mp(ED32, ED32), BIT13)            # :150-155 at pi^2/2^8
    firedb = w[10 + k1]
    a = (abs(E4) - 1 + M3DEG if E4 != 0 else 0) - firedb   # ERRTEST :157-163
    if a > 0 or sensetyp <= 0:                      # :164-172 MAXJETS (SENSETYP = 0 too)
        k2 += 2
        numbert = 4
    else:
        numbert = sensetyp - 1                      # TJCALC :170-173
    firefct = _mp(-EDOTSQ, w[0 + k2]) + firedb - E4  # :177-185
    if firefct > 0:                                 # :186-187
        fz = _mp(w[4 + k1], EDOTSQ) + E4 + w[12 + k1]   # ZONE4,5 :189-196
        if fz <= 0:                                 # :197-198 -> ZONE5
            if rs < 0:
                k2 -= 2                             # :237-243
            h = 4 * fz * w[7 + k2]                  # :245-251 H, DP at 8 s^2
            hhi = _tdiv(h, B14)
            tt = _mp(w[1 + k2], ED32)               # :252-256 TTOAXIS at 4 s
            if _mp(tt, M05AT2) + hhi + NEG2 <= 0:   # :258-265 under 50 ms
                tj = _mp(_tdiv(h, tt - M025AT4), BIT14)            # FORMULA1 :301-307
                return _chkmin(tj, rs, numbert, firefct, 5, BR_Z5_F1, ap)
            if _mp(tt, M15AT2) + hhi + M0112A8 <= 0:   # :267-275 under 150 ms
                tj = _mp(_tdiv(h + P00375A8, tt + P1AT4), BIT14)   # FORMULA2 :312-323
                return _ret(tj, rs, numbert, firefct, 5, BR_Z5_F2, ap)
            return _ret(FULLTIME, rs, numbert, firefct, 5, BR_Z5_FULL, ap)   # :277-280
        if _mp(-tj6p, rs * SENSOR) <= 0:           # ZONE4 :206-211 jets not firing back
            return _ret(0, rs, numbert, firefct, 4, BR_COAST, ap)
        if ap.flat > 0:                             # JETSON :213-214 drifting
            if firefct - 2 * firedb > 0:            # DRIFT/ON :225-232
                return _ret(0, rs, numbert, firefct, 4, BR_COAST, ap)
            entry, a1 = 23, None                    # :234-235 -> ZONE2,3
        else:
            if w[14 + k1] - firefct <= 0:           # :216-220
                return _ret(0, rs, numbert, firefct, 4, BR_COAST, ap)
            entry, a1 = 1, firefct                  # :221-223 -> ZONE1 with A = FIREFCT
        zone = 4
    else:
        entry = None                                # ZON1,2,3 :341
    rs = -rs                                        # Z123COMP :328-329
    tt = _mp(ED32, w[0 + k2])                       # :330-334
    if entry is None:
        a1 = firefct + ap.flat                      # :348-349
        entry = 1 if a1 <= 0 else 23                # :350-351
        zone = 1 if entry == 1 else (3 if tt - ap.zone3lim <= 0 else 2)
    if tt + MTJMAX > 0:                             # :335-338
        return _ret(FULLTIME, rs, numbert, firefct, zone, BR_FULL_TT, ap)
    if entry == 23:                                 # ZONE2,3 :355-365
        if tt - ap.zone3lim <= 0:
            return _ret(ZONE3IMP if ED32 > 0 else 0, rs, numbert, firefct, zone, BR_ZONE3, ap)
        return _ret(tt, rs, numbert, firefct, zone, BR_ZONE2, ap)
    h = 4 * (a1 - w[14 + k1]) * w[6 + k2]           # ZONE1 :367-375
    hhi = _tdiv(h, B14)
    x = tt + MTJMAX
    if _mp(x, x) - hhi <= 0:                        # :377-388
        return _ret(FULLTIME, rs, numbert, firefct, zone, BR_FULL_Z1, ap)
    if hhi + NEG2 <= 0:                             # :390-395 -> FORMULA3 :410-414
        return _chkmin(_tdiv(h, -M025AT2) + tt, rs, numbert, firefct, zone, BR_Z1_F3, ap)
    return _ret(_tdiv(h, P1AT2) + tt + P0375AT4, rs, numbert, firefct, zone, BR_Z1_LONG,
                ap)                                 # :398-406


def _axis_params(axis, prm) -> AxisParams:
    if isinstance(prm, AxisParams):
        if axis is not None:
            name = {-1: "P", 0: "U", 1: "V"}[axis] if isinstance(axis, int) else str(axis).upper()
            if name != prm.axis:
                raise ValueError("axis does not match the AxisParams given")
        return prm
    return prm.axis(axis)


def tjetlaw(e: float, edot: float, axis, prm, sensetyp: int = 0,
            tj_prev: float = 0.0) -> TJetOut:
    """TJETLAW for one axis, scalar, branch by branch as in TJET_LAW.agc.

    e: attitude error (rad, actual - desired), edot: error rate (rad/s), axis: "P", "U",
    "V" (or AXISCTR -1, 0, 1), prm: DapParams (or the axis's AxisParams).  sensetyp: 0
    (DPS burn, no translation), 1/2 favour -X/+X single jets (U/V only; the P axis always
    uses 0, HEADTJET PAX:943-944).  tj_prev: current TJETU register (s), i.e. the jet
    time still commanded from earlier passes after RATELOOP; only the zone-4 keep-firing
    test reads it.  Returns TJetOut with Python scalars.
    """
    ap = _axis_params(axis, prm)
    if ap.axis == "P":
        sensetyp = 0
    E = max(-POSMAX, min(POSMAX, int(math.trunc(e / LSB_E))))
    ED = max(-POSMAX, min(POSMAX, int(math.trunc(edot / LSB_RATE))))
    tj6, n, firefct, numbert, zone, branch = _tjet_int(
        E, ED, ap, int(sensetyp), _round_away(tj_prev / T6_LSB))
    return TJetOut(tj6 * T6_LSB, n, firefct * LSB_ANG, tj6, numbert, zone, branch)


# ---------------------------------------------------------------------------------------
# TJETLAW, branch-free (numpy / jax.numpy)
# ---------------------------------------------------------------------------------------


def _trunc_x(x, xp):
    a = xp.abs(x)
    return xp.sign(x) * (a - a % 1.0)


def _tdiv_x(n, d, xp):
    """n/d truncated toward zero for integer-valued floats, d > 0 (exact below 2**53)."""
    a = xp.abs(n)
    return xp.sign(n) * ((a - a % d) / d)


def _mp_x(a, b, xp):
    return _tdiv_x(a * b, float(B14), xp)


def tjetlaw_xp(e, edot, axis_prm: AxisParams, xp, sensetyp=0, tj_prev=0.0, words=None,
               flat=None, accsw=None) -> TJetOut:
    """Branch-free TJETLAW over arrays; same results as tjetlaw() element by element.

    words: optional 16 parameter words (counts, as floats or 0-d arrays) used in place of
    axis_prm.words, e.g. a row of sim_tables() picked by mass inside a jitted function;
    axis_prm then only supplies the axis name, FLAT, ZONE3LIM and ACCSW.  flat, accsw:
    optional FLAT and ACCSW words (arrays allowed) in place of axis_prm's, for blocks that
    change in flight (ALLOWGTS, AOS; see dg_tick_xp).

    Uses only xp.asarray, xp.where, xp.abs, xp.sign, xp.minimum, xp.maximum, comparisons
    and arithmetic (truncating division is done exactly as (|n| - |n| % d)/d with d > 0;
    % on nonnegative floats is fmod, exact), so it runs under numpy and jax.numpy (jit/vmap).
    All intermediate values are integers below 2**53, so with float64 the results are
    bit-identical to the scalar version; under float32 (jax without x64) they are not.
    sensetyp and tj_prev may be scalars or arrays broadcastable with e.  Returns TJetOut
    of float arrays.
    """
    ap = axis_prm
    W = [float(x) for x in ap.words] if words is None else [words[k] for k in range(16)]
    where = xp.where
    is_p = ap.axis == "P"
    st = xp.asarray(0.0 if is_p else sensetyp, dtype=xp.float64)
    flat = xp.asarray(float(ap.flat) if flat is None else flat, dtype=xp.float64)
    z3lim = float(ap.zone3lim)
    accsw = 0.0 if is_p else (float(ap.accsw) if accsw is None else accsw)
    e = xp.asarray(e, dtype=xp.float64)
    edot = xp.asarray(edot, dtype=xp.float64)
    tjp = xp.asarray(tj_prev, dtype=xp.float64)
    pm = float(POSMAX)

    E0 = xp.minimum(xp.maximum(_trunc_x(e / LSB_E, xp), -pm), pm)
    ED0 = xp.minimum(xp.maximum(_trunc_x(edot / LSB_RATE, xp), -pm), pm)
    tj6p = _trunc_x(tjp / T6_LSB + 0.5 * xp.sign(tjp), xp)
    neg = ED0 <= 0.0                                  # TJET:100-116
    E = where(neg, -E0, E0)
    ED = where(neg, -ED0, ED0)
    rs0 = where(neg, -1.0, 1.0)

    def s2(k):                                        # word at slot k + ADRSDIF1
        return where(neg, W[k + 1], W[k])

    rough1 = E <= -1024.0                             # :122-128
    rough2 = E >= 1024.0
    rough12 = rough1 | rough2
    fine = ~rough12
    rough3 = fine & (ED >= 2048.0)                    # :138-144
    rough = rough12 | rough3

    # fine law (evaluated everywhere, selected below)
    E4 = 4.0 * E
    ED32 = 8.0 * ED
    EDOTSQ = _mp_x(_mp_x(ED32, ED32, xp), float(BIT13), xp)
    FIREDB = s2(10)
    A_err = where(E4 == 0.0, -FIREDB, xp.abs(E4) - 1.0 + M3DEG - FIREDB)
    maxj = (A_err > 0.0) | (st <= 0.0)
    NUMB = where(maxj, 4.0, st - 1.0)
    inv1 = where(neg, where(maxj, W[3], W[1]), where(maxj, W[2], W[0]))
    accf1 = where(neg, where(maxj, W[9], W[7]), where(maxj, W[8], W[6]))
    inv2 = where(neg, where(maxj, W[2], W[0]), where(maxj, W[3], W[1]))
    accf5 = where(neg, where(maxj, W[8], W[6]), where(maxj, W[9], W[7]))
    FIREFCT = _mp_x(-EDOTSQ, inv1, xp) + FIREDB - E4
    z123 = FIREFCT <= 0.0
    fz = _mp_x(s2(4), EDOTSQ, xp) + E4 + s2(12)
    z5 = ~z123 & (fz <= 0.0)
    z4 = ~z123 & (fz > 0.0)
    jets_on = _mp_x(-tj6p, rs0 * SENSOR, xp) > 0.0
    drift = flat > 0.0
    AXD = s2(14)
    cont_pow = z4 & jets_on & ~drift & (AXD - FIREFCT > 0.0)
    cont_drift = z4 & jets_on & drift & (FIREFCT - 2.0 * FIREDB <= 0.0)
    z4coast = z4 & ~(cont_pow | cont_drift)
    TT = _mp_x(ED32, inv1, xp)
    full_tt = TT + MTJMAX > 0.0
    in_z1 = FIREFCT + flat <= 0.0
    go1 = (z123 & in_z1) | cont_pow
    A1 = where(cont_pow, FIREFCT, FIREFCT + flat)
    H1 = 4.0 * (A1 - AXD) * accf1
    H1hi = _tdiv_x(H1, float(B14), xp)
    xs = TT + MTJMAX
    z1_full = _tdiv_x(xs * xs, float(B14), xp) - H1hi <= 0.0
    z1_f3 = H1hi + NEG2 <= 0.0
    tj_f3 = _tdiv_x(H1, float(-M025AT2), xp) + TT
    tj_long = _tdiv_x(H1, float(P1AT2), xp) + TT + P0375AT4
    z3 = TT - z3lim <= 0.0
    tj_z3 = where(ED32 > 0.0, float(ZONE3IMP), 0.0)
    H5 = 4.0 * fz * accf5
    H5hi = _tdiv_x(H5, float(B14), xp)
    TT5 = _mp_x(inv2, ED32, xp)
    z5_f1 = _mp_x(TT5, float(M05AT2), xp) + H5hi + NEG2 <= 0.0
    z5_f2 = ~z5_f1 & (_mp_x(TT5, float(M15AT2), xp) + H5hi + M0112A8 <= 0.0)
    tj_f1 = _mp_x(_tdiv_x(H5, TT5 - M025AT4, xp), float(BIT14), xp)
    tj_f2 = _mp_x(_tdiv_x(H5 + P00375A8, TT5 + P1AT4, xp), float(BIT14), xp)
    f1_zero = tj_f1 + MTJMIN <= 0.0
    f3_zero = tj_f3 + MTJMIN <= 0.0
    tj_fine = where(z4coast, 0.0,
              where(z5, where(z5_f1, where(f1_zero, 0.0, tj_f1),
                              where(z5_f2, tj_f2, float(FULLTIME))),
              where(full_tt, float(FULLTIME),
              where(go1, where(z1_full, float(FULLTIME),
                               where(z1_f3, where(f3_zero, 0.0, tj_f3), tj_long)),
                    where(z3, tj_z3, TT)))))
    br_fine = where(z4coast, BR_COAST,
              where(z5, where(z5_f1, where(f1_zero, BR_MINZERO, BR_Z5_F1),
                              where(z5_f2, BR_Z5_F2, BR_Z5_FULL)),
              where(full_tt, BR_FULL_TT,
              where(go1, where(z1_full, BR_FULL_Z1,
                               where(z1_f3, where(f3_zero, BR_MINZERO, BR_Z1_F3), BR_Z1_LONG)),
                    where(z3, BR_ZONE3, BR_ZONE2)))))
    zone_f = where(z123, where(in_z1, 1.0, where(z3, 3.0, 2.0)), where(z5, 5.0, 4.0))

    # rough laws
    d1 = ED - RUFRATE
    small = d1 <= 0.0
    inv_r = where(rough1, where(small, where(neg, W[2], W[3]), where(neg, W[3], W[2])),
                  where(neg, W[3], W[2]))
    s2v = RUFRATE + ED
    delta = where(rough1, where(small, -d1, d1), s2v)
    p = delta * inv_r
    ruf_full = (_tdiv_x(p, float(B14), xp) + M1_8 >= 0.0) | (rough2 & (s2v > pm))
    tj_ruf = _tdiv_x(8.0 * p, float(B14), xp)
    ruf_zero = tj_ruf + MTJMIN <= 0.0
    x3 = _mp_x(E4 - FIREDB, float(BIT11), xp)
    y3 = _mp_x(_tdiv_x(ED * ED, float(B14), xp), where(neg, W[3], W[2]), xp)
    r3_fire = y3 + x3 > 0.0

    tj4 = where(rough12, where(ruf_full, float(FULLTIME), where(ruf_zero, 0.0, tj_ruf)),
                where(rough3, where(r3_fire, float(FULLTIME), 0.0), tj_fine))
    rs = where(rough1, where(small, rs0, -rs0),
               where(rough2 | rough3, -rs0, where(z5 | z4coast, rs0, -rs0)))
    TJ6 = _mp_x(tj4, rs * SENSOR, xp)
    firefct = where(rough, float(NEGMAX), FIREFCT)
    numbert = where(rough, 4.0, NUMB)
    numbert = where(TJ6 * accsw > 0.0, 4.0, numbert)
    if is_p:
        four = (-firefct + MFOURDEG > 0.0) & (xp.abs(TJ6) - 1.0 + M160MST6 > 0.0)
        n_jets = where(TJ6 == 0.0, 0.0, where(four, 4.0, 2.0))
    else:
        n_jets = where(TJ6 == 0.0, 0.0, where(numbert > 3.0, 2.0, 1.0))
    zone = where(rough1, where(small, 10.0, 11.0),
                 where(rough2, 12.0, where(rough3, 13.0, zone_f)))
    branch = where(rough12, where(ruf_full, BR_RUF_FULL, where(ruf_zero, BR_MINZERO, BR_RUF_CALC)),
                   where(rough3, where(r3_fire, BR_R3_FIRE, BR_COAST), br_fine))
    return TJetOut(TJ6 * T6_LSB, n_jets, firefct * LSB_ANG, TJ6, numbert, zone,
                   branch * 1.0)


# ---------------------------------------------------------------------------------------
# Jet timing around TJETLAW (one axis), for closed-loop use
# ---------------------------------------------------------------------------------------


class JetCommand(NamedTuple):
    action: str                 # "skip" (law not run, earlier schedule stands), "off", "on"
    direction: int              # +1 / -1 for "on", else 0
    n_jets: int                 # jets firing for "on", else 0
    duration: Optional[float]   # s from now to the T6 turn-off; None = on until rewritten
    law: Optional[TJetOut]      # TJETLAW output if the law ran this pass


class AxisJetTimer:
    """One axis of the DAP pass (every 100 ms, T5RUPT PAX:40-44): RATELOOP carry-over of
    the TJ register (KAL:37-59, 76-83), the skip after a timed firing (U/V: SKIPU/V
    QR:521-527, 668-670; P: RCSFLAGS bit 12 PAX:422-425, 452-455, 880-882), the 150 ms
    rule (QR:601-604; PAX:860-863), the 14 ms floor (QR:630-649; PAX:865-872) and the
    jet counts (FEEDBACK QR:672-681; HEADTJET PAX:950-962).  Call step() once per pass
    with the current error and rate.  Jet failures, translation and SNUFFBIT are not
    modelled.
    """

    def __init__(self, axis: str, prm: DapParams, sensetyp: int = 0,
                 rng: Optional[random.Random] = None):
        self.axis = axis.upper()
        self.prm = prm
        self.sensetyp = 0 if self.axis == "P" else sensetyp
        self.rng = rng if rng is not None else random.Random(0)
        self.tj6 = 0          # TJP / TJU / TJV word (T6 counts, signed)
        self.skip = False     # SKIPU/SKIPV = 0, or RCSFLAGS bit 12 = 0 (P)

    def _rateloop(self) -> None:
        if abs(self.tj6) - 1 + M100MST6 > 0:     # RATELOOP: > 161 counts, count 100 ms
            self.tj6 += 160 if self.tj6 < 0 else -160
        else:                                     # SMALLTJU: the rest was fired
            self.tj6 = 0

    def gts_pass(self) -> None:
        """A pass on which the trim gimbal has the Q,R axes (U, V only): RATELOOP still
        counts the TJ register down, the jet law does not run, and GTS sets SKIPU = SKIPV
        = 4, so the next pass is not a skip (TRIM_GIMBAL_CONTROL_SYSTEM.agc:51-55)."""
        self._rateloop()
        self.skip = False

    def step(self, e: float, edot: float) -> JetCommand:
        self._rateloop()
        if self.skip:
            self.skip = False
            return JetCommand("skip", 0, 0, None, None)
        out = tjetlaw(e, edot, self.axis, self.prm, self.sensetyp, self.tj6 * T6_LSB)
        tj6 = out.tj_t6
        self.tj6 = tj6
        if tj6 == 0:                              # NOROTAT QR:620-626 / JETSOFF PAX:897-900
            return JetCommand("off", 0, 0, None, out)
        sgn = 1 if tj6 > 0 else -1
        abstj = abs(tj6)
        if self.axis == "P":                      # PJETSLEC PAX:836-884
            if P150MST6 - abstj <= 0:             # :860-863 >= 150 ms: no turn-off, no skip
                return JetCommand("on", sgn, out.n_jets, None, out)
            if MINTIMES - abstj > 0:              # :865-872 below 13.75 ms
                abstj = MINTIMES
                self.tj6 = sgn * MINTIMES
            self.skip = True                      # :880-882
            return JetCommand("on", sgn, out.n_jets, abstj * T6_LSB, out)   # :874-879 JTLST
        numbert = out.numbert
        if abstj + M150MS > 0:                    # QR:601-604 > 150 ms: no turn-off, no skip
            return JetCommand("on", sgn, 2 if numbert > 3 else 1, None, out)
        if TJMINT6 - abstj > 0:                   # DOSKIP QR:630-643 below 13.75 ms
            abstj = TJMINT6
            self.tj6 = sgn * TJMINT6
            numbert = self.sensetyp - 1 if self.sensetyp > 0 else self.rng.randint(0, 1)  # :644-649
        self.skip = True                          # QR:668-670
        return JetCommand("on", sgn, 2 if numbert > 3 else 1, abstj * T6_LSB, out)


class JetState:
    """Jet on/off state of one axis between passes: apply() each pass's JetCommand at its
    pass time, then segments(t0, t1) gives [(t_start, t_end, signed jet count)] covering
    [t0, t1), including a T6 turn-off carried into the next pass."""

    def __init__(self):
        self.u = 0
        self.off_at: Optional[float] = None

    def apply(self, cmd: JetCommand, t: float) -> None:
        if cmd.action == "skip":
            return
        if cmd.action == "off":
            self.u, self.off_at = 0, None
            return
        self.u = cmd.direction * cmd.n_jets
        self.off_at = None if cmd.duration is None else t + cmd.duration

    def on_at(self, t: float) -> bool:
        """Jets of this axis firing at time t (channel 5 for U, V).  A turn-off due within
        1e-9 s of t counts as done (axis_tick_xp: rem > 1e-9)."""
        return self.u != 0 and (self.off_at is None or self.off_at - t > 1e-9)

    def segments(self, t0: float, t1: float) -> list:
        if self.u == 0:
            return [(t0, t1, 0)]
        if self.off_at is None or self.off_at >= t1:
            return [(t0, t1, self.u)]
        u, t_off = self.u, max(self.off_at, t0)
        self.u, self.off_at = 0, None
        return [(t0, t_off, u), (t_off, t1, 0)]


# ---------------------------------------------------------------------------------------
# The same per axis, branch-free and one simulator tick at a time (numpy / jax.numpy)
# ---------------------------------------------------------------------------------------

JET_HOLD_S = 1.0e9     # "on until the next pass rewrites it" (no T6 turn-off)


def axis_tick_xp(state, is_pass, e, edot, axis_prm: AxisParams, xp, dt, words=None,
                 flat=None, accsw=None, law=None):
    """AxisJetTimer.step at a DAP pass plus JetState.segments over one tick [t, t + dt).

    state = (tj6, skip, u, rem): the TJ register (T6 counts), the skip flag (0/1), the
    signed number of jets on, and the seconds left to the T6 turn-off (JET_HOLD_S when the
    jets stay on until the next pass rewrites them).  is_pass: the tick starts a 100 ms
    pass.  Returns (new state, signed jets times the fraction of the tick they are on).
    The single-jet choice below 13.75 ms is one jet either way (FEEDBACK QR:672-681), so
    nothing here is random.  Same results as the scalar pair (test_lm_dap.py, section 6).
    words, flat, accsw: see tjetlaw_xp.  law: optional boolean array, False on a pass the
    trim gimbal has (AxisJetTimer.gts_pass): RATELOOP only, the law does not run, and the
    skip flag is cleared (GTS sets SKIPU = SKIPV = 4, TRIM:53-55).
    """
    where = xp.where
    tj6, skip, u, rem = state
    is_p = axis_prm.axis == "P"
    # RATELOOP (KAL:37-59, 76-83), every pass, skipped or not
    tj6 = where(is_pass, where(xp.abs(tj6) - 1.0 + M100MST6 > 0.0,
                               tj6 - 160.0 * xp.sign(tj6), 0.0), tj6)
    if law is None:
        run = is_pass & (skip < 0.5)
        skip = where(is_pass & (skip >= 0.5), 0.0, skip)
    else:
        run = is_pass & (skip < 0.5) & law
        skip = where(is_pass & ((skip >= 0.5) | ~law), 0.0, skip)
    out = tjetlaw_xp(e, edot, axis_prm, xp, 0, tj6 * T6_LSB, words=words, flat=flat,
                     accsw=accsw)
    t6 = out.tj_t6
    sgn = xp.sign(t6)
    ab = xp.abs(t6)
    if is_p:
        long_ = P150MST6 - ab <= 0.0                  # PAX:860-863
        floor_ = (MINTIMES - ab > 0.0) & ~long_       # PAX:865-872
        n = out.n_jets
    else:
        long_ = ab + M150MS > 0.0                     # QR:601-604
        floor_ = (TJMINT6 - ab > 0.0) & ~long_        # QR:630-649
        n = where(floor_, 1.0, out.n_jets)
    ab = where(floor_, float(TJMINT6), ab)
    off = t6 == 0.0
    tj6 = where(run, where(off | long_, t6, sgn * ab), tj6)
    u = where(run, where(off, 0.0, sgn * n), u)
    rem = where(run, where(off, 0.0, where(long_, JET_HOLD_S, ab * T6_LSB)), rem)
    skip = where(run, where(off | long_, 0.0, 1.0), skip)
    # JetState.segments over this tick
    frac = where(rem >= 0.5 * JET_HOLD_S, 1.0, xp.minimum(xp.maximum(rem / dt, 0.0), 1.0))
    n_eff = u * frac
    rem = where(rem >= 0.5 * JET_HOLD_S, rem, xp.maximum(rem - dt, 0.0))
    u = where(rem > 0.0, u, 0.0)
    return (tj6, skip, u, rem), n_eff


def sim_tables(db_rad: float, m_lo_kg: float = 6900.0, m_hi_kg: float = 15300.0):
    """1/ACCS + 1/ACCONT for every LEMMASS word (4 kg) from m_lo_kg to m_hi_kg, AOS = 0, as
    arrays a simulator can index by mass: words P, U, V (n x 16 counts), COEFFQ, COEFFR,
    and the per-jet accelerations.  Row i is LEMMASS word lem0 + i."""
    import numpy as np
    lem0 = int(math.floor(m_lo_kg / 4.0))
    lem1 = int(math.floor(m_hi_kg / 4.0))
    rows = {k: [] for k in ("P", "U", "V", "coeffq", "coeffr", "p", "q", "r", "u")}
    for lem in range(lem0, lem1 + 1):
        prm = accont(4.0 * lem + 2.0, db_rad)
        for ax in "PUV":
            rows[ax].append(prm.axis(ax).words)
        a = prm.accels
        for k in ("coeffq", "coeffr", "p", "q", "r", "u"):
            rows[k].append(getattr(a, k))
    out = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}
    out["lem0"] = lem0
    out["ref"] = accont(4.0 * lem0 + 2.0, db_rad)      # axis names, FLAT, ZONE3LIM, ACCSW
    return out


# ---------------------------------------------------------------------------------------
# The trim gimbal (GTS) and the choice between GTS and RCS on the Q,R axes
# ---------------------------------------------------------------------------------------
#
# Powered descent, LM undocked, AUTO, gimbal usable (USEQRJTS = 0).  Ported, by file:line:
#   Q,RORGTS, RCS, TRYGTS, CHKINGTS  QR:59-63, 437-466   GTS when ALLOWGTS > 0 and no Q,R
#                                                        jet is on (channel 5); COTROLER < 0
#                                                        sends the pass after a GTS pass to RCS
#   GTS ............................ TRIM:44-256, 519-571  drive law on R then Q, reversal pause
#   ACDT+C12 ....................... TRIM:266-300         drives from NEGUQ, NEGUR
#   TIMEGMBL ....................... TRIM:349-440         damped nulling drive, ALLOWGTS
#   PAXFILT, PRETIMCK .............. PAX:387-447          ACDT+C12 at the start of the next
#                                                        pass; gimbal timers count passes
#   AOSTASK ........................ AOS:255-348          ACCDOT = T L,PVT-CG 1JACC / TORKJET1,
#                                                        K = .3 ACCDOT; TIMEGMBL unless GTS is
#                                                        in control (INGTS); then 1/ACCONT
#   1/ACCONT U, V blocks ........... uv_words (BOTHAXES with AOS; FLAT 0 or 0.8 deg)
# (TRIM = TRIM_GIMBAL_CONTROL_SYSTEM.agc.)  The trim gimbal has no position feedback in the
# AGC: it times drives.  Not modelled here: the AOS estimator (the true offset acceleration
# made by the gimbal is used, as the true body rates are; GtsDapE and dge_tick_xp below add
# Luminary's estimator), the drive-bit hardware, docked GTS.
#
# The drive law per axis (TRIM:62-68), theta = QERROR, omega = EDOTQ, alpha = AOSQ, K = KQ:
#     DEL     = sgn(omega + alpha |alpha| / 2K)
#     NEGUSUM = K theta + alpha (DEL omega + alpha^2/3K)
#               + DEL K^1/2 (DEL omega + alpha^2/2K)^3/2
#     drive   = -sgn(NEGUSUM)  (the offset acceleration changes at -NEGU ACCDOT)
# the time-optimal switching surface of a triple integrator, run with K = .3 ACCDOT, i.e.
# the law assumes a gimbal 3.3 times slower than it is.  A new drive starts at the next
# pass (ACDT+C12 in PAXFILT, 100 ms later); a reversal stops the drive at once.  GTS and RCS
# passes alternate, so GTS decides every 200 ms; each GTS pass sets 200 ms timers that stop
# the drives if GTS is not entered again.

FT_M = 0.3048
LBF_N = 4.4482216152605
GIMBAL_RATE = math.radians(0.2)        # DPS trim drive rate (the .2 deg/s in TORKJET1)
GIMBAL_LIMIT = math.radians(6.0)       # DPS trim range
TORKJET1 = 550.0 * FT_M * LBF_N / GIMBAL_RATE   # one jet's torque per gimbal rate, N m s/rad
                                                # ("550 / .2", CONTROLLED_CONSTANTS:197)
DGBF_W = _dec(0.6)          # 9830, ".3 SCALED AT 1/2": KQ = .3 ACCDOTQ (AOS:298-306, 462)
LPVT_COEF = (.0410511917, .155044, -.025233)   # L,PVT-CG = A/(MASS + C) + B, A at 8 ft
                                               # 2^16 kg, B at 8 ft, C at 2^16 kg (AOS:419-427)
GTS_TIMER = 2               # QGIMTIMR, RGIMTIMR set by each GTS pass (TRIM:57-60)
NOTALLOW_TIMER = 0o31       # 25 passes (TRIM:417-419)
TIMER_OFF = -1              # NEGMAX: timer inactive (PAX:437-447)
LSB_JUV = SC_JUV / B14      # AOSQ/R, AOSU/V high word, rad/s^2
LSB_ACCDOT = (math.pi / 2 ** 7) / B14   # ACCDOTQ/R at pi/2^7 rad/s^3 (TRIM:338-341)
LSB_K = (math.pi / 2 ** 8) / B14        # KQ, KRDAP at pi/2^8 rad/s^3 (AOS:301-306)
DG_PASS_TICKS, DG_AOS_TICKS, DG_AOS_PHASE = 12, 240, 6   # at 120 Hz: 100 ms passes; AOSTASK
                                                          # every 2 s, 50 ms after a pass
DG_STATE_LEN = 40
# dg_tick_xp state: 0 tick | 1-4 P, 5-8 V, 9-12 U jets (tj6, skip, u, rem) | 13 jets x on
# fraction this tick | 14 COTROLER | 15 INGTS | 16 ALLOWGTS | 17 FLAT on (last 1/ACCONT) |
# 18 NEGUQ | 19 NEGUR | 20 Q drive | 21 R drive (-NEGU as last written to channel 12) |
# 22 CALLGMBL | 23 QGIMTIMR | 24 RGIMTIMR | 25 ACCDOTQ word | 26 ACCDOTR word | 27 AOSU
# word | 28 AOSV word | 29 Q gimbal angle | 30 R gimbal angle (rad, this tick) | 31 LEMMASS
# word | 32 GTS passes | 33 RCS passes | 34 TIMEGMBL calls | 35 NOTALLOW axes | 36-39 spare
DG_NAMES = ("tick", "p_tj6", "p_skip", "p_u", "p_rem", "v_tj6", "v_skip", "v_u", "v_rem",
            "u_tj6", "u_skip", "u_u", "u_rem", "jets", "cotroler", "ingts", "allowgts",
            "flat_on", "neguq", "negur", "drive_q", "drive_r", "callgmbl", "qgimtimr",
            "rgimtimr", "accdotq_w", "accdotr_w", "aosu_w", "aosv_w", "gimbal_q", "gimbal_r",
            "lemmass_w", "n_gts", "n_rcs", "n_timegmbl", "n_notallow", "spare36", "spare37",
            "spare38", "spare39")


def lpvt_cg(mass_kg):
    """L,PVT-CG, engine pivot to centre of mass (m): Luminary's descent fit (AOS:419-427),
    floating point.  Plain arithmetic, so it also takes numpy or jax arrays."""
    a, b, c = LPVT_COEF
    return (a / (mass_kg / SC_MASS + c) + b) * 8.0 * FT_M


def _word(x: float, lsb: float) -> int:
    """x truncated to an AGC single-precision word of resolution lsb (saturated)."""
    return max(-POSMAX, min(POSMAX, int(math.trunc(x / lsb))))


def _word_x(x, lsb, xp):
    return xp.minimum(xp.maximum(_trunc_x(x / lsb, xp), -float(POSMAX)), float(POSMAX))


def _accdot_word(thrust_n: float, lpvt_m: float, jacc: float) -> int:
    """ACCDOTQ (or R) word: T L,PVT-CG 1JACC / TORKJET1 at pi/2^7 (AOS:271-297; DVOVSUB
    gives POSMAX on overflow)."""
    return max(0, min(POSMAX, int(math.trunc(thrust_n * lpvt_m * jacc / TORKJET1 / LSB_ACCDOT))))


def _accdot_word_x(thrust_n, lpvt_m, jacc, xp):
    return xp.minimum(xp.maximum(_trunc_x(thrust_n * lpvt_m * jacc / TORKJET1 / LSB_ACCDOT, xp),
                                 0.0), float(POSMAX))


def gts_negu(theta: float, omega: float, alpha: float, k: float) -> int:
    """The GTS drive law for one axis (TRIM:62-68; code :86-256, :519-567), branch by branch.

    theta = QDIFF (actual - desired attitude, rad), omega = EDOTQ (rate error, rad/s), alpha
    = AOSQ (offset acceleration, rad/s^2), k = KQ (rad/s^3, the AGC word's value).  theta,
    omega and alpha are truncated to their AGC words (pi, pi/4, pi/2 scales); the law is then
    evaluated in double precision (the AGC's double-precision fixed point and 3-step Newton
    root differ in the last bits only).  Returns NEGU: +1, -1, or 0 for NEGUSUM = 0 and for
    K = 0 (TRIM:107-108).  The drive is -NEGU."""
    if not k > 0.0:
        return 0
    th = _word(theta, LSB_E) * LSB_E
    w = _word(omega, LSB_RATE) * LSB_RATE
    a = _word(alpha, LSB_JUV) * LSB_JUV
    q2 = a * a / (2.0 * k)                       # ALPHA^2/2K (:124-147; the 16 pi limit of
                                                 # HUGEQUOT is not reached)
    f1 = w + (q2 if a > 0.0 else -q2)            # OMEGA + ALPHA|ALPHA|/2K (:155-171)
    d = 1 if f1 > 0.0 else (-1 if f1 < 0.0 else 0)   # DEL (:173-186)
    x = (d * w if d != 0 else 0.0) + q2          # DEFUNCT, NEGFNCT2, FUNCT2 (:188-207)
    s = k * th + a * (x - q2 / 3.0)              # ALGORTHM (:113-121), FUNCT3 (:209-231)
    if d != 0:                                   # CCS DEL (:243-249): root term
        s = s + math.sqrt(k * max(x, 0.0)) * (d * x)   # GETROOT, RSTOFGTS, PRODUCT
    return 1 if s > 0.0 else (-1 if s < 0.0 else 0)    # NEGUSUM (:560-567)


def gts_negu_xp(theta, omega, alpha, k, xp):
    """Branch-free gts_negu over arrays (same float operations, same results)."""
    where = xp.where
    ok = k > 0.0
    kk = where(ok, k, 1.0)
    th = _word_x(theta, LSB_E, xp) * LSB_E
    w = _word_x(omega, LSB_RATE, xp) * LSB_RATE
    a = _word_x(alpha, LSB_JUV, xp) * LSB_JUV
    q2 = a * a / (2.0 * kk)
    f1 = w + where(a > 0.0, q2, -q2)
    d = xp.sign(f1)
    x = d * w + q2
    s = kk * th + a * (x - q2 / 3.0) + xp.sqrt(kk * xp.maximum(x, 0.0)) * (d * x)
    return where(ok, xp.sign(s), 0.0)


def uv_words(aos_w: int, j1u: int, db: int, flat: int):
    """1/ACCONT's U (or V) block in powered flight (DRIFTER = 0): BOTHAXES for the AOSU (AOSV)
    word aos_w at pi/2, the 1JACCU word j1u, the DB word db and FLAT = 0 or FLATVAL (ALLOWGTS)
    (AOS:593-601, 659-850, 887-931).  Returns (16 words, ACCSW); accont() builds the same."""
    dbq = _mp(db, BIT13)
    dbval3 = dbq + dbq
    dbval2 = -db + dbq
    t, dbb, axd, sw = _bothaxes(int(aos_w), int(j1u), int(db), dbval2, dbval3, int(flat))
    if flat > 0:
        return tuple(t) + (db, db, db + flat, db + flat, 0, 0), sw
    return tuple(t) + (dbb[1], dbb[2], dbb[4], dbb[3], axd[0], axd[1]), sw


def _invert_x(x, xp):
    return xp.where(x <= BIT9, float(POSMAX),
                    _tdiv_x(float(BIT9 * B14), xp.maximum(x, BIT9 + 1.0), xp))


def _do1net_x(ratio, anet, xp):
    inv = _invert_x(anet, xp)
    return inv, _tdiv_x(-BIT9 * inv, xp.maximum(ratio + BIT9, 1.0), xp)


def uv_words_xp(aos_w, j1u, db, flat, xp):
    """Branch-free uv_words: aos_w, j1u, flat words as arrays (or floats), db a word.  Returns
    (list of 16 word arrays, ACCSW array), equal to uv_words (test_lm_dap.py section 7)."""
    where = xp.where
    aos = xp.asarray(aos_w, dtype=xp.float64)
    j1u = xp.asarray(j1u, dtype=xp.float64)
    flat = xp.asarray(flat, dtype=xp.float64)
    dbi = int(db)
    db = float(dbi)
    dbq = float(_mp(dbi, BIT13))
    dbval3 = dbq + dbq
    dbval2 = -db + dbq
    neg = aos < 0.0                                       # SIGNAOS
    a = xp.abs(aos)
    small = a + M03RS2 <= 0.0                             # NOTMUCH: |AOS| <= AMIN
    inv98 = _invert_x(_mp_x(a, float(BIT12), xp) + a, xp)  # 1/ACOAST against AOS, BIGAOS
    t4 = where(small | ~neg, float(INV03), inv98)
    t5 = where(small | neg, float(INV03), inv98)
    t5s = where(neg, t4, t5)                              # t[5 - s]
    ovf = ~small & (a + 2.0 * j1u + BIT9 > POSMAX)        # rescale to pi (not reached)
    api = _mp_x(a, float(BIT14), xp) + j1u
    inv_o = _mp_x(_invert_x(api, xp), float(BIT14), xp)
    acc_o = _tdiv_x(-BIT8 * inv_o, xp.maximum(api + BIT8, 1.0), xp)
    inv_n, acc_n = _do1net_x(a + j1u + j1u, a + j1u + j1u, xp)
    inv_ma = where(ovf, inv_o, inv_n)                     # max jets, aided by AOS
    acc_ma = where(ovf, acc_o, acc_n)
    an = xp.minimum(a + j1u + BIT9, float(POSMAX)) + M03RS2
    inv_mi, acc_mi = _do1net_x(an, an, xp)                # min jets, aided
    an = -a + j1u + j1u
    an = where(an + M03RS2 <= 0.0, float(-M03RS2), an)    # NETNEG
    inv_mo, acc_mo = _do1net_x(_mp_x(an, t5s, xp), an, xp)   # max jets, opposed
    an2 = -a + j1u
    fix = an2 + M03RS2 <= 0.0                             # FIXMIN: one jet cannot beat AOS
    inv2, acc2 = _do1net_x(_mp_x(an2, t5s, xp), an2, xp)
    inv_mio = where(fix, inv_mo, inv2)                    # min jets, opposed
    acc_mio = where(fix, acc_mo, acc2)
    accsw = where(fix, where(neg, 1.0, -1.0), 0.0)
    t = [where(neg, inv_mi, inv_mio), where(neg, inv_mio, inv_mi),
         where(neg, inv_ma, inv_mo), where(neg, inv_mo, inv_ma), t4, t5,
         where(neg, acc_mi, acc_mio), where(neg, acc_mio, acc_mi),
         where(neg, acc_ma, acc_mo), where(neg, acc_mo, acc_ma)]
    noaos = small & (P0125RS + a + M03RS2 <= 0.0)
    big = ~small
    db1v = where(a + M1875 <= 0.0, _mp_x(2.0 * (2.0 * (2.0 * -a) + BIT14), db, xp), -dbval3)
    d1 = where(big, where(neg, 2.0 * db, db1v), db)
    d2 = where(big, where(neg, db1v, 2.0 * db), db)
    d3 = where(big, where(neg, 2.0 * db, dbval2),
               where(noaos, db, where(neg, 2.0 * dbval3, dbval3)))
    d4 = where(big, where(neg, dbval2, 2.0 * db),
               where(noaos, db, where(neg, dbval3, 2.0 * dbval3)))
    nog = flat <= 0.0
    t += [where(nog, d1, db), where(nog, d2, db), where(nog, d4, db + flat),
          where(nog, d3, db + flat), where(nog, d1 - d3 + flat, 0.0),
          where(nog, d2 - d4 + flat, 0.0)]
    return t, accsw


def dg_tables(db_rad: float, m_lo_kg: float = 6900.0, m_hi_kg: float = 15300.0) -> dict:
    """Per LEMMASS word (4 kg), lem0 + i: the P blocks without and with ALLOWGTS (P0, P1, n x
    16; AOS does not enter the slots TJETLAW reads for P), 1JACCU words, COEFFQ, COEFFR,
    1JACCQ, 1JACCR (rad/s^2) and L,PVT-CG (m), plus lem0, last, the DB word and an accont()
    block for the axis names (ref).  Used by GtsDap and dg_tick_xp alike."""
    import numpy as np
    lem0 = int(math.floor(m_lo_kg / 4.0))
    lem1 = int(math.floor(m_hi_kg / 4.0))
    rows = {k: [] for k in ("P0", "P1", "j1u", "coeffq", "coeffr", "q", "r", "lpvt")}
    for lem in range(lem0, lem1 + 1):
        m = 4.0 * lem + 2.0
        p0, p1 = accont(m, db_rad), accont(m, db_rad, allowgts=True)
        rows["P0"].append(p0.P.words)
        rows["P1"].append(p1.P.words)
        acc = p0.accels
        rows["j1u"].append(acc.words["1JACCU"])
        for k in ("coeffq", "coeffr", "q", "r"):
            rows[k].append(getattr(acc, k))
        rows["lpvt"].append(lpvt_cg(m))
    out = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}
    out.update(lem0=lem0, last=lem1 - lem0, db=_round_away(db_rad / LSB_ANG),
               ref=accont(4.0 * lem0 + 2.0, db_rad, allowgts=True))
    return out


def _tab_index(tabs: dict, lem: int) -> int:
    return min(max(int(lem) - tabs["lem0"], 0), tabs["last"])


def dg_initial_state(tabs: dict, mass_kg: float, thrust_n: float):
    """DAPIDLER's zeros (TJ, NEGU, timers at +0, ALLOWGTS, COTROLER, INGTS; DAPIDLER_PROGRAM.agc:
    100-150), with 1/ACCS done before the DAP starts: the LEMMASS word and ACCDOT at this
    mass and thrust.  ALLOWGTS stays 0 until the first AOSTASK."""
    import numpy as np
    s = np.zeros(DG_STATE_LEN)
    lem = int(math.floor(mass_kg / 4.0))
    i = _tab_index(tabs, lem)
    lp = float(tabs["lpvt"][i])
    s[25] = _accdot_word(thrust_n, lp, float(tabs["q"][i]))
    s[26] = _accdot_word(thrust_n, lp, float(tabs["r"][i]))
    s[31] = lem
    return s


def gimbal_angles(state, xp, dt):
    """The gimbal angles (Q, R) for the tick about to run: last tick's angles moved for dt at
    GIMBAL_RATE in the drive direction written last tick, within +-GIMBAL_LIMIT."""
    gq = xp.minimum(xp.maximum(state[29] + state[20] * GIMBAL_RATE * dt, -GIMBAL_LIMIT),
                    GIMBAL_LIMIT)
    gr = xp.minimum(xp.maximum(state[30] + state[21] * GIMBAL_RATE * dt, -GIMBAL_LIMIT),
                    GIMBAL_LIMIT)
    return gq, gr


class GtsDap:
    """Luminary 099's powered-descent DAP with the trim gimbal, one simulator tick at a time:
    the scalar reference for dg_tick_xp (test_lm_dap.py section 8 runs both closed loop).

    Per 100 ms pass: ACDT+C12 if requested (PAXFILT), RATELOOP and the gimbal timers
    (PRETIMCK), the P-axis jet law, then Q,R by COTROLER / TRYGTS: either RCS (the V then U
    jet laws, TIMEGMBL first if GTS was in control and a Q,R jet is still on) or GTS (the
    drive law on R then Q).  Every 2 s, between passes, AOSTASK: 1/ACCS (LEMMASS, ACCDOT),
    TIMEGMBL unless INGTS, then 1/ACCONT with ALLOWGTS and AOS.  The gimbal moves at
    GIMBAL_RATE while driven and stops at GIMBAL_LIMIT.

    Each tick: gq, gr = gimbal(); the caller works out the offset accelerations the tilted
    thrust makes (alpha = T L sin(angle) / I, positive angles turn +Q and +R); then
    step(gq, gr, alpha_q, alpha_r, errors and rates of P, Q, R, thrust, mass) returns the
    signed P, U, V jets times their on-fraction over the tick."""

    def __init__(self, tabs: dict, dt: float = 1.0 / 120.0, pass_ticks: int = DG_PASS_TICKS,
                 aos_ticks: int = DG_AOS_TICKS, aos_phase: int = DG_AOS_PHASE):
        self.tabs, self.dt = tabs, dt
        self.pass_ticks, self.aos_ticks, self.aos_phase = pass_ticks, aos_ticks, aos_phase

    def reset(self, mass_kg: float, thrust_n: float) -> None:
        s = dg_initial_state(self.tabs, mass_kg, thrust_n)
        self.tick = 0
        ref = self.tabs["ref"]
        self.tm = {ax: AxisJetTimer(ax, ref.axis(ax)) for ax in "PUV"}
        self.js = {ax: JetState() for ax in "PUV"}
        self.cot = self.ing = self.allow = self.flat_on = 0
        self.negu = {"q": 0, "r": 0}
        self.drive = {"q": 0, "r": 0}
        self.call = 0
        self.timer = {"q": 0, "r": 0}
        self.acc_w = {"q": int(s[25]), "r": int(s[26])}
        self.lem = int(s[31])
        self.aos_w = {"u": 0, "v": 0}
        self.g = {"q": 0.0, "r": 0.0}
        self.cnt = {"gts": 0, "rcs": 0, "timegmbl": 0, "notallow": 0}
        self.jets = 0.0
        self._accont()

    # -- pieces of the AGC --------------------------------------------------------------
    def _i(self) -> int:
        return _tab_index(self.tabs, self.lem)

    def _accont(self) -> None:
        """1/ACCONT with the current ALLOWGTS (FLAT) and AOS words."""
        t, i = self.tabs, self._i()
        flat = FLATVAL if self.flat_on else 0
        pw = tuple(int(x) for x in (t["P1"] if self.flat_on else t["P0"])[i])
        self.tm["P"].prm = AxisParams("P", pw, flat, 0, 0)
        for ch in "UV":
            w, sw = uv_words(self.aos_w[ch.lower()], int(t["j1u"][i]), t["db"], flat)
            self.tm[ch].prm = AxisParams(ch, tuple(int(x) for x in w), flat, 0, sw)

    def _acdt_c12(self) -> None:
        for ax in "qr":
            self.drive[ax] = -self.negu[ax]
        self.call = 0

    def _pretimck(self) -> None:
        for ax in "qr":
            if self.timer[ax] > 0:
                self.timer[ax] -= 1
            elif self.timer[ax] == 0:                      # TURNOFFQ/R: halt the drive
                self.negu[ax] = 0
                self.drive[ax] = 0
                self.timer[ax] = TIMER_OFF

    def _timegmbl(self, a_q: float, a_r: float) -> None:
        self.allow = 1
        self.cnt["timegmbl"] += 1
        for ax, alpha in (("r", a_r), ("q", a_q)):
            acc = self.acc_w[ax] * LSB_ACCDOT
            a = _word(alpha, LSB_JUV) * LSB_JUV
            if not acc > 0.0 or a == 0.0:                  # TGOFFNOW
                self.negu[ax] = 0
                continue
            self.negu[ax] = 1 if a > 0.0 else -1           # SETNEGU: NEGU = sgn(AOS)
            td = 0.4 * abs(a) / acc                        # drive time, s
            if td >= 2.0:                                  # NOTALLOW: 2.5 s, ALLOWGTS 0
                self.timer[ax] = NOTALLOW_TIMER
                self.allow = 0
                self.cnt["notallow"] += 1
                continue
            n = int(math.trunc(10.0 * td))                 # in 100 ms passes
            if n == 0:
                self.negu[ax] = 0                          # TGOFFNOW
                continue
            self.timer[ax] = n                             # DRIVEON
        self._acdt_c12()

    def _gts(self, e_q, e_r, w_q, w_r, a_q, a_r) -> None:
        self.cot = -1                                      # next pass RCS
        self.ing = 2
        self.timer["q"] = self.timer["r"] = GTS_TIMER
        self.cnt["gts"] += 1
        for ax, th, w, a in (("r", e_r, w_r, a_r), ("q", e_q, w_q, a_q)):
            k = _mp(self.acc_w[ax], DGBF_W) * LSB_K
            new = gts_negu(th, w, a, k)
            old = self.negu[ax]
            self.negu[ax] = new
            p = old * new
            if p > 0:                                      # LOUPE: same drive continues
                continue
            if p < 0:                                      # REVERSAL: stop now
                self.drive[ax] = 0
            self.call = 1                                  # ZEROLOUP: ACDT+C12 next pass

    # -- one tick -------------------------------------------------------------------------
    def gimbal(self):
        st = [0.0] * DG_STATE_LEN
        st[29], st[30], st[20], st[21] = self.g["q"], self.g["r"], self.drive["q"], self.drive["r"]
        return gimbal_angles(st, _MathXp, self.dt)

    def step(self, gq, gr, a_q, a_r, e_p, e_q, e_r, w_p, w_q, w_r, thrust_n, mass_kg):
        dt, t = self.dt, self.tabs
        t0 = self.tick * dt
        self.g = {"q": gq, "r": gr}
        if self.tick % self.pass_ticks == 0:
            if self.call:                                  # PAXFILT
                self._acdt_c12()
            self._pretimck()
            self.js["P"].apply(self.tm["P"].step(e_p, w_p), t0)
            on = self.js["U"].on_at(t0) or self.js["V"].on_at(t0)   # channel 5
            gts = False
            if self.cot >= 0 and self.allow > 0:           # TRYGTS
                if not on:
                    gts = True
                elif self.ing > 0:                         # CHKINGTS
                    self._timegmbl(a_q, a_r)
                    self.ing = 0
            if gts:
                self.tm["U"].gts_pass()
                self.tm["V"].gts_pass()
                self._gts(e_q, e_r, w_q, w_r, a_q, a_r)
            else:                                          # RCS
                self.cot = 0
                self.cnt["rcs"] += 1
                i = self._i()
                eu, ev = rot_to_uv(e_q, e_r, float(t["coeffq"][i]), float(t["coeffr"][i]))
                wu, wv = rot_to_uv(w_q, w_r, float(t["coeffq"][i]), float(t["coeffr"][i]))
                for ch, e, ed in (("V", ev, wv), ("U", eu, wu)):
                    self.js[ch].apply(self.tm[ch].step(e, ed), t0)
        elif self.tick % self.aos_ticks == self.aos_phase:  # AOSTASK
            self.lem = int(math.floor(mass_kg / 4.0))
            i = self._i()
            lp = float(t["lpvt"][i])
            self.acc_w = {"q": _accdot_word(thrust_n, lp, float(t["q"][i])),
                          "r": _accdot_word(thrust_n, lp, float(t["r"][i]))}
            if self.ing <= 0:
                self._timegmbl(a_q, a_r)
            self.flat_on = 1 if self.allow > 0 else 0
            au, av = rot_to_uv(a_q, a_r, float(t["coeffq"][i]), float(t["coeffr"][i]))
            self.aos_w = {"u": _word(au, LSB_JUV), "v": _word(av, LSB_JUV)}
            self._accont()
        n = {ch: sum((b - a) * u for a, b, u in self.js[ch].segments(t0, t0 + dt)) / dt
             for ch in "PUV"}
        self.jets = abs(n["P"]) + abs(n["U"]) + abs(n["V"])
        self.tick += 1
        return n["P"], n["U"], n["V"]

    def vector(self):
        """The state in dg_tick_xp's layout (rem from the JetStates' turn-off times)."""
        import numpy as np
        s = np.zeros(DG_STATE_LEN)
        t1 = self.tick * self.dt
        s[0] = self.tick
        for k, ax in ((1, "P"), (5, "V"), (9, "U")):
            js = self.js[ax]
            rem = 0.0 if js.u == 0 else (JET_HOLD_S if js.off_at is None else js.off_at - t1)
            s[k:k + 4] = (self.tm[ax].tj6, 1.0 if self.tm[ax].skip else 0.0, js.u, rem)
        s[13:36] = (self.jets, self.cot, self.ing, self.allow, self.flat_on, self.negu["q"],
                    self.negu["r"], self.drive["q"], self.drive["r"], self.call,
                    self.timer["q"], self.timer["r"], self.acc_w["q"], self.acc_w["r"],
                    self.aos_w["u"], self.aos_w["v"], self.g["q"], self.g["r"], self.lem,
                    self.cnt["gts"], self.cnt["rcs"], self.cnt["timegmbl"],
                    self.cnt["notallow"])
        return s


class _MathXp:
    """The few xp functions gimbal_angles needs, on Python floats."""
    minimum = staticmethod(min)
    maximum = staticmethod(max)


def dg_tick_xp(s, gq, gr, a_q, a_r, e_p, e_q, e_r, w_p, w_q, w_r, thrust_n, mass_kg, tabs, xp,
               dt, pass_ticks=DG_PASS_TICKS, aos_ticks=DG_AOS_TICKS, aos_phase=DG_AOS_PHASE):
    """GtsDap.step, branch-free, for numpy or jax.numpy (x64).  s: the DG_STATE_LEN state
    vector (dg_initial_state); gq, gr from gimbal_angles(s, xp, dt); a_q, a_r the offset
    accelerations they make; tabs: dg_tables() (its arrays may be jax arrays).  Returns (new
    state, n_P, n_U, n_V): signed jets times their on-fraction over the tick."""
    where = xp.where
    tick = s[0]
    is_pass = xp.mod(tick, float(pass_ticks)) == 0.0
    is_aos = (xp.mod(tick, float(aos_ticks)) == float(aos_phase)) & ~is_pass
    cot, ing, allow, flat_on = s[14], s[15], s[16], s[17]
    nq, nr, dq, dr, call = s[18], s[19], s[20], s[21], s[22]
    tq, tr, accq, accr = s[23], s[24], s[25], s[26]
    aosu, aosv, lem = s[27], s[28], s[31]
    c_gts, c_rcs, c_tg, c_na = s[32], s[33], s[34], s[35]
    last = float(tabs["last"])
    i = xp.minimum(xp.maximum(lem - tabs["lem0"], 0.0), last).astype(int)
    # PAXFILT: ACDT+C12 if requested
    do = is_pass & (call > 0.5)
    dq, dr, call = where(do, -nq, dq), where(do, -nr, dr), where(do, 0.0, call)

    # PRETIMCK
    def timer(tm, n, d):
        dec = is_pass & (tm > 0.5)
        off = is_pass & (tm > -0.5) & (tm < 0.5)
        return where(dec, tm - 1.0, where(off, float(TIMER_OFF), tm)), where(off, 0.0, n), \
            where(off, 0.0, d)

    tq, nq, dq = timer(tq, nq, dq)
    tr, nr, dr = timer(tr, nr, dr)
    # the blocks from the last 1/ACCS and 1/ACCONT
    fl_on = flat_on > 0.5
    flat = where(fl_on, float(FLATVAL), 0.0)
    rowp = where(fl_on, tabs["P1"][i], tabs["P0"][i])
    wp = [rowp[..., k] for k in range(16)]
    j1u = tabs["j1u"][i]
    wu_, swu = uv_words_xp(aosu, j1u, tabs["db"], flat, xp)
    wv_, swv = uv_words_xp(aosv, j1u, tabs["db"], flat, xp)
    cq, cr = tabs["coeffq"][i], tabs["coeffr"][i]
    ref = tabs["ref"]
    st_p, n_p = axis_tick_xp((s[1], s[2], s[3], s[4]), is_pass, e_p, w_p, ref.P, xp, dt,
                             words=wp, flat=flat)
    # Q,RORGTS / TRYGTS / CHKINGTS
    on = ((xp.abs(s[11]) > 0.5) & (s[12] > 1e-9)) | ((xp.abs(s[7]) > 0.5) & (s[8] > 1e-9))
    tried = is_pass & (cot > -0.5) & (allow > 0.5)
    gts = tried & ~on
    chk = tried & on & (ing > 0.5)
    rcs = is_pass & ~gts

    def timegmbl(mask, allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na, accq, accr):
        out = {}
        for ax, n0, t0_, acc_w, alpha in (("r", nr, tr, accr, a_r), ("q", nq, tq, accq, a_q)):
            acc = acc_w * LSB_ACCDOT
            a = _word_x(alpha, LSB_JUV, xp) * LSB_JUV
            offn = ~(acc > 0.0) | (a == 0.0)
            td = 0.4 * xp.abs(a) / where(acc > 0.0, acc, 1.0)
            na = ~offn & (td >= 2.0)
            n = _trunc_x(10.0 * td, xp)
            zero = ~offn & ~na & (n < 0.5)
            out[ax] = (where(mask, where(offn | zero, 0.0, where(a > 0.0, 1.0, -1.0)), n0),
                       where(mask & na, float(NOTALLOW_TIMER),
                             where(mask & ~offn & ~zero, n, t0_)), mask & na)
        nr, tr, na_r = out["r"]
        nq, tq, na_q = out["q"]
        allow = where(mask, where(na_r | na_q, 0.0, 1.0), allow)
        dq, dr, call = where(mask, -nq, dq), where(mask, -nr, dr), where(mask, 0.0, call)
        c_tg = c_tg + where(mask, 1.0, 0.0)
        c_na = c_na + where(na_r, 1.0, 0.0) + where(na_q, 1.0, 0.0)
        return allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na

    allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na = timegmbl(
        chk, allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na, accq, accr)
    ing = where(chk, 0.0, ing)
    # GTS: R then Q
    for ax in ("r", "q"):
        acc_w, th, w, a = (accr, e_r, w_r, a_r) if ax == "r" else (accq, e_q, w_q, a_q)
        old = nr if ax == "r" else nq
        d = dr if ax == "r" else dq
        new = gts_negu_xp(th, w, a, _mp_x(acc_w, float(DGBF_W), xp) * LSB_K, xp)
        p = old * new
        d = where(gts & (p < -0.5), 0.0, d)
        call = where(gts & (p < 0.5), 1.0, call)
        if ax == "r":
            nr, dr = where(gts, new, old), d
        else:
            nq, dq = where(gts, new, old), d
    cot = where(gts, -1.0, where(rcs, 0.0, cot))
    ing = where(gts, 2.0, ing)
    tq = where(gts, float(GTS_TIMER), tq)
    tr = where(gts, float(GTS_TIMER), tr)
    # RCS on V then U (the law runs only on RCS passes)
    eu, ev = rot_to_uv(e_q, e_r, cq, cr)
    wu, wv = rot_to_uv(w_q, w_r, cq, cr)
    st_v, n_v = axis_tick_xp((s[5], s[6], s[7], s[8]), is_pass, ev, wv, ref.V, xp, dt,
                             words=wv_, flat=flat, accsw=swv, law=~gts)
    st_u, n_u = axis_tick_xp((s[9], s[10], s[11], s[12]), is_pass, eu, wu, ref.U, xp, dt,
                             words=wu_, flat=flat, accsw=swu, law=~gts)
    # AOSTASK, between passes
    lem2 = xp.floor(mass_kg / 4.0)
    i2 = xp.minimum(xp.maximum(lem2 - tabs["lem0"], 0.0), last).astype(int)
    lp = tabs["lpvt"][i2]
    accq = where(is_aos, _accdot_word_x(thrust_n, lp, tabs["q"][i2], xp), accq)
    accr = where(is_aos, _accdot_word_x(thrust_n, lp, tabs["r"][i2], xp), accr)
    lem = where(is_aos, lem2, lem)
    allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na = timegmbl(
        is_aos & ~(ing > 0.5), allow, nq, nr, tq, tr, dq, dr, call, c_tg, c_na, accq, accr)
    flat_on = where(is_aos, where(allow > 0.5, 1.0, 0.0), flat_on)
    au, av = rot_to_uv(a_q, a_r, tabs["coeffq"][i2], tabs["coeffr"][i2])
    aosu = where(is_aos, _word_x(au, LSB_JUV, xp), aosu)
    aosv = where(is_aos, _word_x(av, LSB_JUV, xp), aosv)
    jets = xp.abs(n_p) + xp.abs(n_u) + xp.abs(n_v)
    c_gts = c_gts + where(gts, 1.0, 0.0)
    c_rcs = c_rcs + where(rcs, 1.0, 0.0)
    vals = [tick + 1.0, *st_p, *st_v, *st_u, jets, cot, ing, allow, flat_on, nq, nr, dq, dr,
            call, tq, tr, accq, accr, aosu, aosv, gq, gr, lem, c_gts, c_rcs, c_tg, c_na,
            s[36], s[37], s[38], s[39]]
    return xp.stack([xp.asarray(v, dtype=xp.float64) for v in vals]), n_p, n_u, n_v


# ---------------------------------------------------------------------------------------
# The rate and offset-acceleration estimator (variant DGE)
# ---------------------------------------------------------------------------------------
#
# Every 100 ms pass, before the jet laws and GTS (PAX = P-AXIS_RCS_AUTOPILOT.agc, KAL =
# KALMAN_FILTER.agc, DAPIDLER = DAPIDLER_PROGRAM.agc):
#   PAXIS ......................... PAX:52-57    read CDUX, CDUY, CDUZ
#   RATELOOP, ROTORQUE, BACKP ..... KAL:37-93, PAX:138-142   jet-seconds fired over the pass
#        just ended: the whole pass (.1 s) when the TJ register holds more than 161 T6
#        counts, else TJ x 11 (".24 PLUS": a T6 count is 10.24 units of 2**-14 s, so short
#        firings count 7.4 % long); times NO.PJETS (U, V).  JETRATE = 1JACC x P, JETRATEQ =
#        1JACCQ (U - V), JETRATER = 1JACCR (U + V)
#   rate derivation ............... PAX:144-246  CDU differences (MSU) through M11..M32, times
#        40 (DV by 1/40; 45 deg/s saturation): the mean body rate over the pass, 39 counts
#        (0.107 deg/s) per CDU count.  TRAPED += that - (OMEGA + half of JETRATE and, on Q,
#        R, of AOSTERM), saturated
#   trap correction ............... PAX:247-345  when |TRAPED| >= 512 (LMTRAP = -510; 512
#        counts at pi/40 are 0.14 deg of angle): OMEGA += TRAPED/N, on Q and R also AOS +=
#        5 (TRAPED/N)/(N + LMKAOSN), TRAPED := 0, N := LMOMEGAN.  Every pass N += 1 and
#        OMEGA += JETRATE (+ AOSTERM on Q, R)
#   WORKTIME ...................... PAX:347-377  powered flight: AOS (double precision) +=
#        QACCDOT x CALLCODE (x .1016 s), AOSTERM = .2 AOS (the rate AOS adds in .1 s)
#   STARTDAP ...................... DAPIDLER:96-165  zeros, N = 2, old CDUs = the CDUs
# QACCDOT = -NEGU x ACCDOT: set by ACDT+C12 and by 1/ACCS from the channel 12 drive bits,
# zeroed by TURNOFFQ and REVERSAL (TRIM:268-275, AOS:307-334, PAX:432-444, TRIM:582-584),
# i.e. the drive on channel 12 times ACCDOT.  LMTRAP, LMOMEGAN, LMKAOSN are pad loads; the
# values used are those ERASABLE_ASSIGNMENTS lists for the LM alone (ERAS:1684-1689: 77001,
# 0, 74 octal).  The AOS words read by GTS, TIMEGMBL and 1/ACCONT are AOSQ's and AOSR's high
# words (taken here as the double-precision value truncated; the AGC's unnormalised
# double words can differ by one count).
#
# The IMU.  CDUX, CDUY, CDUZ are the outer, inner and middle gimbal angles, 2**15 counts a
# turn (0.011 deg).  Stable member: the simulator's world axes (x downrange, y crossrange,
# z up), i.e. aligned with the landing site.  Gimbal order as the LM's: inner about Q (body
# y), middle about R (body x), outer about P (body z, the thrust axis); body <- stable =
# R3(CDUX) R1(CDUZ) R2(CDUY) in the simulator's axes.  The simulator calls R = +body x,
# so its P, Q, R are left-handed, and in its axes the rate matrix is
#     P = dX - sin Z dY,   Q = cos X cos Z dY - sin X dZ,   R = sin X cos Z dY + cos X dZ,
# Luminary's (M11 = sin Z, M22 = sin X, M31 = -sin X cos Z) with the three sine terms of
# the other sign (the middle angle runs the other way).  Where Luminary refreshes M11..M32
# is not in the files read; here they come from the CDUs at each pass, truncated to words.

CDU_LSB = 2.0 * math.pi / 2 ** 15   # rad per CDU count
D1_40 = _dec(.025)          # 410, "1/40" (PAX:1036): DV by it multiplies by 40
CDU_OVF = 409               # |dCDU high word| > 409 counts -> rate POSMAX (-OCT630, PAX:110-121)
LMTRAP = -0o776             # 77001 octal = -510 (ERAS:1687)
LMOMEGAN = 0                # (ERAS:1688)
LMKAOSN = 0o74              # 60 (ERAS:1689)
P100MS = -_dec(-.1)         # 1638, -100MS negated (PAX:1032)
ELEVEN = 11                 # (FIXED_FIXED:75, KAL:73)
FIVE = 5                    # (FIXED_FIXED:68, PAX:283)
D200MS = _dec(.2)           # 3277 (PAX:1033)
CALLCODE = 0o32             # 26 = .1 at 2^6 (FIXED_FIXED:92, PAX:360)
N_TRAPS0 = 2                # STARTDAP (DAPIDLER:162-165)
DGE_STATE_LEN = 72
# dge_tick_xp state: 0-39 dg_tick_xp's | 40-42 OMEGAP, OMEGAQ, OMEGAR (pi/4 rad/s) | 43-45
# TRAPEDP, Q, R (pi/40 rad) | 46-48 NPTRAPS, NQ, NR | 49 AOSQ, 50 AOSR (double precision, in
# counts of the high word, pi/2 rad/s^2) | 51 AOSQTERM, 52 AOSRTERM (pi/4 rad/s) | 53-55 CDUX,
# Y, Z at the last pass | 56-58 NO.PJETS, NO.UJETS, NO.VJETS | 59-61 trap corrections P, Q,
# R so far | 62-63 true offset accelerations Q, R (rad/s^2) and 64-66 true rates P, Q, R
# (rad/s), as given by the caller this tick (not used) | 67-69 the CDU rates of the last
# pass (pi/4 rad/s) | 70-71 spare
DGE_NAMES = DG_NAMES + (
    "omegap_w", "omegaq_w", "omegar_w", "trapedp", "trapedq", "trapedr", "nptraps", "nqtraps",
    "nrtraps", "aosq", "aosr", "aosqterm", "aosrterm", "cdux", "cduy", "cduz", "no_pjets",
    "no_ujets", "no_vjets", "traps_p", "traps_q", "traps_r", "true_alpha_q", "true_alpha_r",
    "true_wp", "true_wq", "true_wr", "cdurate_p", "cdurate_q", "cdurate_r", "spare70",
    "spare71")


def cdu_counts_xp(bx, by, bz, xp):
    """CDUX, CDUY, CDUZ (floats holding integers in [-16384, 16383]) for a body whose x, y, z
    axes in world (stable-member) coordinates are bx, by, bz.  Rows of body <- stable are
    bx, by, bz: bz = (cos Z sin Y, -sin Z, cos Z cos Y), bx[1] = sin X cos Z, by[1] = cos X
    cos Z.  A counter reads the angle's whole counts (floor)."""
    z = xp.arcsin(xp.clip(-bz[1], -1.0, 1.0))
    y = xp.arctan2(bz[0], bz[2])
    x = xp.arctan2(bx[1], by[1])

    def cnt(a):
        return xp.mod(xp.floor(a / CDU_LSB) + 16384.0, 32768.0) - 16384.0

    return cnt(x), cnt(y), cnt(z)


def m_words_xp(cx, cz, xp):
    """M11, M21, M22, M31, M32 words (scaled at 1, truncated, saturated) from CDUX, CDUZ
    counts, in the simulator's axes (see above)."""
    x, z = cx * CDU_LSB, cz * CDU_LSB
    sx, cxx, sz, czz = xp.sin(x), xp.cos(x), xp.sin(z), xp.cos(z)
    return tuple(_word_x(v, 1.0 / B14, xp) for v in (-sz, cxx * czz, -sx, sx * czz, cxx))


def word_in(k: int, lsb: float) -> float:
    """A value inside word k's interval, (k + sgn(k)/2) lsb, so that truncating it to a word
    gives k again (k lsb itself comes back as k - 1 for about one word in six)."""
    return (k + (0.5 if k > 0 else (-0.5 if k < 0 else 0.0))) * lsb


def word_in_x(k, lsb, xp):
    return (k + 0.5 * xp.sign(k)) * lsb


def jet_seconds_word(tj6: int, nj: int) -> int:
    """RATELOOP (KAL:37-73): jet-seconds (at 1 jet-second) fired over the pass just ended,
    from the TJ register before this pass counts it down and the jet count of that firing."""
    if abs(tj6) - 1 + M100MST6 > 0:
        a = P100MS if tj6 > 0 else -P100MS
    else:
        a = tj6 * ELEVEN
    return a * nj


def jet_seconds_word_xp(tj6, nj, xp):
    full = xp.abs(tj6) - 1.0 + M100MST6 > 0.0
    return xp.where(full, xp.sign(tj6) * float(P100MS), tj6 * float(ELEVEN)) * nj


def _sat(x: int) -> int:
    """OVERSUB (PAX:126-132)."""
    return max(-POSMAX, min(POSMAX, x))


def _sat_x(x, xp):
    return xp.minimum(xp.maximum(x, -float(POSMAX)), float(POSMAX))


def _msu(a: int, b: int) -> int:
    """MSU: the difference of two CDU readings, modulo a turn."""
    return (a - b + 16384) % 32768 - 16384


def _msu_x(a, b, xp):
    return xp.mod(a - b + 16384.0, 32768.0) - 16384.0


def _cdu_rate(num: int) -> int:
    """SUBDIVDE +3, DIVIDER (PAX:104-124).  num: the angle difference, double precision, in
    2**-28 of pi (high word x 2**14 + low word).  DV by 1/40 unless the high word is over 409
    counts (45 deg/s), then POSMAX with its sign.  The high word is taken as num truncated
    (the AGC's unnormalised double word can differ by one count; only the 45 deg/s test
    reads it)."""
    h = _tdiv(num, B14)
    if abs(h) > CDU_OVF:
        return POSMAX if h > 0 else -POSMAX
    return _tdiv(num, D1_40)


def _cdu_rate_x(num, xp):
    h = _tdiv_x(num, float(B14), xp)
    return xp.where(xp.abs(h) > CDU_OVF, xp.sign(h) * float(POSMAX),
                    _tdiv_x(num, float(D1_40), xp))


class RateEstimator:
    """Luminary 099's rate derivation and offset-acceleration estimator, scalar, in AGC words
    (see above).  pass_() once per 100 ms pass."""

    def __init__(self):
        self.omega = [0, 0, 0]        # OMEGAP, OMEGAQ, OMEGAR
        self.traped = [0, 0, 0]
        self.n = [N_TRAPS0] * 3
        self.aos = [0.0, 0.0]         # AOSQ, AOSR (double precision, high-word counts)
        self.aosterm = [0, 0]
        self.old = None               # OLDXFORP, OLDYFORP, OLDZFORQ
        self.traps = [0, 0, 0]

    def aos_word(self, k: int) -> int:
        return int(math.trunc(self.aos[k]))

    def pass_(self, cdu, jsec, j1, qaccdot: int, raccdot: int):
        """cdu: CDUX, CDUY, CDUZ counts; jsec: jet-seconds words P, U, V (jet_seconds_word);
        j1: 1JACC, 1JACCQ, 1JACCR words; qaccdot, raccdot: QACCDOT, RACCDOT words.  Returns
        the CDU rates (words)."""
        import numpy as np
        cdu = tuple(int(c) for c in cdu)
        if self.old is None:                                   # STARTDAP
            self.old = cdu
        dx, dy, dz = (_msu(a, b) for a, b in zip(cdu, self.old))
        self.old = cdu
        m11, m21, m22, m31, m32 = (int(v) for v in m_words_xp(float(cdu[0]), float(cdu[2]), np))
        jr = [_mp(jsec[0], j1[0]),                             # BACKP (PAX:138-142)
              _mp(jsec[1] - jsec[2], j1[1]),                   # ROTORQUE (KAL:84-93)
              _mp(jsec[1] + jsec[2], j1[2])]
        tr = self.traped
        tr[0] += _mp(-jr[0], BIT14)                            # PAX:162-165
        tr[1] += _mp(jr[1] + self.aosterm[0], -BIT14)          # PAX:166-170
        tr[2] += _mp(jr[2] + self.aosterm[1], -BIT14)          # PAX:171-175
        rate = [_cdu_rate(dx * B14 + m11 * dy),                # PAX:177-190
                _cdu_rate(m21 * dy + m22 * dz),                # PAX:200-214
                _cdu_rate(m31 * dy + m32 * dz)]                # PAX:225-236
        for k in range(3):
            tr[k] = _sat(tr[k] + rate[k] - self.omega[k])
        for k in range(3):                                     # PAX:247-345
            if abs(tr[k]) - 1 + LMTRAP > 0:
                dw = _tdiv(tr[k], self.n[k])
                tr[k] = 0
                self.omega[k] = _sat(self.omega[k] + dw)
                if k > 0:
                    self.aos[k - 1] += _tdiv(FIVE * dw, self.n[k] + LMKAOSN)
                self.n[k] = LMOMEGAN
                self.traps[k] += 1
            self.n[k] += 1
            self.omega[k] = _sat(self.omega[k] + jr[k] + (self.aosterm[k - 1] if k > 0 else 0))
        for k, acd in ((0, qaccdot), (1, raccdot)):            # WORKTIME (PAX:358-377)
            self.aos[k] += acd * CALLCODE / B14
            self.aosterm[k] = _mp(self.aos_word(k), D200MS)
        return rate


def est_pass_xp(est, cdu, jsec, j1, qaccdot, raccdot, first, xp):
    """RateEstimator.pass_, branch-free.  est: 19 arrays (OMEGA P, Q, R, TRAPED P, Q, R, N P,
    Q, R, AOSQ, AOSR, AOSQTERM, AOSRTERM, old CDUX, Y, Z, trap counts P, Q, R); first: the
    STARTDAP pass (old CDUs := cdu).  Returns (19 new arrays, CDU rates P, Q, R)."""
    where = xp.where
    om, tr, n = list(est[0:3]), list(est[3:6]), list(est[6:9])
    aos, at, old, traps = list(est[9:11]), list(est[11:13]), list(est[13:16]), list(est[16:19])
    old = [where(first, c, o) for c, o in zip(cdu, old)]
    dx, dy, dz = (_msu_x(c, o, xp) for c, o in zip(cdu, old))
    m11, m21, m22, m31, m32 = m_words_xp(cdu[0], cdu[2], xp)
    jr = [_mp_x(jsec[0], j1[0], xp), _mp_x(jsec[1] - jsec[2], j1[1], xp),
          _mp_x(jsec[1] + jsec[2], j1[2], xp)]
    tr[0] = tr[0] + _mp_x(-jr[0], float(BIT14), xp)
    tr[1] = tr[1] + _mp_x(jr[1] + at[0], -float(BIT14), xp)
    tr[2] = tr[2] + _mp_x(jr[2] + at[1], -float(BIT14), xp)
    rate = [_cdu_rate_x(dx * B14 + m11 * dy, xp), _cdu_rate_x(m21 * dy + m22 * dz, xp),
            _cdu_rate_x(m31 * dy + m32 * dz, xp)]
    tr = [_sat_x(tr[k] + rate[k] - om[k], xp) for k in range(3)]
    for k in range(3):
        fire = xp.abs(tr[k]) - 1.0 + LMTRAP > 0.0
        dw = _tdiv_x(tr[k], n[k], xp)
        om[k] = where(fire, _sat_x(om[k] + dw, xp), om[k])
        if k > 0:
            aos[k - 1] = aos[k - 1] + where(fire, _tdiv_x(FIVE * dw, n[k] + LMKAOSN, xp), 0.0)
        tr[k] = where(fire, 0.0, tr[k])
        n[k] = where(fire, float(LMOMEGAN), n[k]) + 1.0
        traps[k] = traps[k] + where(fire, 1.0, 0.0)
        om[k] = _sat_x(om[k] + jr[k] + (at[k - 1] if k > 0 else 0.0), xp)
    for k, acd in ((0, qaccdot), (1, raccdot)):
        aos[k] = aos[k] + acd * CALLCODE / B14
        at[k] = _mp_x(_trunc_x(aos[k], xp), float(D200MS), xp)
    return om + tr + n + aos + at + list(cdu) + traps, rate


def dge_tables(db_rad: float, m_lo_kg: float = 6900.0, m_hi_kg: float = 15300.0) -> dict:
    """dg_tables plus the 1JACC, 1JACCQ, 1JACCR words per LEMMASS word (j1p, j1q, j1r)."""
    import numpy as np
    out = dg_tables(db_rad, m_lo_kg, m_hi_kg)
    rows = {"j1p": [], "j1q": [], "j1r": []}
    for lem in range(out["lem0"], out["lem0"] + out["last"] + 1):
        w = jet_accels(4.0 * lem + 2.0).words
        for k, name in (("j1p", "1JACC"), ("j1q", "1JACCQ"), ("j1r", "1JACCR")):
            rows[k].append(w[name])
    out.update({k: np.asarray(v, dtype=np.float64) for k, v in rows.items()})
    return out


def dge_initial_state(tabs: dict, mass_kg: float, thrust_n: float):
    """dg_initial_state, then STARTDAP's estimator: zeros and N = 2 (the old CDUs are set at
    the first pass)."""
    import numpy as np
    s = np.zeros(DGE_STATE_LEN)
    s[:DG_STATE_LEN] = dg_initial_state(tabs, mass_kg, thrust_n)
    s[46:49] = N_TRAPS0
    return s


class GtsDapE(GtsDap):
    """GtsDap with Luminary's rate derivation and offset estimator: at each pass the CDUs
    go through RateEstimator, and the jet laws, GTS, TIMEGMBL and 1/ACCONT get OMEGA and
    AOS (high words) in place of the true rates and offset accelerations.  The scalar
    reference for dge_tick_xp (test_lm_dap.py section 9).

    Each tick: gq, gr = gimbal(); step(gq, gr, cdu, e_p, e_q, e_r, thrust, mass, truth) with
    cdu = CDUX, CDUY, CDUZ counts (cdu_counts_xp) and truth = (true alpha Q, R, rates P, Q,
    R), stored for the record only."""

    def reset(self, mass_kg: float, thrust_n: float) -> None:
        super().reset(mass_kg, thrust_n)
        self.est = RateEstimator()
        self.nj = {"P": 0, "U": 0, "V": 0}
        self.truth = (0.0,) * 5
        self.rate_w = [0, 0, 0]

    def step(self, gq, gr, cdu, e_p, e_q, e_r, thrust_n, mass_kg, truth=None):
        is_pass = self.tick % self.pass_ticks == 0
        if is_pass:
            t, i = self.tabs, self._i()
            dq = -self.negu["q"] if self.call else self.drive["q"]   # after PAXFILT's ACDT+C12
            dr = -self.negu["r"] if self.call else self.drive["r"]
            jsec = [jet_seconds_word(self.tm[ax].tj6, self.nj[ax]) for ax in "PUV"]
            j1 = (int(t["j1p"][i]), int(t["j1q"][i]), int(t["j1r"][i]))
            self.rate_w = self.est.pass_(cdu, jsec, j1, dq * self.acc_w["q"],
                                         dr * self.acc_w["r"])
        e = self.est
        w_p, w_q, w_r = (word_in(k, LSB_RATE) for k in e.omega)
        a_q, a_r = word_in(e.aos_word(0), LSB_JUV), word_in(e.aos_word(1), LSB_JUV)
        out = super().step(gq, gr, a_q, a_r, e_p, e_q, e_r, w_p, w_q, w_r, thrust_n, mass_kg)
        if is_pass:
            for ax in "PUV":
                if self.js[ax].u != 0:
                    self.nj[ax] = abs(self.js[ax].u)
        if truth is not None:
            self.truth = tuple(float(x) for x in truth)
        return out

    def vector(self):
        import numpy as np
        s = np.zeros(DGE_STATE_LEN)
        s[:DG_STATE_LEN] = super().vector()
        e = self.est
        old = e.old if e.old is not None else (0, 0, 0)
        s[40:59] = (*e.omega, *e.traped, *e.n, *e.aos, *e.aosterm, *old,
                    self.nj["P"], self.nj["U"], self.nj["V"])
        s[59:62] = e.traps
        s[62:67] = self.truth
        s[67:70] = self.rate_w
        return s


def dge_tick_xp(s, gq, gr, cdu, e_p, e_q, e_r, thrust_n, mass_kg, tabs, xp, dt, truth=None,
                pass_ticks=DG_PASS_TICKS, aos_ticks=DG_AOS_TICKS, aos_phase=DG_AOS_PHASE):
    """GtsDapE.step, branch-free, for numpy or jax.numpy (x64).  s: the DGE_STATE_LEN state
    (dge_initial_state); cdu: CDUX, CDUY, CDUZ counts; tabs: dge_tables(); truth: (true alpha
    Q, R, rates P, Q, R) for the record, or None.  Returns (new state, n_P, n_U, n_V)."""
    where = xp.where
    tick = s[0]
    is_pass = xp.mod(tick, float(pass_ticks)) == 0.0
    last = float(tabs["last"])
    i = xp.minimum(xp.maximum(s[31] - tabs["lem0"], 0.0), last).astype(int)
    call = s[22] > 0.5
    dq = where(call, -s[18], s[20])                     # the drive after PAXFILT's ACDT+C12
    dr = where(call, -s[19], s[21])
    jsec = [jet_seconds_word_xp(s[1], s[56], xp), jet_seconds_word_xp(s[9], s[57], xp),
            jet_seconds_word_xp(s[5], s[58], xp)]
    j1 = (tabs["j1p"][i], tabs["j1q"][i], tabs["j1r"][i])
    est0 = [s[k] for k in range(40, 56)] + [s[59], s[60], s[61]]
    est1, rate = est_pass_xp(est0, [xp.asarray(c, dtype=xp.float64) for c in cdu], jsec, j1,
                             dq * s[25], dr * s[26], tick < 0.5, xp)
    est = [where(is_pass, b, a) for a, b in zip(est0, est1)]
    rate = [where(is_pass, r, s[67 + k]) for k, r in enumerate(rate)]
    w = [word_in_x(est[k], LSB_RATE, xp) for k in range(3)]
    a_q = word_in_x(_trunc_x(est[9], xp), LSB_JUV, xp)
    a_r = word_in_x(_trunc_x(est[10], xp), LSB_JUV, xp)
    st, n_p, n_u, n_v = dg_tick_xp(s[:DG_STATE_LEN], gq, gr, a_q, a_r, e_p, e_q, e_r, w[0], w[1],
                                   w[2], thrust_n, mass_kg, tabs, xp, dt, pass_ticks, aos_ticks,
                                   aos_phase)
    nj = [where(is_pass & (xp.abs(st[k]) > 0.5), xp.abs(st[k]), s[56 + j])
          for j, k in enumerate((3, 11, 7))]                # P, U, V jets on after this pass
    tv = [s[62 + k] for k in range(5)] if truth is None else list(truth)
    vals = [*est[0:16], *nj, *est[16:19], *tv, *rate, s[70], s[71]]
    tail = xp.stack([xp.asarray(v, dtype=xp.float64) for v in vals])
    return xp.concatenate([st, tail]), n_p, n_u, n_v



# ---------------------------------------------------------------------------------------
# Plant, not Luminary: Eagle's centre of gravity off the thrust axis (variant DGEC)
# ---------------------------------------------------------------------------------------
#
# Apollo 11 Mission Report, Table A-I (LM mass properties; weights and centres of gravity
# measured before flight, then corrected for the expendables used): the CG at YA, ZA =
# 0.2, 0.8 in at DOI cutoff (33,401.6 lb) and 0.4, 1.6 in at lunar landing (16,153.2 lb).
# The engine pivot is on the X axis, so at zero gimbal the thrust line misses the CG by
# (YA, ZA).  Per axis the offset is modelled as a + b / mass through both points: the dry
# mass's fixed lateral moment over the total mass, with the propellant centred (b / mass
# alone fits both points within 3 %).  In the simulator's body axes (x = LM Z, y = LM Y,
# z = LM X, its frame a mirror image of the LM's, as everywhere in this file): ox = ZA,
# oy = YA.  With the pivot at (0, 0, -L) from the CG plus the offset, i.e. at (-ox, -oy, -L),
# and the thrust T (-sin gq, sin gr, c), c = sqrt(1 - sin^2 gq - sin^2 gr), in body axes,
# the torque about the CG is
#     T (L sin gr - oy c,   L sin gq + ox c,   -(ox sin gr + oy sin gq))      (x, y, z),
# zero when the thrust passes through the CG: sin gq = -ox c / L, sin gr = oy c / L.  At
# landing (L,PVT-CG 1.534 m) the trim is gq = -1.52 deg, gr = +0.38 deg; at the simulator's
# start (11,190 kg, 1.07 m) -1.45 and +0.36 deg: the offset grows as the tanks empty, but so
# does the lever arm, and the trim angle hardly moves.

LB_KG = 0.45359237
IN_M = 0.0254
CG_TABLE_A1 = ((33_401.6, 0.2, 0.8), (16_153.2, 0.4, 1.6))   # weight (lb), YA, ZA (in)


def _cg_fit():
    (w1, y1, z1), (w2, y2, z2) = CG_TABLE_A1
    i1, i2 = 1.0 / (w1 * LB_KG), 1.0 / (w2 * LB_KG)
    by, bz = (y2 - y1) / (i2 - i1), (z2 - z1) / (i2 - i1)
    return y1 - by * i1, by, z1 - bz * i1, bz


CG_AY, CG_BY, CG_AZ, CG_BZ = _cg_fit()        # YA = CG_AY + CG_BY / m (in, m in kg); ZA alike


def cg_offset_xp(mass_kg):
    """ox, oy (m): the CG's offset from the thrust axis along the simulator's body x (LM Z)
    and y (LM Y) at this mass.  Plain arithmetic: floats, numpy or jax arrays."""
    inv = 1.0 / mass_kg
    return (CG_AZ + CG_BZ * inv) * IN_M, (CG_AY + CG_BY * inv) * IN_M


def cg_torque_xp(thrust_n, l_m, sq, sr, ox, oy, xp):
    """Torque (body x, y, z) of the thrust about the CG: pivot at (-ox, -oy, -l_m), thrust
    thrust_n along (-sq, sr, c) with sq, sr the sines of the Q and R gimbal angles."""
    c = xp.sqrt(xp.maximum(1.0 - sq * sq - sr * sr, 0.0))
    return (thrust_n * (l_m * sr - oy * c), thrust_n * (l_m * sq + ox * c),
            -thrust_n * (ox * sr + oy * sq))


def cg_trim_xp(ox, oy, l_m, xp):
    """The gimbal angles (Q, R) that put the thrust through the CG."""
    c = 1.0 / xp.sqrt(1.0 + (ox * ox + oy * oy) / (l_m * l_m))
    return xp.arcsin(-ox * c / l_m), xp.arcsin(oy * c / l_m)


if __name__ == "__main__":
    print(accont(7327.0, POWERDB_RAD).summary())
