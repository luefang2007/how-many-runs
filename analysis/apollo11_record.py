"""The Apollo 11 powered-descent record used to check the nominal simulation.

Times are ground elapsed time (GET). The simulation's clock starts at landing-radar
lock-on, which the example places at GET 102:37:53, so t = GET - 102:37:53.

Sources
    MR      Apollo 11 Mission Report (MSC-00171, reprinted as NASA SP-238): the event
            table of the descent, the touchdown conditions, the propellant summary.
    ALSJ    Apollo Lunar Surface Journal, "The First Lunar Landing"
            (https://apollojournals.org/alsj/a11/a11.landing.html): the air-to-ground
            and onboard voice transcript.
    TND     F. V. Bennett, "Apollo Experience Report: Mission Planning for Lunar
            Module Descent and Ascent", NASA TN D-6846 (1972): the premission plan.

Two cautions. The voice callouts are stamped when they were spoken, not when the
display showed the number: the Journal notes a 13-second gap between landing-radar
lock-on in the Mission Report (102:37:51) and the call that reports it (102:38:04) as
"the size of errors that can occur in transcript times". And the callouts were
transcribed for this project through an automated page reader in two independent
passes that agreed; they have not been checked line by line against the audio.

`ROLE` marks how the example's reference trajectory relates to each item:
    input      used to build or calibrate the reference the controller tracks
    held-out   not used; an independent check of the simulation
"""

from __future__ import annotations

FT = 0.3048
LB = 0.45359237
WINDOW_START_GET = (102, 37, 53)


def t_of(get: str) -> float:
    """Seconds after the simulation's window start for a GET 'hhh:mm:ss'."""
    h, m, s = (float(part) for part in get.split(":"))
    h0, m0, s0 = WINDOW_START_GET
    return (h - h0) * 3600.0 + (m - m0) * 60.0 + (s - s0)


# Mission Report event table. (name, GET, role, note)
EVENTS = [
    ("powered descent initiation", "102:33:05", "outside window", "DPS ignition"),
    ("landing radar data good", "102:37:51", "input", "the example starts 2 s later"),
    ("throttle recovery", "102:39:31", "input", "386 s after ignition; 384 s predicted"),
    ("P64, high gate", "102:41:32", "input", "7,129 ft, 125 ft/s descent"),
    ("attitude hold", "102:43:13", "held-out", "crew takes over attitude"),
    ("P66", "102:43:22", "held-out", "manual rate of descent; the example uses 102:43:46"),
    ("low-level propellant light", "102:44:28", "held-out", ""),
    ("landing", "102:45:40", "input", "engine cutoff after a 756.39 s burn"),
]

# Mission Report touchdown conditions.
TOUCHDOWN = {
    "vertical_speed_mps": 1.7 * FT,  # 1.7 ft/s down
    "lateral_speed_mps": 2.1 * FT,  # 2.1 ft/s to the crew's left
    "forward_speed_mps": 0.0,  # "negligible forward velocity"
    "pitch_deg": 0.8,
    "roll_deg": 2.6,
}

# Mission Report descent-propulsion summary, whole burn from ignition (not the window).
PROPELLANT = {
    "loaded_kg": 18184 * LB,
    "consumed_to_cutoff_kg": 17414 * LB,  # includes the descent-orbit-insertion burn
    "remaining_total_kg": 770 * LB,
    "remaining_usable_kg": 698 * LB,
}

# ALSJ voice callouts. (GET, altitude ft, descent rate ft/s, forward speed ft/s)
CALLOUTS = [
    ("102:41:51", 5000, 100, None),
    ("102:42:13", 3000, 70, None),
    ("102:42:24", 2000, 50, None),
    ("102:42:37", 1000, 30, None),
    ("102:43:01", 750, 23, None),
    ("102:43:07", 700, 21, None),
    ("102:43:11", 600, 19, None),
    ("102:43:16", 540, 15, None),
    ("102:43:26", 400, 9, 58),
    ("102:43:33", 350, 4, None),
    ("102:43:35", 330, 3.5, None),
    ("102:43:46", 300, 3.5, 47),
    ("102:43:52", 270, 1.5, None),
    ("102:44:07", 250, 2.5, 19),
    ("102:44:16", 220, 3.5, 13),
    ("102:44:23", None, None, 11),
    ("102:44:24", 200, 4.5, None),
    ("102:44:26", None, 5.5, None),
    ("102:44:31", 160, 6.5, None),
    ("102:44:33", None, 5.5, 9),
    ("102:44:40", 120, None, None),
    ("102:44:45", 100, 3.5, 9),
    ("102:44:54", 75, 0.5, 6),
    ("102:45:08", 60, 2.5, 2),
    ("102:45:17", 40, 2.5, None),
    ("102:45:21", 30, 2.5, None),
    ("102:45:25", 20, 0.5, 4),
]

# The two forward-speed callouts the example calibrates its reference to
# (apollo/reference.py: ANCHOR_333S_MPS, ANCHOR_353S_MPS). The rest are held out.
FORWARD_INPUTS = {"102:43:26", "102:43:46"}

# TN D-6846 premission plan. (event, time from ignition 'm:ss', inertial speed ft/s,
# altitude rate ft/s, altitude ft)
PREMISSION = [
    ("powered descent initiation", "0:00", 5560, -4, 48814),
    ("landing radar altitude update", "4:18", 3065, -89, 39201),
    ("throttle recovery", "6:24", 1456, -106, 24639),
    ("landing radar velocity update", "6:42", 1315, -127, 22644),
    ("high gate", "8:26", 506, -145, 7515),
    ("low gate", "10:06", 55, -16, 512),
    ("touchdown", "11:54", -15, -3, 12),
]
PDI_GET = "102:33:05"


def premission_t(time_from_ignition: str) -> float:
    minutes, seconds = time_from_ignition.split(":")
    return t_of(PDI_GET) + 60.0 * float(minutes) + float(seconds)


def callouts_si():
    """Callouts as dicts in SI units with simulation time."""
    rows = []
    for get, altitude, rate, forward in CALLOUTS:
        rows.append({
            "get": get,
            "t_s": t_of(get),
            "altitude_m": None if altitude is None else altitude * FT,
            "descent_rate_mps": None if rate is None else rate * FT,
            "forward_speed_mps": None if forward is None else forward * FT,
            "forward_role": None if forward is None
            else ("input" if get in FORWARD_INPUTS else "held-out"),
        })  # fmt: skip
    return rows
