"""post_run hook: copy the sim's result into results.csv, one row per planned run.

The verdict is the sim's own `soft_landing` flag, which is upstream's criterion
unchanged: landed, vertical speed <= 3 m/s, horizontal speed <= 1 m/s, tilt within
about 20 degrees, propellant left. A run that produced no result is recorded as
invalid; it is never dropped and never counted as a pass.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

FIELDS = {
    # results.csv column: (result.json key, value when missing)
    "touchdown_speed_mps": ("touchdown_speed", math.inf),
    "horizontal_speed_mps": ("horizontal_speed", math.inf),
    "fuel_remaining_kg": ("fuel_remaining", 0.0),
    "rcs_fuel_remaining_kg": ("rcs_fuel_remaining", 0.0),
    "traj_rmse_m": ("traj_rmse", math.inf),
    "pitch_rmse_deg": ("pitch_rmse", math.inf),
    "downrange_miss_m": ("downrange_miss", math.inf),
    "upright_dot": ("upright_dot", 0.0),
    "t_touchdown_s": ("t_touchdown", -1.0),
    "td_x_m": ("td_x", math.inf),
    "td_y_m": ("td_y", math.inf),
    "t_throttle_down_s": ("t_throttle_down", -1.0),
    "prop_used_kg": ("prop_used", math.inf),
    "udp_exchanges": ("udp_exchanges", -1.0),
    "udp_timeouts": ("udp_timeouts", -1.0),
    "post_step_calls": ("post_step_calls", -1.0),
    "tick_stride": ("tick_stride", -1.0),
    # The altimeter error the sim applied (0.0 unless the plan asks for one). A result
    # without the field reads as infinite, so it can never pass for a planned value.
    "altimeter_bias_m": ("altimeter_bias", math.inf),
}


def _number(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def post_run(ctx):
    try:
        result = json.loads((Path(ctx.run_dir) / "result.json").read_text())
    except (OSError, ValueError):
        result = {}

    passed = bool(result.get("soft_landing", False))
    row = {
        "landed": bool(result.get("landed", False)),
        "soft_landing": passed,
        "valid": bool(result),
        "pass": passed,
    }
    for column, (key, default) in FIELDS.items():
        row[column] = _number(result.get(key), default)
    return row
