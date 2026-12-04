"""Generate every campaign plan in this repository from its declared seed.

    python scripts/make_plans.py            # write any plan that is missing
    python scripts/make_plans.py --check    # verify the committed plans regenerate

Seeds are fixed here, before the campaigns run. A plan that already exists is never
overwritten: redrawing a sample after seeing its results is the habit this project
is written against.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mccert import plans  # noqa: E402

CAMPAIGNS = ROOT / "campaigns"
GAINS = ("attitude_gain", "horizontal_gain", "track_gain", "vertical_gain")

REGISTRY: dict[str, dict] = {
    # Replay audit: one small sample, executed several times at different loads.
    "replay": {"scheme": "iid", "seed": 2026120201, "design": "stock", "n": 48},
    # Development sample: for looking at failures and choosing what to try next.
    # Nothing certified in this repository is computed from it.
    "dev": {"scheme": "iid", "seed": 2026120202, "design": "stock", "n": 400},
    # The confirmatory campaign for the default design. Declared before it ran:
    # the primary analysis is the exact fixed-n lower bound on all 3,400 rows at 95%
    # confidence, read against the ladder 95%, 99%, 99.73% (Apollo's 3-sigma planning
    # criterion) and 99.865% (one-sided 3 sigma). The size is what the anytime-valid
    # test needs to reach the top rung on a clean record (about 3,340 runs), so the
    # secondary analysis is that test replayed in plan order.
    "certify": {"scheme": "iid", "seed": 2026120203, "design": "stock", "n": 3400},
    # What the stock campaign's rate is made of: its own 30 sampled gain sets, each
    # flown on 10 fresh dispersed descents.
    "gainbox": {"scheme": "gain_sets", "seed": 2026120204, "source": "stock", "r": 10},
    # One gain at a time: 16 attitude gains, each flown on the same 20 descents.
    "cliff": {
        "scheme": "crossed",
        "seed": 2026120205,
        "design": "stock",
        "n": 20,
        "variable": "attitude_gain",
        "levels": [round(0.030 + 0.001 * step, 3) for step in range(16)],
    },
    # Paired comparison on common random numbers: three designs, the same 299 draws.
    "ab_stock": {"scheme": "iid", "seed": 2026120206, "design": "stock", "n": 299},
    "ab_calibrated": {"scheme": "iid", "seed": 2026120206, "design": "calibrated", "n": 299},
    "ab_detuned": {"scheme": "iid", "seed": 2026120206, "design": "detuned", "n": 299},
    # Declared after the first eight campaigns had run and been read; none of the
    # four below is used for the landing-rate claim.
    #
    # A fourth arm on the same 299 draws: the attitude gain raised to 0.050, after the
    # stock and gain-sweep records showed touchdown horizontal speed falling with it.
    "ab_damped": {"scheme": "iid", "seed": 2026120206, "design": "damped", "n": 299},
    # Eight fresh 30-run Latin hypercubes over upstream's 17 sampled variables, gains
    # included. Prediction written before the run: a hypercube puts exactly 7 of its
    # 30 runs below attitude_gain 0.037, so each should show 7 failures give or take
    # one, where independent sampling at the same rate would vary by 2.3.
    "hypercubes": {"scheme": "lhs_replicates", "seed": 2026120208, "spec": "stock", "m": 8, "n": 30},
    # Sequential gate: one plan per design, consumed in order until the claim in
    # campaigns/gate/claim.toml is decided (scripts/run_sequential.py).
    "gate": {"scheme": "iid", "seed": 2026120207, "design": "stock", "n": 1200},
    "gate_detuned": {"scheme": "iid", "seed": 2026120207, "design": "detuned", "n": 1200},
    # The corners of the dispersion box, at the default gains. Not a sample from Q and
    # not used for any rate: random draws almost never come near a corner of a
    # 13-dimensional box, so this asks directly whether the box contains a failure.
    # Declared after the development sample (results/dev) showed touchdown horizontal
    # speed and propellant remaining to be close to linear in the 13 inputs. "fast"
    # puts every input at the end a linear fit to that sample says raises touchdown
    # horizontal speed, "dry" at the end that lowers propellant remaining; each is
    # flown with its mirror image. The factorial is every corner of the six inputs
    # with the largest fitted effect on touchdown horizontal speed, the other seven
    # at mid-range. analysis/compute.py refits and checks the ends chosen here.
    "corners": {
        "scheme": "corners",
        "design": "stock",
        "factorial": [
            "init_downrange_offset_m", "init_downrange_speed_mps", "thrust_scale",
            "propellant_kg", "throttle_response_hz", "dry_mass_kg",
        ],
        "corners": {
            "fast": {
                "init_downrange_offset_m": "lo", "init_downrange_speed_mps": "lo",
                "thrust_scale": "hi", "propellant_kg": "lo", "throttle_response_hz": "hi",
                "dry_mass_kg": "lo", "init_altitude_m": "hi", "init_vertical_speed_mps": "hi",
                "rcs_propellant_kg": "lo", "isp_s": "hi", "init_pitch_deg": "lo",
                "gravity_scale": "hi", "init_crossrange_speed_mps": "lo",
            },
            "dry": {
                "propellant_kg": "lo", "dry_mass_kg": "hi", "init_downrange_speed_mps": "hi",
                "isp_s": "lo", "rcs_propellant_kg": "hi", "init_vertical_speed_mps": "lo",
                "gravity_scale": "hi", "thrust_scale": "lo", "init_altitude_m": "hi",
                "init_crossrange_speed_mps": "hi", "init_pitch_deg": "lo",
                "throttle_response_hz": "hi", "init_downrange_offset_m": "lo",
            },
        },
    },  # fmt: skip
    # Declared after every campaign above had run and been read, and after an outside
    # review of the results asked for two statements to be flown instead of argued.
    # Neither is used for the landing-rate claim. The predictions were written to
    # campaigns/<name>/prediction.json before the runs (scripts/predict.py).
    #
    # An error in the altitude the flight software is told, constant through the
    # descent (told minus true, metres), on the 48 descents of the replay plan: same
    # seed, so the same draws, and results/terminal holds their traces without an
    # error. The dispersion box has no such variable: the altimeter is perfect.
    "altimeter": {
        "scheme": "crossed", "seed": 2026120201, "design": "stock", "n": 48,
        "variable": "altimeter_bias_m", "carried_in": "meta",
        "levels": [-8.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0,
                   0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0],
    },  # fmt: skip
    # The same, for the design with the attitude gain raised to 0.050.
    "altimeter_damped": {
        "scheme": "crossed", "seed": 2026120201, "design": "damped", "n": 48,
        "variable": "altimeter_bias_m", "carried_in": "meta",
        "levels": [-6.0, -4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0],
    },  # fmt: skip
    # The edge of the attitude-gain sweep at the documented guidance rate: four of the
    # sweep's levels on its own 20 descents (same seed), flown with
    # campaigns/campaign_24hz.toml.
    "cliff_24hz": {
        "scheme": "crossed", "seed": 2026120205, "design": "stock", "n": 20,
        "variable": "attitude_gain", "levels": [0.036, 0.037, 0.038, 0.039],
    },  # fmt: skip
    # Declared last, after the two altimeter sweeps above had been flown and read and
    # after a second outside review. The certification population with one input
    # added: 600 independent draws of the 13 dispersions, each with an altimeter error
    # drawn from a normal distribution with mean 0 and standard deviation 0.5 m. The
    # standard deviation is an assumption, chosen so that the forecast written to
    # campaigns/fourteenth/prediction.json could be tested with 600 flights. It is not
    # a property of any sensor. Read like the certification campaign: the exact bounds
    # on all 600 rows at 95% confidence, and the anytime-valid test in plan order.
    "fourteenth": {
        "scheme": "iid", "seed": 2026120209, "design": "stock", "n": 600,
        "also": {"altimeter_bias_m": {"normal_sd": 0.5}},
    },  # fmt: skip
    # Declared on 3 December 2026, after the campaigns above, to ground the altimeter
    # error in Apollo 11's own landing-radar record (analysis/landing_radar.py). Both fly
    # the 48 descents of the replay plan (same seed, same draws), so results/terminal
    # holds their traces without an error, and both start at P66 (t = 329 s).
    #
    # The record's own errors, replayed: the radar's readings minus the closest
    # descent that never climbs, as the radar gave them and as the flight program's
    # weighting carried them (apollo/data/altimeter_apollo11_*.csv).
    "radar_replay": {
        "scheme": "crossed", "seed": 2026120201, "design": "stock", "n": 48,
        "variable": "altimeter_profile", "carried_in": "meta",
        "levels": ["altimeter_apollo11_radar", "altimeter_apollo11_computer"],
    },  # fmt: skip
    # A radar that meets its specification reading by reading: every 2 s from P66 on, a
    # fresh normal error with the specified standard deviation at the true altitude.
    # The other extreme from fourteenth's constant error. Four noise draws per descent;
    # the noise seeds are drawn after the descents, so the descents are the replay's.
    "spec_noise": {
        "scheme": "noise", "seed": 2026120201, "design": "stock", "n": 48, "draws": 4,
        "fixed": {"altimeter_noise_from_s": 329.0, "altimeter_noise_every_s": 2.0},
    },  # fmt: skip
    # Declared later the same day, after radar_replay and spec_noise had been flown:
    # the largest altitude error Apollo 11 flew with. At lock-on the flight program's
    # altitude was 2,200 ft too high; the radar removed it from 102:38:45 on. Flown as
    # it happened, and as late as the mission rules allowed (updates begun at 10,000 ft).
    "lockon_replay": {
        "scheme": "crossed", "seed": 2026120201, "design": "stock", "n": 48,
        "variable": "altimeter_profile", "carried_in": "meta",
        "levels": ["altimeter_apollo11_lockon", "altimeter_apollo11_lockon_late"],
    },  # fmt: skip
    # Declared on 3 December 2026, after the campaigns above had been flown and read and
    # after two outside reviews asked whether spec_noise's 0 of 192 and fourteenth's 65
    # of 600 differ because of how long the error lasts or because the two campaigns
    # differ in other ways (descents, size of the error, when it starts). One law for
    # the error: normal with a standard deviation of 0.5 m, a new reading every 2 s from
    # the start, on the 48 descents of the replay plan, 4 draws each. Only how long a
    # reading's error lasts changes: each draw is a first-order Gauss-Markov process with
    # correlation time 0 (new at every reading), 6, 20 or 60 s, or infinite (one constant
    # for the whole descent, fourteenth's law). A descent's four noise sequences are the
    # same at every level and come from a seed of their own.
    "persistence": {
        "scheme": "noise", "seed": 2026120201, "noise_seed": 2026120301, "design": "stock",
        "n": 48, "draws": 4, "variable": "altimeter_noise_tau_s",
        "levels": [0.0, 6.0, 20.0, 60.0, float("inf")],
        "fixed": {"altimeter_noise_from_s": 0.0, "altimeter_noise_every_s": 2.0, "altimeter_noise_sd_m": 0.5},
    },  # fmt: skip
}


def build(name: str, target: Path) -> str:
    entry = REGISTRY[name]
    population = plans.load_population(CAMPAIGNS / "population.toml")
    rng = np.random.default_rng(entry["seed"]) if "seed" in entry else None
    meta = None
    if entry["scheme"] == "iid":
        design = plans.load_design(CAMPAIGNS / "designs.toml", entry["design"])
        draws = plans.iid(population.variables(), entry["n"], rng)
        if "also" in entry:
            # Inputs the population file does not have, carried in the plan's meta
            # columns (apollo/main.py reads them). They are drawn after the box, so the
            # box's draws are the ones the seed gives without them.
            meta = [{} for _ in draws]
            for variable, law in entry["also"].items():
                for row, value in zip(meta, rng.normal(0.0, law["normal_sd"], size=entry["n"])):
                    row[variable] = repr(float(value))
    elif entry["scheme"] == "gain_sets":
        # Outer level: the gain sets upstream's own sampler drew (campaigns/stock).
        # Inner level: fresh independent draws from Q for every flight.
        source = plans.read_plan(CAMPAIGNS / entry["source"] / "plan.csv")
        draws = plans.iid(population.variables(), len(source) * entry["r"], rng)
        design, meta = [], []
        for index, row in enumerate(source):
            gains = {gain: float(row[f"param.{gain}"]) for gain in GAINS}
            design += [gains] * entry["r"]
            meta += [{"gain_set": index}] * entry["r"]
    elif entry["scheme"] == "crossed":
        base = plans.load_design(CAMPAIGNS / "designs.toml", entry["design"])
        flights = plans.iid(population.variables(), entry["n"], rng)
        draws, design, meta = [], [], []
        # A level is a sim parameter, or (carried_in = "meta") a setting of the harness
        # that apollo/main.py reads from the plan row: the flight software design and
        # the sampled descent are then the same at every level.
        in_meta = entry.get("carried_in") == "meta"
        for level_index, level in enumerate(entry["levels"]):
            for flight_index, flight in enumerate(flights):
                draws.append(flight)
                design.append(dict(base) if in_meta else {**base, entry["variable"]: float(level)})
                row = {"level": level_index, "flight": flight_index}
                if in_meta:
                    row[entry["variable"]] = level if isinstance(level, str) else repr(float(level))
                meta.append(row)
    elif entry["scheme"] == "noise":
        # The crossed scheme's descents, each flown `draws` times with its own seed for
        # the harness's noise (apollo/main.py). The seeds come after the descents in the
        # same stream, or from `noise_seed`. With `levels`, every level flies the same
        # descents with the same seeds, and only the named setting changes.
        base = plans.load_design(CAMPAIGNS / "designs.toml", entry["design"])
        flights = plans.iid(population.variables(), entry["n"], rng)
        seeder = np.random.default_rng(entry["noise_seed"]) if "noise_seed" in entry else rng
        seeds = seeder.integers(1, 2**31 - 1, size=(entry["draws"], entry["n"]))
        draws, design, meta = [], [], []
        for level_index, level in enumerate(entry.get("levels", [None])):
            for draw_index in range(entry["draws"]):
                for flight_index, flight in enumerate(flights):
                    draws.append(flight)
                    design.append(dict(base))
                    row = {"draw": draw_index, "flight": flight_index,
                           "altimeter_noise_seed": str(int(seeds[draw_index, flight_index]))}
                    if level is not None:
                        row.update({"level": level_index, entry["variable"]: repr(float(level))})
                    row.update({name: repr(float(value)) for name, value in entry["fixed"].items()})
                    meta.append(row)  # fmt: skip
    elif entry["scheme"] == "lhs_replicates":
        # Independent hypercubes over the ranges of upstream's spec; nothing is fixed.
        spec = tomllib.loads((CAMPAIGNS / entry["spec"] / "spec.toml").read_text(encoding="utf-8"))
        ranges = {
            name: (float(variable["min"]), float(variable["max"]))
            for name, variable in spec["monte_carlo"]["variables"].items()
        }
        draws, meta, design = [], [], {}
        for cube in range(entry["m"]):
            draws += plans.lhs(ranges, entry["n"], rng)
            meta += [{"hypercube": cube}] * entry["n"]
    elif entry["scheme"] == "corners":
        design = plans.load_design(CAMPAIGNS / "designs.toml", entry["design"])
        ranges = population.variables()
        middle = {name: 0.5 * (lo + hi) for name, (lo, hi) in ranges.items()}
        draws, meta = [], []
        for label, ends in entry["corners"].items():
            if set(ends) != set(ranges):
                raise ValueError(f"corner {label!r} must name every dispersed variable")
            corner = {name: ranges[name][0 if ends[name] == "lo" else 1] for name in ranges}
            mirror = {name: ranges[name][1 if ends[name] == "lo" else 0] for name in ranges}
            draws += [corner, mirror]
            meta += [{"corner": label}, {"corner": f"{label}_mirror"}]
        factors = entry["factorial"]
        for code in range(2 ** len(factors)):
            draw = dict(middle)
            for bit, name in enumerate(factors):
                draw[name] = ranges[name][(code >> bit) & 1]
            draws.append(draw)
            meta.append({"corner": f"factorial_{code:0{len(factors)}b}"})
    else:
        raise ValueError(entry["scheme"])
    return plans.write_plan(target, draws, design, meta)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="plans to build (default: all)")
    parser.add_argument("--check", action="store_true", help="verify, do not write")
    args = parser.parse_args()
    status = 0
    for name in args.names or list(REGISTRY):
        target = CAMPAIGNS / name / "plan.csv"
        if args.check:
            with tempfile.TemporaryDirectory() as scratch:
                fresh = build(name, Path(scratch) / "plan.csv")
            same = target.exists() and plans.sha256(target) == fresh
            print(f"{'ok  ' if same else 'DIFF'} {name:14s} {fresh[:16]}")
            status |= 0 if same else 1
        elif target.exists():
            print(f"keep {name:14s} {plans.sha256(target)[:16]}  (exists, not redrawn)")
        else:
            digest = build(name, target)
            print(f"new  {name:14s} {digest[:16]}  {target.relative_to(ROOT)}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
