"""The committed plans are the ones their seeds give, and the corner plan is what it says."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))

import make_plans  # noqa: E402

from mccert import binomial, plans  # noqa: E402


@pytest.mark.parametrize("name", sorted(make_plans.REGISTRY))
def test_every_committed_plan_regenerates_from_its_seed(name, tmp_path):
    committed = ROOT / "campaigns" / name / "plan.csv"
    assert committed.exists(), f"campaigns/{name}/plan.csv is missing"
    assert make_plans.build(name, tmp_path / "plan.csv") == plans.sha256(committed)


def test_paired_arms_fly_the_same_draws():
    arms = [plans.read_plan(ROOT / "campaigns" / name / "plan.csv") for name in ("ab_stock", "ab_calibrated", "ab_detuned", "ab_damped")]
    population = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    for other in arms[1:]:
        assert len(other) == len(arms[0])
        for a, b in zip(arms[0], other):
            assert a["seed"] == b["seed"]
            assert all(a[f"param.{name}"] == b[f"param.{name}"] for name in population)


def test_the_corner_plan_holds_the_named_corners_and_a_full_factorial():
    rows = plans.read_plan(ROOT / "campaigns" / "corners" / "plan.csv")
    ranges = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    entry = make_plans.REGISTRY["corners"]
    labels = [row["meta.corner"] for row in rows]
    assert labels[:4] == ["fast", "fast_mirror", "dry", "dry_mirror"]
    assert len(rows) == 4 + 2 ** len(entry["factorial"]) and len(set(labels)) == len(rows)
    for row in rows[:4]:  # the named corners sit at an end of every input
        assert all(float(row[f"param.{name}"]) in ranges[name] for name in ranges)
    for row, mirror in ((rows[0], rows[1]), (rows[2], rows[3])):  # and their mirrors at the other end
        assert all(float(row[f"param.{name}"]) != float(mirror[f"param.{name}"]) for name in ranges)
    for row in rows[4:]:  # the factorial: six inputs at an end, seven at mid-range
        at_end = [name for name in ranges if float(row[f"param.{name}"]) in ranges[name]]
        assert sorted(at_end) == sorted(entry["factorial"])
        assert all(float(row[f"param.{name}"]) == 0.5 * sum(ranges[name]) for name in ranges if name not in at_end)


@pytest.mark.parametrize("level", [0.5, 0.9, 0.99])
def test_tolerated_failure_steps_match_the_exact_test(level):
    import figure_data

    runs, alpha = 400, 0.05
    steps = figure_data.tolerated_steps(level, alpha, runs)
    brute = []
    for failures in range(len(steps)):
        brute.append(next(n for n in range(failures + 1, runs + 1) if binomial.certifies(failures, n, level, alpha)))
    assert steps == brute
    # one more failure than the last step tolerates is never certified within the horizon
    assert not any(binomial.certifies(len(steps), n, level, alpha) for n in range(len(steps) + 1, runs + 1))


def _draw(row, names):
    return tuple(row[f"param.{name}"] for name in names)


@pytest.mark.parametrize("name", ["altimeter", "altimeter_damped"])
def test_the_altimeter_plans_fly_the_replay_descents_at_every_level(name):
    population = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    replay = plans.read_plan(ROOT / "campaigns" / "replay" / "plan.csv")
    rows = plans.read_plan(ROOT / "campaigns" / name / "plan.csv")
    entry = make_plans.REGISTRY[name]
    design = plans.load_design(ROOT / "campaigns" / "designs.toml", entry["design"])
    assert len(rows) == len(entry["levels"]) * len(replay)
    for index, row in enumerate(rows):
        level, flight = divmod(index, len(replay))
        assert _draw(row, population) == _draw(replay[flight], population)
        assert float(row["meta.altimeter_bias_m"]) == entry["levels"][level]
        assert (int(row["meta.level"]), int(row["meta.flight"])) == (level, flight)
        assert all(float(row[f"param.{gain}"]) == value for gain, value in design.items())
    assert 0.0 in entry["levels"]  # the error-free level is the replay plan itself


def test_the_24hz_sweep_flies_rows_of_the_gain_sweep():
    sweep = {
        (row["param.attitude_gain"], row["meta.flight"]): row
        for row in plans.read_plan(ROOT / "campaigns" / "cliff" / "plan.csv")
    }
    rows = plans.read_plan(ROOT / "campaigns" / "cliff_24hz" / "plan.csv")
    assert len(rows) == 4 * 20
    for row in rows:
        twin = sweep[(row["param.attitude_gain"], row["meta.flight"])]
        assert all(row[column] == twin[column] for column in row if column.startswith("param."))


def test_a_drawn_input_leaves_the_box_draws_as_the_seed_gives_them():
    import numpy as np

    entry = make_plans.REGISTRY["fourteenth"]
    population = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    design = plans.load_design(ROOT / "campaigns" / "designs.toml", entry["design"])
    rows = plans.read_plan(ROOT / "campaigns" / "fourteenth" / "plan.csv")
    rng = np.random.default_rng(entry["seed"])
    box = plans.iid(population, entry["n"], rng)  # the 13 dispersions first, as in every other plan
    error = rng.normal(0.0, entry["also"]["altimeter_bias_m"]["normal_sd"], size=entry["n"])
    assert len(rows) == entry["n"]
    for row, draw, value in zip(rows, box, error):
        assert tuple(float(text) for text in _draw(row, population)) == tuple(draw[name] for name in population)
        assert float(row["meta.altimeter_bias_m"]) == value
        assert all(float(row[f"param.{gain}"]) == setting for gain, setting in design.items())
    drawn = np.array([float(row["meta.altimeter_bias_m"]) for row in rows])
    assert abs(drawn.mean()) < 0.1 and 0.45 < drawn.std(ddof=1) < 0.55
