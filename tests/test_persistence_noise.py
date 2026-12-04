"""The altimeter error that lasts (campaigns/persistence).

apollo/main.py applies it, scripts/predict.py forecast it and analysis/compute.py checks
the record against it, so the three must draw the same series."""

import __future__
import ast
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))

import compute  # noqa: E402
import predict  # noqa: E402

TAUS = [0.0, 6.0, 20.0, 60.0, math.inf]


def _main_noise():
    """`_altimeter_noise` and its plan-column names, lifted out of apollo/main.py, which
    needs elodin to import."""
    tree = ast.parse((ROOT / "apollo" / "main.py").read_text(encoding="utf-8"))
    keep = [node for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name == "_altimeter_noise")
            or (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id.startswith("ALTIMETER_NOISE") for t in node.targets))]  # fmt: skip
    module = ast.Module(body=keep, type_ignores=[])
    namespace = {"np": np, "math": math}
    exec(compile(module, "apollo/main.py", "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace["_altimeter_noise"]


@pytest.mark.parametrize("tau", TAUS)
def test_main_predict_and_compute_draw_the_same_error(tau):
    seed, every, sd = 1234567, 2.0, 0.5
    meta = {"altimeter_noise_seed": str(seed), "altimeter_noise_from_s": "0.0", "altimeter_noise_every_s": repr(every),
            "altimeter_noise_sd_m": repr(sd), "altimeter_noise_tau_s": repr(float(tau))}  # fmt: skip
    applied = _main_noise()(meta)
    assert applied["rho"] == (0.0 if tau == 0.0 else math.exp(-every / tau))
    checked = compute._markov_series(seed, every, tau)
    forecast = predict._noise(seed, 0.0, every, sd_m=sd, tau_s=tau)
    windows = np.arange(300)
    assert np.array_equal(applied["z"][windows], checked[windows])
    assert np.allclose([forecast(every * w + 0.5, 30.0) for w in windows], sd * checked[windows], rtol=0, atol=1e-12)


def test_no_persistence_is_fresh_noise_and_infinite_persistence_holds_one_draw():
    fresh = np.random.default_rng(42).standard_normal(4096)
    assert np.array_equal(compute._markov_series(42, 2.0, 0.0), fresh)
    held = compute._markov_series(42, 2.0, math.inf)
    assert np.all(held == fresh[0])


@pytest.mark.parametrize("tau", [6.0, 20.0, 60.0])
def test_each_draw_keeps_rho_of_the_last_and_the_size_stays(tau):
    """Undo the recursion and the plain normal draws come back, so every value is a unit
    normal: z[k] = rho z[k-1] + sqrt(1 - rho^2) w[k], with w the fresh draws."""
    rho = math.exp(-2.0 / tau)
    z = compute._markov_series(7, 2.0, tau)
    w = np.random.default_rng(7).standard_normal(4096)
    assert z[0] == w[0]
    assert np.allclose((z[1:] - rho * z[:-1]) / math.sqrt(1.0 - rho * rho), w[1:], rtol=0, atol=1e-9)


def test_every_level_flies_the_same_descents_with_the_same_noise():
    with (ROOT / "campaigns" / "persistence" / "plan.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 960
    noise, taus, descent = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in rows:
        unit = (row["meta.flight"], row["meta.draw"])
        noise[unit].add(row["meta.altimeter_noise_seed"])
        taus[unit].add(float(row["meta.altimeter_noise_tau_s"]))
        descent[row["meta.flight"]].add(tuple(sorted((k, v) for k, v in row.items() if k.startswith("param."))))
        assert float(row["meta.altimeter_noise_sd_m"]) == 0.5 and float(row["meta.altimeter_noise_every_s"]) == 2.0
        assert float(row["meta.altimeter_noise_from_s"]) == 0.0
    assert len(noise) == 48 * 4 and len(descent) == 48
    assert all(len(s) == 1 for s in noise.values())  # one noise seed per descent and draw, at every level
    assert all(t == set(TAUS) for t in taus.values())  # ... flown at each of the five correlation times
    assert all(len(p) == 1 for p in descent.values())  # and one set of dispersions per descent
