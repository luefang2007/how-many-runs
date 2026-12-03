"""Plans: one row per run, written and hashed before anything executes.

A plan is the record of what was sampled. The generators take a population (the
dispersed variables and their ranges), a design (the fixed flight-software settings)
and a seed, and return rows in the format `elodin monte-carlo run --plan` reads:
`run_id, seed, param.<name>..., meta.<name>...`.

Sampling schemes
    iid      independent uniform draws. Each run is a fresh draw from Q, so the
             pass/fail outcomes are independent Bernoulli trials.
    lhs      a randomised Latin hypercube. Each variable is stratified, so the runs
             of one hypercube are dependent; separate hypercubes are independent.
    nested   m outer draws (for example vehicles), r inner draws (flights) each.
             The outer draw is shared within a cluster, so rows are not independent.
"""

from __future__ import annotations

import csv
import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Ranges = dict[str, tuple[float, float]]


@dataclass(frozen=True)
class Population:
    """Independent uniform ranges, grouped by the level at which they are drawn."""

    levels: dict[str, Ranges]

    def variables(self, *levels: str) -> Ranges:
        chosen = levels or tuple(self.levels)
        merged: Ranges = {}
        for level in chosen:
            merged.update(self.levels[level])
        return merged


def load_population(path: str | Path) -> Population:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    levels = {
        level: {name: (float(lo), float(hi)) for name, (lo, hi) in table.items()}
        for level, table in raw.items()
    }
    for level, table in levels.items():
        for name, (lo, hi) in table.items():
            if not lo < hi:
                raise ValueError(f"{level}.{name}: empty range [{lo}, {hi}]")
    return Population(levels)


def load_design(path: str | Path, name: str) -> dict[str, float]:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if name not in raw:
        raise KeyError(f"design {name!r} not in {path}; have {sorted(raw)}")
    return {key: float(value) for key, value in raw[name].items()}


def _scale(unit: np.ndarray, ranges: Ranges) -> list[dict[str, float]]:
    names = list(ranges)
    lo = np.array([ranges[name][0] for name in names])
    hi = np.array([ranges[name][1] for name in names])
    values = lo + unit * (hi - lo)
    return [dict(zip(names, map(float, row))) for row in values]


def iid(ranges: Ranges, n: int, rng: np.random.Generator) -> list[dict[str, float]]:
    """n independent draws; variables in declared order, one row of uniforms per run."""
    return _scale(rng.random((n, len(ranges))), ranges)


def lhs(ranges: Ranges, n: int, rng: np.random.Generator) -> list[dict[str, float]]:
    """One randomised Latin hypercube of n runs (jittered within strata)."""
    unit = np.empty((n, len(ranges)))
    for j in range(len(ranges)):
        unit[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return _scale(unit, ranges)


def nested(
    outer: Ranges, inner: Ranges, m: int, r: int, rng: np.random.Generator
) -> tuple[list[dict[str, float]], list[int]]:
    """m outer draws, each shared by r independent inner draws.

    Returns (draws, cluster_ids), cluster by cluster.
    """
    draws: list[dict[str, float]] = []
    clusters: list[int] = []
    for cluster, shared in enumerate(iid(outer, m, rng)):
        for flight in iid(inner, r, rng):
            draws.append({**shared, **flight})
            clusters.append(cluster)
    return draws, clusters


def write_plan(
    path: str | Path,
    draws: list[dict[str, float]],
    design: dict[str, float] | list[dict[str, float]],
    meta: list[dict[str, object]] | None = None,
) -> str:
    """Write a plan CSV and return its SHA-256.

    Every row carries the dispersed draw and the design it is flown with, so a run is
    fully described by its row. `design` is one dict for the whole plan, or one per
    row. Floats are written with `repr`, which round-trips exactly.
    """
    if not draws:
        raise ValueError("empty plan")
    designs = [design] * len(draws) if isinstance(design, dict) else list(design)
    if len(designs) != len(draws):
        raise ValueError("need one design, or one per row")
    overlap = set(draws[0]) & set(designs[0])
    if overlap:
        raise ValueError(f"variables both dispersed and fixed: {sorted(overlap)}")
    params = sorted(set(draws[0]) | set(designs[0]))
    meta = meta or [{} for _ in draws]
    meta_keys = sorted({key for row in meta for key in row})
    header = (
        ["run_id", "seed"]
        + [f"param.{name}" for name in params]
        + [f"meta.{key}" for key in meta_keys]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        rows = zip(draws, designs, meta, strict=True)
        for index, (draw, fixed, extra) in enumerate(rows):
            values = {**fixed, **draw}
            if set(values) != set(params):
                raise ValueError(f"row {index}: variables differ from the first row")
            writer.writerow(
                [f"run_{index:07d}", index + 1]
                + [repr(values[name]) for name in params]
                + [extra.get(key, "") for key in meta_keys]
            )
    return sha256(path)


def read_plan(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
