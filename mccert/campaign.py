"""Read a campaign record and account for every planned run.

A record is a directory holding the plan that was fixed before the campaign
(plan.csv) and what `elodin monte-carlo run` wrote (results.csv). The plan is the
denominator. Every planned row ends in exactly one of three states:

    pass          a valid run that met the pass criterion
    fail          a valid run that did not
    unaccounted   no row, a row the runner or the scorer marked invalid, or a run in
                  which the test rig itself misbehaved (here: a guidance exchange that
                  timed out, after which the sim silently reuses a stale command, or a
                  run that never exchanged with its flight software at all and flew
                  with no guidance)

An unaccounted run is never dropped. For a lower bound on the pass rate it counts as
a failure; for a refutation it counts as a pass. Re-running the same plan row and
replacing an unaccounted outcome with a valid one is legitimate, because the row's
inputs were fixed before anyone saw an outcome; replacing a valid failure is not.

Re-flights live beside the record they repair, in <record>/repairs/<name>/ (a plan.csv
holding the re-flown rows and the results.csv they produced). `load` applies them with
`repair`, which checks that each re-flown row has the seed and the sampled values of
the row it replaces, and logs every one in `Campaign.repairs`. The record's own files
are never rewritten, so the campaign as first run can always be read back
(`load(directory, repairs=False)`).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PASS, FAIL, UNACCOUNTED = "pass", "fail", "unaccounted"

# results.csv columns that are bookkeeping rather than metrics
_BOOKKEEPING = {
    "run_id", "status", "passed", "valid", "degraded", "scored_pass", "scored_valid",
    "failure_reason", "behind_deadline_frac", "real_time_factor", "drift_resets",
    "worker_id", "wall_ms", "db_path", "result_json", "landed", "soft_landing",
}  # fmt: skip

#: A run is unaccounted if any of these columns is present and not zero.
RIG_FAULT_COLUMNS = ("udp_timeouts",)
#: ... or if any of these is present and zero. A sim that cannot open its guidance
#: socket logs the error, flies on with no flight software, and is scored like any
#: other flight; its count of exchanges is the only trace in the result row.
RIG_LIVENESS_COLUMNS = ("udp_exchanges",)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _true(text: str | None) -> bool:
    return str(text).strip().lower() == "true"


def _number(text: str | None) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


@dataclass
class Campaign:
    directory: Path | None
    run_ids: list[str]  # plan order
    seeds: list[int]
    params: dict[str, np.ndarray]
    meta: dict[str, list[str]]
    state: list[str]  # PASS / FAIL / UNACCOUNTED, plan order
    reason: list[str]  # why a run is unaccounted, else ""
    metrics: dict[str, np.ndarray]  # NaN where there is no valid run
    plan_sha256: str = ""
    results_sha256: str = ""
    extra_rows: list[str] = field(default_factory=list)  # run ids not in the plan
    repairs: list[dict] = field(default_factory=list)  # one entry per re-flown row, used or not

    @property
    def planned(self) -> int:
        return len(self.run_ids)

    def count(self, state: str) -> int:
        return sum(s == state for s in self.state)

    @property
    def passes(self) -> int:
        return self.count(PASS)

    @property
    def failures(self) -> int:
        return self.count(FAIL)

    @property
    def unaccounted(self) -> int:
        return self.count(UNACCOUNTED)

    @property
    def complete(self) -> bool:
        return self.unaccounted == 0 and not self.extra_rows

    def outcomes(self, unaccounted_as: bool = False) -> np.ndarray:
        """Pass/fail in plan order. Unaccounted runs count as failures by default."""
        return np.array(
            [s == PASS or (s == UNACCOUNTED and unaccounted_as) for s in self.state],
            dtype=bool,
        )

    def valid(self) -> np.ndarray:
        return np.array([s != UNACCOUNTED for s in self.state], dtype=bool)

    def head(self, n: int) -> "Campaign":
        """The first n planned rows: the record as it stood after n runs."""
        return Campaign(
            self.directory, self.run_ids[:n], self.seeds[:n],
            {k: v[:n] for k, v in self.params.items()},
            {k: v[:n] for k, v in self.meta.items()},
            self.state[:n], self.reason[:n],
            {k: v[:n] for k, v in self.metrics.items()},
            self.plan_sha256, self.results_sha256, list(self.extra_rows),
            [entry for entry in self.repairs if entry["plan_row"] <= n],
        )  # fmt: skip


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def classify(row: dict[str, str] | None) -> tuple[str, str]:
    """State and reason for one results.csv row (None when the row is absent)."""
    if row is None:
        return UNACCOUNTED, "no result row"
    if row.get("status", "") != "ok":
        return UNACCOUNTED, f"runner status {row.get('status', '')!r}"
    if not _true(row.get("valid")) or not _true(row.get("scored_valid", "true")):
        return UNACCOUNTED, "marked invalid"
    for column in RIG_FAULT_COLUMNS:
        if column in row and _number(row[column]) != 0.0:
            return UNACCOUNTED, f"{column} = {row[column]}"
    for column in RIG_LIVENESS_COLUMNS:
        if column in row and _number(row[column]) == 0.0:
            return UNACCOUNTED, f"{column} = {row[column]}"
    return (PASS, "") if _true(row.get("passed")) else (FAIL, "")


def repair(record: Campaign, reflown: Campaign, source: str = "") -> Campaign:
    """A copy of `record` in which unaccounted rows are replaced by valid re-flights.

    A row is replaced only if it is unaccounted in `record`, appears in `reflown` with
    the same seed and the same sampled values, and has a valid result there. A valid
    result is never replaced, pass or fail, and a re-flight that is itself unaccounted
    changes nothing. Every row of `reflown` is logged in `repairs`, used or not.
    """
    index = {run_id: i for i, run_id in enumerate(record.run_ids)}
    state, reason = list(record.state), list(record.reason)
    metrics = {name: values.copy() for name, values in record.metrics.items()}
    log = list(record.repairs)
    for j, run_id in enumerate(reflown.run_ids):
        entry = {"run_id": run_id, "source": source, "results_sha256": reflown.results_sha256,
                 "plan_row": 0, "was": None, "now": reflown.state[j], "used": False, "note": ""}  # fmt: skip
        log.append(entry)
        if run_id not in index:
            entry["note"] = "not a row of this plan"
            continue
        i = index[run_id]
        entry.update(plan_row=i + 1, was=reason[i] if state[i] == UNACCOUNTED else state[i])
        same_inputs = (
            record.seeds[i] == reflown.seeds[j]
            and set(record.params) == set(reflown.params)
            and all(record.params[name][i] == reflown.params[name][j] for name in record.params)
            # meta columns can carry a setting that changes the flight (an altimeter error)
            and all(reflown.meta.get(name, [None] * (j + 1))[j] == values[i] for name, values in record.meta.items())
        )  # fmt: skip
        if state[i] != UNACCOUNTED:
            entry["note"] = "the row already has a valid result, which stands"
        elif not same_inputs:
            entry["note"] = "the re-flight did not use this row's seed and sampled values"
        elif reflown.state[j] == UNACCOUNTED:
            entry["note"] = f"the re-flight is unaccounted too ({reflown.reason[j]})"
        else:
            state[i], reason[i], entry["used"] = reflown.state[j], "", True
            for name in metrics:
                metrics[name][i] = reflown.metrics[name][j] if name in reflown.metrics else np.nan
    return Campaign(
        record.directory, list(record.run_ids), list(record.seeds), record.params, record.meta,
        state, reason, metrics, record.plan_sha256, record.results_sha256, list(record.extra_rows), log,
    )  # fmt: skip


def load(directory: str | Path, plan: str | Path | None = None, repairs: bool = True) -> Campaign:
    """Join results.csv to plan.csv in plan order, then apply the record's re-flights.

    `plan` overrides the record's own copy, to check a record against the committed
    plan it claims to have run. `repairs=False` reads the campaign as first run.
    """
    directory = Path(directory)
    if repairs and (directory / "repairs").is_dir():
        record = load(directory, plan, repairs=False)
        for sub in sorted(p for p in (directory / "repairs").iterdir() if (p / "results.csv").exists()):
            record = repair(record, load(sub, repairs=False), source=f"repairs/{sub.name}")
        return record
    plan_path = Path(plan) if plan is not None else directory / "plan.csv"
    results_path = directory / "results.csv"
    planned = _read(plan_path)
    results = _read(results_path) if results_path.exists() else []

    by_id: dict[str, dict[str, str]] = {}
    duplicated: set[str] = set()
    for row in results:
        run_id = row.get("run_id", "")
        if run_id in by_id:
            duplicated.add(run_id)
        by_id[run_id] = row
    plan_ids = [row["run_id"] for row in planned]
    if len(set(plan_ids)) != len(plan_ids):
        raise ValueError(f"{plan_path}: duplicate run_id in the plan")

    metric_names = [c for c in (results[0] if results else {}) if c not in _BOOKKEEPING]
    state, reason = [], []
    metrics = {name: np.full(len(planned), np.nan) for name in metric_names}
    for i, run_id in enumerate(plan_ids):
        row = by_id.get(run_id)
        s, why = classify(row)
        if run_id in duplicated:
            s, why = UNACCOUNTED, "more than one result row"
        state.append(s)
        reason.append(why)
        if s != UNACCOUNTED:
            for name in metric_names:
                metrics[name][i] = _number(row.get(name))

    columns = list(planned[0]) if planned else []
    params = {
        c[len("param."):]: np.array([_number(r[c]) for r in planned])
        for c in columns if c.startswith("param.")
    }  # fmt: skip
    meta = {c[len("meta."):]: [r[c] for r in planned] for c in columns if c.startswith("meta.")}
    known = set(plan_ids)
    return Campaign(
        directory=directory,
        run_ids=plan_ids,
        seeds=[int(float(r.get("seed", "0") or 0)) for r in planned],
        params=params,
        meta=meta,
        state=state,
        reason=reason,
        metrics=metrics,
        plan_sha256=sha256(plan_path),
        results_sha256=sha256(results_path) if results_path.exists() else "",
        extra_rows=sorted(run_id for run_id in by_id if run_id not in known),
    )


def same_draws(a: Campaign, b: Campaign, ignore: tuple[str, ...] = ()) -> bool:
    """True when two campaigns flew the same sampled values, row for row.

    `ignore` names the parameters that are allowed to differ (the design under test).
    """
    if a.run_ids != b.run_ids or a.seeds != b.seeds:
        return False
    names = (set(a.params) | set(b.params)) - set(ignore)
    return all(
        name in a.params and name in b.params and np.array_equal(a.params[name], b.params[name])
        for name in names
    )
