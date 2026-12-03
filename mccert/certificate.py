"""A campaign certificate: what a Monte Carlo record does and does not support.

The certificate is built from two things fixed before the campaign (the plan and the
claim) and one thing produced by it (the results). It answers four questions in order:

    1. Was every planned run accounted for?
    2. What pass rate does the record support, at the stated confidence?
    3. Which claims on the ladder are certified, refuted, or still open, and how many
       further clean runs would close the open ones?
    4. With what margin did the flights stay inside each limit?

Every number is a guaranteed bound under one assumption, which the claim file states:
the unit named there (a run, or a cluster of runs) was drawn independently from the
declared dispersion population, with the system under test held fixed.

Verdicts fail closed. A run with no valid result counts against certification and is
ignored by refutation, so neither conclusion can rest on a run nobody can vouch for.
"""

from __future__ import annotations

import json
import math
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from . import __version__, binomial, sequential
from .campaign import FAIL, PASS, UNACCOUNTED, Campaign
from .sequential import CERTIFIED, INCONCLUSIVE, REFUTED

SCHEMA = "mccert.certificate/1"
INVALID = "invalid record"
EXIT_CODES = {CERTIFIED: 0, REFUTED: 1, INCONCLUSIVE: 2, INVALID: 3}


@dataclass(frozen=True)
class Margin:
    metric: str
    limit: float
    side: str = "upper"  # "upper": must stay below the limit; "lower": must stay above


@dataclass(frozen=True)
class Claim:
    statement: str
    confidence: float = 0.95
    ladder: tuple[float, ...] = (0.95, 0.99, 0.9973, 0.99865)
    gate: float | None = None  # the claim the campaign must certify, if it is a gate
    unit: str = "run"  # "run", or the plan's meta column that names the cluster
    method: str = "fixed"  # "fixed": one look at the planned size; "sequential"
    batch: int = 1  # look spacing of the sequential method
    plan_sha256: str | None = None  # the committed plan this record must match
    margins: tuple[Margin, ...] = ()

    @property
    def alpha(self) -> float:
        return 1.0 - self.confidence

    def __post_init__(self) -> None:
        if not 0.5 <= self.confidence < 1.0:
            raise ValueError("confidence must be in [0.5, 1)")
        if self.method not in ("fixed", "sequential"):
            raise ValueError('method must be "fixed" or "sequential"')
        if any(not 0.0 < c < 1.0 for c in self.ladder):
            raise ValueError("ladder claims must be in (0, 1)")
        if self.gate is not None and not 0.0 < self.gate < 1.0:
            raise ValueError("gate must be in (0, 1)")
        if any(m.side not in ("upper", "lower") for m in self.margins):
            raise ValueError('a margin side is "upper" or "lower"')


def load_claim(path: str | Path) -> Claim:
    data = tomllib.loads(Path(path).read_text())
    body = dict(data.get("claim", {}))
    margins = tuple(Margin(**m) for m in data.get("margin", []))
    if "ladder" in body:
        body["ladder"] = tuple(float(c) for c in body["ladder"])
    return Claim(margins=margins, **body)


# --------------------------------------------------------------------------------------
def _units(campaign: Campaign, unit: str):
    """Outcome per independent unit, in plan order: (certify view, refute view, label)."""
    closed = campaign.outcomes(unaccounted_as=False)
    opened = campaign.outcomes(unaccounted_as=True)
    if unit == "run":
        return closed, opened, "run"
    name = unit[len("meta."):] if unit.startswith("meta.") else unit  # fmt: skip
    if name not in campaign.meta:
        raise KeyError(f"the plan has no meta column {name!r} to use as the unit")
    order: dict[str, int] = {}
    for label in campaign.meta[name]:
        order.setdefault(label, len(order))
    index = np.array([order[label] for label in campaign.meta[name]])
    # a cluster passes only if every run in it passes
    all_closed = np.array([closed[index == i].all() for i in range(len(order))])
    all_opened = np.array([opened[index == i].all() for i in range(len(order))])
    return all_closed, all_opened, f"cluster of runs sharing {name!r}"


def _refuted(failures: int, units: int, claim: float, alpha: float) -> bool:
    """P(this many failures or more | p = claim) <= alpha."""
    if failures == 0:
        return False
    return float(stats.binom.sf(failures - 1, units, 1.0 - claim)) <= alpha


def _design_and_population(campaign: Campaign):
    design, population = {}, {}
    for name, values in sorted(campaign.params.items()):
        if len(values) and np.all(values == values[0]):
            design[name] = float(values[0])
        elif len(values):
            population[name] = {
                "min_drawn": float(np.min(values)),
                "max_drawn": float(np.max(values)),
                "distinct": int(len(np.unique(values))),
            }
    return design, population


def _margin(campaign: Campaign, margin: Margin, claim: Claim) -> dict:
    values = campaign.metrics.get(margin.metric)
    if values is None:
        return {"metric": margin.metric, "limit": margin.limit, "side": margin.side,
                "error": "metric not in results.csv"}  # fmt: skip
    worst = math.inf if margin.side == "upper" else -math.inf
    filled = np.where(np.isfinite(values), values, worst)  # no valid value: worst case
    ordered = np.sort(filled)[::-1] if margin.side == "upper" else np.sort(filled)
    rows = []
    for content in claim.ladder:
        rank = binomial.tolerance_rank(campaign.planned, content, claim.alpha)
        bound = float(ordered[rank - 1]) if rank >= 1 else None
        inside = None
        if bound is not None:
            inside = bool(bound <= margin.limit if margin.side == "upper" else bound >= margin.limit)
        rows.append({"content": content, "rank": rank, "bound": bound, "inside_limit": inside})
    finite = values[np.isfinite(values)]
    return {
        "metric": margin.metric,
        "limit": margin.limit,
        "side": margin.side,
        "worst_observed": float(ordered[0]) if len(ordered) else None,
        "median_observed": float(np.median(finite)) if len(finite) else None,
        "bounds": rows,
    }


def _verdict(failures_closed: int, failures_real: int, units: int, c: float, alpha: float) -> str:
    if binomial.certifies(failures_closed, units, c, alpha):
        return CERTIFIED
    if _refuted(failures_real, units, c, alpha):
        return REFUTED
    return INCONCLUSIVE


def consumed_rows(campaign: Campaign) -> int:
    """Planned rows up to the last one that produced a result row.

    A sequential campaign stops before the end of its plan; the rows after the stop
    were never started and are not part of the record.
    """
    started = [i for i, why in enumerate(campaign.reason) if why != "no result row"]
    return started[-1] + 1 if started else 0


def build(campaign: Campaign, claim: Claim) -> dict:
    """The certificate as a plain dictionary (JSON-serialisable).

    method = "fixed": the record is the whole plan; a planned row with no result
    counts as a failure, so a campaign cannot be made to pass by stopping it early.
    method = "sequential": the record is the plan up to the last row that was run,
    read in plan order with the anytime-valid test; fixed-size bounds are not reported
    because the size of such a campaign depends on its outcomes.
    """
    alpha = claim.alpha
    plan_rows = campaign.planned
    fixed = claim.method == "fixed"
    if not fixed:
        campaign = campaign.head(consumed_rows(campaign))
    closed, opened, unit_label = _units(campaign, claim.unit)
    units = int(len(closed))
    failures_closed = int(units - closed.sum())  # unaccounted counted as failures
    failures_real = int(units - opened.sum())  # failures somebody can vouch for
    passes_closed = units - failures_closed

    problems = []
    if claim.plan_sha256 and claim.plan_sha256 != campaign.plan_sha256:
        problems.append("the record's plan is not the committed plan named in the claim")
    if campaign.extra_rows:
        problems.append(f"{len(campaign.extra_rows)} result rows are not in the plan")
    if units == 0:
        problems.append("no planned run has a result")

    ladder = []
    for c in claim.ladder if units else ():
        decision = sequential.first_decision(closed, c, alpha, claim.batch, opened)
        row = {
            "claim": c,
            "smallest_clean_campaign": binomial.min_runs(c, alpha),
            "sequential_verdict": decision.verdict,
            "sequential_units_at_decision": decision.runs,
        }
        if fixed:
            verdict = _verdict(failures_closed, failures_real, units, c, alpha)
            row["fixed_size_verdict"] = verdict
            row["failures_allowed_at_this_size"] = binomial.max_failures(units, c, alpha)
            row["clean_units_still_needed"] = (
                binomial.runs_still_needed(failures_closed, units, c, alpha)
                if verdict == INCONCLUSIVE else None
            )  # fmt: skip
        ladder.append(row)

    gate = None
    if claim.gate is not None:
        if problems:
            verdict, decided_after = INVALID, None
        elif fixed:
            verdict = _verdict(failures_closed, failures_real, units, claim.gate, alpha)
            decided_after = units
        else:
            decision = sequential.first_decision(closed, claim.gate, alpha, claim.batch, opened)
            verdict, decided_after = decision.verdict, decision.runs
        gate = {"claim": claim.gate, "method": claim.method, "verdict": verdict,
                "units_at_decision": decided_after, "exit_code": EXIT_CODES[verdict]}  # fmt: skip

    design, population = _design_and_population(campaign)
    reasons = Counter(r for s, r in zip(campaign.state, campaign.reason) if s == UNACCOUNTED)
    used = [entry for entry in campaign.repairs if entry["used"]]
    first_run = {
        "pass": campaign.count(PASS) - sum(entry["now"] == PASS for entry in used),
        "fail": campaign.count(FAIL) - sum(entry["now"] == FAIL for entry in used),
        "unaccounted": campaign.unaccounted + len(used),
    }
    return {
        "schema": SCHEMA,
        "generated_by": f"mccert {__version__}",
        "claim": {
            "statement": claim.statement,
            "confidence": claim.confidence,
            "independent_unit": unit_label,
            "method": claim.method,
            "look_every": claim.batch,
        },
        "design_held_fixed": design,
        "population_drawn": population,
        "record": {
            "plan_sha256": campaign.plan_sha256,
            "results_sha256": campaign.results_sha256,
            "plan_rows": plan_rows,
            "runs_in_record": campaign.planned,
            "pass": campaign.count(PASS),
            "fail": campaign.count(FAIL),
            "unaccounted": campaign.unaccounted,
            "unaccounted_reasons": dict(reasons),
            "reflown_rows": list(campaign.repairs),
            "as_first_run": first_run if campaign.repairs else None,
            "result_rows_not_in_plan": len(campaign.extra_rows),
            "problems": problems,
        },
        "units": {
            "count": units,
            "pass": passes_closed,
            "fail_or_unaccounted": failures_closed,
        },
        "fixed_size_reading": None if not (units and fixed) else {
            "condition": "the plan fixed the size before the first run, and this is the only look",
            "observed_rate": passes_closed / units,
            "lower_bound": binomial.lower_bound(passes_closed, units, alpha),
            "upper_bound": binomial.upper_bound(units - failures_real, units, alpha),
        },
        "anytime_valid_reading": None if not units else {
            "condition": "valid at every look, in plan order, however long the campaign runs",
            "observed_rate": passes_closed / units,
            "lower_bound": sequential.lower_bound(passes_closed, failures_closed, alpha),
            "upper_bound": sequential.upper_bound(units - failures_real, failures_real, alpha),
        },
        "ladder": ladder,
        "margins": (
            [_margin(campaign, m, claim) for m in claim.margins]
            if claim.unit == "run" and fixed else []
        ),
        "gate": gate,
    }  # fmt: skip


# --------------------------------------------------------------------------------------
def _pct(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "-"
    return f"{100.0 * value:.{digits}f}%"


def _claim_text(c: float) -> str:
    return f"{100.0 * c:.3f}".rstrip("0").rstrip(".") + "%"


def render(cert: dict) -> str:
    """The certificate as plain text."""
    claim, record, units = cert["claim"], cert["record"], cert["units"]
    confidence = _claim_text(claim["confidence"])
    scope = (
        f"{record['runs_in_record']} planned runs"
        if record["runs_in_record"] == record["plan_rows"]
        else f"the first {record['runs_in_record']} of {record['plan_rows']} planned runs"
    )
    lines = [
        "Monte Carlo certificate",
        "=======================",
        f"claim        {claim['statement']}",
        f"confidence   {confidence}",
        f"unit         {claim['independent_unit']}, drawn independently",
        "",
        f"record       {scope}: {record['pass']} pass, "
        f"{record['fail']} fail, {record['unaccounted']} unaccounted",
        f"             plan    sha256 {record['plan_sha256'][:16]}",
        f"             results sha256 {record['results_sha256'][:16]}",
    ]
    for reason, count in sorted(record["unaccounted_reasons"].items()):
        lines.append(f"             unaccounted: {count} x {reason} (counted as failures)")
    for entry in record.get("reflown_rows", []):
        outcome = (f"flown again from the same plan row: {entry['now']}" if entry["used"]
                   else f"re-flight not used: {entry['note']}")  # fmt: skip
        lines.append(f"             re-flown: {entry['run_id']} (plan row {entry['plan_row']}) "
                     f"was {entry['was']}; {outcome} [{entry['source']}]")  # fmt: skip
    if record.get("as_first_run"):
        first = record["as_first_run"]
        lines.append(f"             as first run: {first['pass']} pass, {first['fail']} fail, "
                     f"{first['unaccounted']} unaccounted")  # fmt: skip
    for problem in record["problems"]:
        lines.append(f"             PROBLEM: {problem}")
    if units["count"] != record["runs_in_record"]:
        lines.append(f"units        {units['count']}: {units['pass']} clean, "
                     f"{units['fail_or_unaccounted']} with a failure")  # fmt: skip

    fixed, anytime = cert["fixed_size_reading"], cert["anytime_valid_reading"]
    if anytime:
        lines += ["", f"pass rate    observed {_pct(anytime['observed_rate'])}"]
        if fixed:
            lines.append(
                f"             at least {_pct(fixed['lower_bound'])} at {confidence} confidence "
                "(exact, one look at the planned size)"
            )
        lines.append(
            f"             at least {_pct(anytime['lower_bound'])} at {confidence} confidence "
            "(valid at every look)"
        )
    if fixed:
        lines += [
            "",
            f"{'claim':<10}{'one look':<15}{'failures':<10}{'clean units':<14}{'every look':<15}{'decided':<8}",
            f"{'':<10}{'at this size':<15}{'allowed':<10}{'still needed':<14}{'in plan order':<15}{'after':<8}",
        ]
        for row in cert["ladder"]:
            allowed = row["failures_allowed_at_this_size"]
            need = row["clean_units_still_needed"]
            lines.append(
                f"{_claim_text(row['claim']):<10}{row['fixed_size_verdict']:<15}"
                f"{(str(allowed) if allowed >= 0 else 'none'):<10}"
                f"{('-' if need is None else str(need)):<14}"
                f"{row['sequential_verdict']:<15}{row['sequential_units_at_decision']:<8}"
            )
        lines.append('"clean units still needed" holds only if every further unit passes.')
    elif anytime:
        lines += ["", f"{'claim':<10}{'every look, in plan order':<28}{'decided after':<14}"]
        for row in cert["ladder"]:
            lines.append(
                f"{_claim_text(row['claim']):<10}{row['sequential_verdict']:<28}"
                f"{row['sequential_units_at_decision']:<14}"
            )

    for margin in cert["margins"]:
        if "error" in margin:
            lines += ["", f"margin       {margin['metric']}: {margin['error']}"]
            continue
        relation = "at most" if margin["side"] == "upper" else "at least"
        lines += ["", f"margin       {margin['metric']} must be {relation} {margin['limit']:g}; "
                      f"worst seen {margin['worst_observed']:.4g}, median {margin['median_observed']:.4g}"]  # fmt: skip
        for row in margin["bounds"]:
            if row["bound"] is None:
                text = "sample too small for a bound"
            else:
                verdict = "inside the limit" if row["inside_limit"] else "OUTSIDE the limit"
                text = (f"{relation} {row['bound']:.4g} (the {row['rank']}"
                        f"{_ordinal(row['rank'])} worst run), {verdict}")  # fmt: skip
            lines.append(f"             {_claim_text(row['content'])} of flights: {text}")

    gate = cert["gate"]
    if gate:
        lines += ["", f"GATE         P(pass) >= {_claim_text(gate['claim'])} at {confidence} confidence, "
                      f"{gate['method']} method: {gate['verdict'].upper()}"]  # fmt: skip
    return "\n".join(lines) + "\n"


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def write(cert: dict, directory: str | Path) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    json_path, text_path = directory / "certificate.json", directory / "certificate.txt"
    json_path.write_text(json.dumps(cert, indent=2) + "\n")
    text_path.write_text(render(cert))
    return json_path, text_path
