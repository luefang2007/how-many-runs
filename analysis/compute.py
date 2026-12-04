"""Every number quoted in the README, computed from the committed records.

    python analysis/compute.py            # write results/analysis/numbers.json
    python analysis/compute.py --check    # recompute and compare with the committed file

Each section reads one or more campaign records under results/ and is skipped when a
record is missing, so the script can be run while campaigns are still in progress.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import apollo11_record as apollo  # noqa: E402

from mccert import binomial, campaign, certificate, clusters, lhs, paired, plans, sequential  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS / "analysis" / "numbers.json"
ALPHA = 0.05
LIMIT_HS = 1.0  # soft-landing limit on horizontal touchdown speed, m/s


def have(*names: str) -> bool:
    return all((RESULTS / name / "results.csv").exists() for name in names)


def load(name: str) -> campaign.Campaign:
    return campaign.load(RESULTS / name)


def summary(values) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
            "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0}  # fmt: skip


# --------------------------------------------------------------------------------------
def planning() -> dict:
    """Sizes, power and stopping rules. No simulation data."""
    claims = [0.90, 0.95, 0.99, 0.9973, 0.99865, 0.999]
    sizes = []
    for claim in claims:
        row = {"claim": claim}
        for confidence in (0.90, 0.95, 0.99):
            row[f"clean_runs_at_{int(confidence * 100)}"] = binomial.min_runs(claim, 1 - confidence)
        for failures in (1, 2, 3):
            row[f"runs_allowing_{failures}"] = binomial.min_runs(claim, ALPHA, failures)
        row["clean_runs_looking_every_run"] = sequential.clean_stop(claim, ALPHA)
        sizes.append(row)

    power = []
    for claim, truths in [(0.95, (0.97, 0.99, 0.999)), (0.99, (0.995, 0.999, 0.9999)),
                          (0.99865, (0.999, 0.9995, 0.9999))]:  # fmt: skip
        clean = binomial.min_runs(claim, ALPHA)
        for truth in truths:
            runs, allowed = binomial.plan(claim, truth, ALPHA, 0.9)
            power.append({
                "claim": claim, "true_rate": truth, "clean_campaign_runs": clean,
                "clean_campaign_passes_with_probability": binomial.power(clean, claim, truth, ALPHA),
                "runs_for_90_percent": runs, "failures_allowed": allowed,
            })  # fmt: skip

    peeking = []
    for claim in (0.95, 0.99):
        base = binomial.min_runs(claim, ALPHA)
        for multiple in (1, 2, 5, 10, 20):
            peeking.append({
                "claim": claim, "stop_looking_after_runs": base * multiple,
                "false_certification_rate": sequential.peeking_error(claim, base * multiple, ALPHA, 1),
                "betting_test_rate": sequential.characteristics(
                    sequential.betting_boundary(claim, base * multiple, ALPHA, 1, refute=False), claim
                ).p_certify,
            })  # fmt: skip

    # the gate of campaigns/gate/claim.toml: P >= 0.99, looks every 30 runs, 1,200-row plan
    gate_claim, gate_rows, gate_batch = 0.99, 1200, 30
    boundary = sequential.betting_boundary(gate_claim, gate_rows, ALPHA, gate_batch)
    gate = []
    for truth in (0.95, 0.98, 0.99, 0.995, 0.999, 0.9999, 1.0):
        oc = sequential.characteristics(boundary, truth)
        gate.append({"true_rate": truth, "p_certified": oc.p_certify, "p_refuted": oc.p_refute,
                     "p_undecided": oc.p_inconclusive, "expected_runs": oc.expected_runs})  # fmt: skip

    frontier = []
    for m in (10, 30, 59, 299):
        for rho0 in (0.01, 0.1, 0.5, 1.0):
            frontier.append({
                "clusters": m, "icc_bound": rho0,
                "certifies_with_1_run_each": clusters.frontier_claim(m, 1, rho0),
                "certifies_with_10_runs_each": clusters.frontier_claim(m, 10, rho0),
                "certifies_with_100_runs_each": clusters.frontier_claim(m, 100, rho0),
                "ceiling_any_number_of_runs": clusters.frontier_cap(m, rho0),
            })  # fmt: skip
    clusters_needed = [
        {"claim": claim, "icc_bound": rho0, "clusters": clusters.clusters_needed(claim, rho0)}
        for claim in (0.95, 0.99, 0.9973) for rho0 in (0.01, 0.1, 0.5, 1.0)
    ]  # fmt: skip

    cells = lhs.same_side_region(5, 2)
    hypercube = {
        "runs": 5,
        "true_pass_rate": float(Fraction(int(cells.sum()), 25)),
        "clean_probability_latin_hypercube": float(lhs.clean_probability_lhs(cells)),
        "clean_probability_independent": float(lhs.clean_probability_iid(cells)),
        "claim_a_clean_record_would_certify": binomial.lower_bound(5, 5, ALPHA),
        "ceiling_ratio_59_runs_at_95": lhs.bregman_ceiling(59, 0.95) / 0.95**59,
        "ceiling_ratio_299_runs_at_99": lhs.bregman_ceiling(299, 0.99) / 0.99**299,
    }
    return {"sizes": sizes, "power": power, "peeking": peeking, "gate_operating": gate,
            "frontier": frontier, "clusters_needed": clusters_needed, "hypercube_example": hypercube,
            "suite_of_30_ceiling": clusters.nights_of_one_suite(30),
            "suite_of_300_ceiling": clusters.nights_of_one_suite(300)}  # fmt: skip


# --------------------------------------------------------------------------------------
def stock() -> dict:
    mine, upstream = load("stock"), load("upstream_stock")
    gain = mine.params["attitude_gain"]
    ok = mine.outcomes()
    width = (0.060 - 0.030) / mine.planned
    stratum = np.floor((gain - 0.030) / width).astype(int)
    report = (RESULTS / "upstream_stock" / "apollo_lander_report.txt").read_text()
    printed = {line.split(":")[0].strip(): line.split(":", 1)[1].strip()
               for line in report.splitlines()[:8] if ":" in line}  # fmt: skip
    low, high = binomial.interval(mine.passes, mine.planned, ALPHA)
    return {
        "runs": mine.planned, "pass": mine.passes, "fail": mine.failures,
        "interval_if_runs_were_independent": [low, high],
        "upstream_report_prints": printed,
        "same_verdicts_from_unmodified_upstream": mine.state == upstream.state,
        "one_run_per_attitude_gain_stratum": sorted(stratum.tolist()) == list(range(mine.planned)),
        "failing_strata": sorted(stratum[~ok].tolist()),
        "highest_failing_attitude_gain": float(gain[~ok].max()),
        "lowest_passing_attitude_gain": float(gain[ok].min()),
        "failures_with_horizontal_speed_over_limit": int(np.sum(mine.metrics["horizontal_speed_mps"][~ok] > LIMIT_HS)),
        "failing_horizontal_speed": summary(mine.metrics["horizontal_speed_mps"][~ok]),
        "failing_vertical_speed": summary(mine.metrics["touchdown_speed_mps"][~ok]),
        "share_of_gain_range_below_0.0375": (0.0375 - 0.030) / 0.030,
    }  # fmt: skip


def gainbox() -> dict:
    record = load("gainbox")
    labels = [int(x) for x in record.meta["gain_set"]]
    passes, sizes, order = clusters.tabulate(record.outcomes(), labels)
    first_index = [labels.index(k) for k in order]
    gain = record.params["attitude_gain"][first_index]
    first = record.outcomes()[first_index]
    m = len(order)
    clean = int(np.sum(passes == sizes))
    pooled = clusters.pooled_interval(passes, sizes)
    valid = clusters.one_per_cluster(first)
    icc = clusters.icc(passes, sizes)
    by_gain = sorted(zip(gain.tolist(), passes.tolist(), sizes.tolist()))
    return {
        "gain_sets": m, "flights_each": int(sizes[0]), "runs": record.planned,
        "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "gain_sets_all_pass": clean, "gain_sets_all_fail": int(np.sum(passes == 0)),
        "gain_sets_mixed": int(np.sum((passes > 0) & (passes < sizes))),
        "by_attitude_gain": [{"attitude_gain": g, "pass": p, "of": s} for g, p, s in by_gain],
        "icc": icc,
        "design_effect": clusters.design_effect(float(sizes[0]), icc),
        "effective_runs": clusters.effective_runs(m, float(sizes[0]), icc),
        "pooled_interval": list(pooled),
        "pooled_width": pooled[1] - pooled[0],
        "valid_interval_one_flight_per_gain_set": list(valid),
        "valid_width": valid[1] - valid[0],
        "width_ratio": (valid[1] - valid[0]) / (pooled[1] - pooled[0]),
        "cluster_mean_lower_bound_anytime": float(clusters.cluster_mean_sequence(passes, sizes)[-1]),
        "failures_with_horizontal_speed_over_limit": int(
            np.sum(record.metrics["horizontal_speed_mps"][~record.outcomes()] > LIMIT_HS)),
    }  # fmt: skip


def hypercubes() -> dict:
    record = load("hypercubes")
    cube = np.array([int(x) for x in record.meta["hypercube"]])
    ok = record.outcomes()
    gain = record.params["attitude_gain"]
    failures = [int(np.sum(~ok[cube == k])) for k in sorted(set(cube))]
    below = [int(np.sum(gain[cube == k] < 0.037)) for k in sorted(set(cube))]
    n = int(np.sum(cube == 0))
    rate = float(ok.mean())
    return {
        "hypercubes": len(failures), "runs_each": n, "unaccounted": record.unaccounted,
        "failures_per_hypercube": failures,
        "runs_below_gain_0.037_per_hypercube": below,
        "pass_rate_overall": rate,
        "sd_of_failure_count_observed": float(np.std(failures, ddof=1)),
        "sd_of_failure_count_if_independent": math.sqrt(n * rate * (1 - rate)),
        "highest_failing_attitude_gain": float(gain[~ok].max()),
        "lowest_passing_attitude_gain": float(gain[ok].min()),
    }  # fmt: skip


def cliff() -> dict:
    record = load("cliff")
    level = np.array([int(x) for x in record.meta["level"]])
    ok = record.outcomes()
    hs = record.metrics["horizontal_speed_mps"]
    rows = []
    for k in sorted(set(level)):
        mask = level == k
        rows.append({"attitude_gain": float(record.params["attitude_gain"][mask][0]),
                     "pass": int(ok[mask].sum()), "of": int(mask.sum()),
                     "horizontal_speed": summary(hs[mask]),
                     "touchdown_time": summary(record.metrics["t_touchdown_s"][mask])})  # fmt: skip
    gains = np.array([r["attitude_gain"] for r in rows])
    median = np.array([r["horizontal_speed"]["median"] for r in rows])
    above = np.flatnonzero(median > LIMIT_HS)[-1]  # median speed falls as the gain rises
    crossing = float(np.interp(LIMIT_HS, median[[above + 1, above]], gains[[above + 1, above]]))
    flights = np.array([int(x) for x in record.meta["flight"]])
    patterns = {tuple(ok[flights == f][np.argsort(level[flights == f])]) for f in set(flights)}
    return {
        "levels": rows, "flights": int(len(set(flights))), "unaccounted": record.unaccounted,
        "highest_gain_with_no_pass": float(max(r["attitude_gain"] for r in rows if r["pass"] == 0)),
        "lowest_gain_with_all_pass": float(min(r["attitude_gain"] for r in rows if r["pass"] == r["of"])),
        "levels_with_mixed_outcomes": int(sum(0 < r["pass"] < r["of"] for r in rows)),
        "every_flight_has_the_same_pass_pattern": len(patterns) == 1,
        "gain_where_median_speed_meets_limit": crossing,
        "default_gain": 0.040,
        "default_gain_margin_fraction": (0.040 - crossing) / 0.040,
    }  # fmt: skip


def replay() -> dict:
    names = ["replay_w12_a", "replay_w04", "replay_w12_b", "replay_w24"]
    physical = ["horizontal_speed_mps", "touchdown_speed_mps", "fuel_remaining_kg", "td_x_m",
                "td_y_m", "t_touchdown_s", "traj_rmse_m"]  # fmt: skip
    rows = []
    for name in names:
        other = load(name)
        resolved = json.loads((RESULTS / name / "campaign.resolved.json").read_text())
        differing = set()
        for metric in physical:  # exact comparison of what the runner recorded
            first, again = _raw_metric(names[0], metric), _raw_metric(name, metric)
            differing |= set(np.flatnonzero(first != again).tolist())
        timeouts = _raw_metric(name, "udp_timeouts")
        position = np.hypot(_raw_metric(name, "td_x_m") - _raw_metric(names[0], "td_x_m"),
                            _raw_metric(name, "td_y_m") - _raw_metric(names[0], "td_y_m"))  # fmt: skip
        rows.append({
            "record": name, "workers": resolved["workers"], "runs": other.planned,
            "runs_with_a_timed_out_exchange": int(np.sum(timeouts > 0)),
            "timed_out_exchanges": int(timeouts.sum()),
            "runs_differing_from_first_execution": len(differing),
            "largest_touchdown_shift_m": float(position.max()),
            "largest_fuel_shift_kg": float(np.max(np.abs(
                _raw_metric(name, "fuel_remaining_kg") - _raw_metric(names[0], "fuel_remaining_kg")))),
            "pass": other.passes, "fail": other.failures, "unaccounted": other.unaccounted,
            "scored_pass_by_runner": int(np.sum(_raw_column(name, "passed") == "true")),
        })  # fmt: skip
    return {"executions": rows}


def _raw_column(name: str, column: str) -> np.ndarray:
    """A results.csv column in plan order, without the accounting rules."""
    with (RESULTS / name / "results.csv").open(newline="") as handle:
        rows = {row["run_id"]: row for row in csv.DictReader(handle)}
    with (RESULTS / name / "plan.csv").open(newline="") as handle:
        ids = [row["run_id"] for row in csv.DictReader(handle)]
    return np.array([rows[i][column] for i in ids])


def _raw_metric(name: str, column: str) -> np.ndarray:
    return _raw_column(name, column).astype(float)


def guidance_rate() -> dict:
    slow, fast = load("replay_w12_a"), load("replay_24hz")
    out = {
        "runs": slow.planned,
        "exchanges_per_run_as_shipped": summary(slow.metrics["udp_exchanges"]),
        "exchanges_per_run_at_documented_rate": summary(fast.metrics["udp_exchanges"]),
        "post_step_every_n_ticks_as_shipped": float(np.median(slow.metrics["tick_stride"])),
        "post_step_every_n_ticks_at_120hz_telemetry": float(np.median(fast.metrics["tick_stride"])),
        "pass_as_shipped": slow.passes, "pass_at_documented_rate": fast.passes,
        "unaccounted_at_documented_rate": fast.unaccounted,
    }
    for metric in ("horizontal_speed_mps", "t_touchdown_s", "fuel_remaining_kg", "td_x_m"):
        difference = fast.metrics[metric] - slow.metrics[metric]
        estimate, low, high = paired.median_difference_interval(difference, ALPHA)
        out[f"paired_change_{metric}"] = {"median": estimate, "low": low, "high": high,
                                          "min": float(np.nanmin(difference)),
                                          "max": float(np.nanmax(difference))}  # fmt: skip
    out["horizontal_speed_as_shipped"] = summary(slow.metrics["horizontal_speed_mps"])
    out["horizontal_speed_at_documented_rate"] = summary(fast.metrics["horizontal_speed_mps"])
    return out


def certify() -> dict:
    record = load("certify")
    claim = certificate.load_claim(ROOT / "campaigns" / "certify" / "claim.toml")
    cert = certificate.build(record, claim)
    certificate.write(cert, RESULTS / "certify")
    ok = record.outcomes()
    # the lower bound as the campaign went, in plan order
    marks = sorted({59, 88, 100, 299, 450, 1000, 1109, 2000, 2218, 3000, record.planned})
    path = []
    passes = np.cumsum(ok)
    for n in (mark for mark in marks if mark <= record.planned):
        k = int(passes[n - 1])
        path.append({"runs": n, "pass": k,
                     "fixed_size_lower_bound": binomial.lower_bound(k, n, ALPHA),
                     "anytime_lower_bound": sequential.lower_bound(k, n - k, ALPHA)})  # fmt: skip
    summary_json = json.loads((RESULTS / "certify" / "summary.json").read_text())
    first = campaign.load(RESULTS / "certify", repairs=False)
    first_cert = certificate.build(first, claim)
    timed_out = [i for i, why in enumerate(first.reason) if why.startswith("udp_timeouts")]
    raw_upright = _raw_metric("certify", "upright_dot")
    return {
        "certificate": cert,
        "as_first_run": {
            "pass": first.passes, "fail": first.failures, "unaccounted": first.unaccounted,
            "scored_pass_by_runner": int(np.sum(_raw_column("certify", "passed") == "true")),
            "fixed_size_lower_bound": first_cert["fixed_size_reading"]["lower_bound"],
            "anytime_lower_bound": first_cert["anytime_valid_reading"]["lower_bound"],
            "rungs_certified": [row["claim"] for row in first_cert["ladder"]
                                if row["fixed_size_verdict"] == "certified"],
            "runs_with_a_timed_out_exchange": [
                {"run_id": first.run_ids[i], "plan_row": i + 1, "reason": first.reason[i],
                 "upright_dot_as_flown": float(raw_upright[i]),
                 "horizontal_speed_as_flown": float(_raw_metric("certify", "horizontal_speed_mps")[i])}
                for i in timed_out],
            "upright_dot_of_valid_runs": summary(first.metrics["upright_dot"]),
        },
        "reflown_rows": record.repairs,
        "path": path,
        "workers": summary_json["workers"],
        "wall_minutes": summary_json["wall_ms"] / 60000.0,
        "runs_per_minute": record.planned / (summary_json["wall_ms"] / 60000.0),
        "horizontal_speed": summary(record.metrics["horizontal_speed_mps"]),
        "touchdown_time": summary(record.metrics["t_touchdown_s"]),
        "fraction_of_limit_used_by_worst_run": float(np.nanmax(record.metrics["horizontal_speed_mps"]) / LIMIT_HS),
    }  # fmt: skip


def development() -> dict:
    record = load("dev")
    hs = record.metrics["horizontal_speed_mps"]
    drivers = []
    for name, values in record.params.items():
        if np.ptp(values) > 0:
            drivers.append({"variable": name, "correlation_with_horizontal_speed":
                            float(np.corrcoef(values, hs)[0, 1])})  # fmt: skip
    drivers.sort(key=lambda row: -abs(row["correlation_with_horizontal_speed"]))
    return {"runs": record.planned, "pass": record.passes, "fail": record.failures,
            "unaccounted": record.unaccounted, "horizontal_speed": summary(hs),
            "touchdown_time": summary(record.metrics["t_touchdown_s"]),
            "first_throttle_down_s": summary(record.metrics["t_throttle_down_s"]),
            "runs_throttled_down_in_first_second": int(np.sum(record.metrics["t_throttle_down_s"] < 1.0)),
            "drivers": drivers[:4]}  # fmt: skip


def comparisons() -> dict:
    base = load("ab_stock")
    out = {"pairs": base.planned, "baseline": {"pass": base.passes, "fail": base.failures,
                                               "unaccounted": base.unaccounted}}  # fmt: skip
    gains = ("attitude_gain", "horizontal_gain", "track_gain", "vertical_gain")
    for name in ("ab_calibrated", "ab_detuned", "ab_damped"):
        if not have(name):
            continue
        other = load(name)
        if not campaign.same_draws(base, other, ignore=gains):
            raise SystemExit(f"{name} did not fly the baseline's draws")
        a, b = base.outcomes(), other.outcomes()
        table = paired.tabulate(a, b)
        upper = paired.difference_upper_sequence(a, b, ALPHA)
        lower = paired.difference_lower_sequence(a, b, ALPHA)
        worse_at = int(np.argmax(upper < 0.0)) + 1 if np.any(upper < 0.0) else None
        regression_free = sequential.first_decision(~(a & ~b), 0.99, ALPHA, 1)
        entry = {
            "design": {g: float(other.params[g][0]) for g in gains},
            "pass": other.passes, "fail": other.failures, "unaccounted": other.unaccounted,
            "both_pass": table.both_pass, "regressions": table.regression,
            "fixes": table.fix, "both_fail": table.both_fail,
            "regression_rate_upper_bound": paired.regression_rate_upper(table, ALPHA),
            "p_value_candidate_is_worse": paired.mcnemar_exact(table),
            "difference_lower_bound_anytime": float(lower[-1]),
            "difference_upper_bound_anytime": float(upper[-1]),
            "pairs_until_shown_worse": worse_at,
            "regression_free_99_verdict": regression_free.verdict,
            "regression_free_99_pairs": regression_free.runs,
        }
        for metric in ("horizontal_speed_mps", "fuel_remaining_kg", "rcs_fuel_remaining_kg",
                       "downrange_miss_m", "t_touchdown_s"):  # fmt: skip
            x, y = base.metrics[metric], other.metrics[metric]
            estimate, low, high = paired.median_difference_interval(y - x, ALPHA)
            entry[f"change_{metric}"] = {
                "baseline_median": float(np.median(x)), "candidate_median": float(np.median(y)),
                "paired_median_change": estimate, "low": low, "high": high,
                "pairing_gain": paired.pairing_gain(x, y),
            }  # fmt: skip
        entry["candidate_horizontal_speed"] = summary(other.metrics["horizontal_speed_mps"])
        out[name] = entry
    out["baseline_horizontal_speed"] = summary(base.metrics["horizontal_speed_mps"])
    return out


def gates() -> dict:
    out = {}
    for name in ("gate", "gate_detuned"):
        path = RESULTS / name / "certificate.json"
        if path.exists():
            cert = json.loads(path.read_text())
            out[name] = {"plan_rows": cert["record"]["plan_rows"],
                         "runs_used": cert["record"]["runs_in_record"],
                         "pass": cert["record"]["pass"], "fail": cert["record"]["fail"],
                         "unaccounted": cert["record"]["unaccounted"],
                         "verdict": cert["gate"]["verdict"],
                         "decided_after": cert["gate"]["units_at_decision"],
                         "anytime_lower_bound": cert["anytime_valid_reading"]["lower_bound"],
                         "anytime_upper_bound": cert["anytime_valid_reading"]["upper_bound"]}  # fmt: skip
    return out


# --------------------------------------------------------------------------------------
def read_trace(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {key: np.array([float(row[key]) for row in rows]) for key in rows[0]}


def _at(trace, column: str, t: float) -> float:
    return float(np.interp(t, trace["t_s"], trace[column]))


def fidelity() -> dict:
    trace = read_trace(RESULTS / "nominal" / "trace_8hz.csv")
    t = trace["t_s"]
    landed = np.flatnonzero(trace["landed"] > 0.5)
    i_td = int(landed[0]) if len(landed) else len(t) - 1
    flight = slice(0, i_td)  # rows before contact
    result = _raw_result("nominal")
    t_td = float(result["t_touchdown_s"])

    # --- what the reference was built from -------------------------------------------
    error = trace["altitude_m"][flight] - trace["ref_altitude_m"][flight]
    segments = []
    for lo, hi in [(0, 60), (60, 120), (120, 219), (219, 353), (353, t_td)]:
        mask = (t[flight] >= lo) & (t[flight] < hi)
        segments.append({"from_s": lo, "to_s": hi,
                         "rms_altitude_error_m": float(np.sqrt(np.mean(error[mask] ** 2))),
                         "largest_error_m": float(error[mask][np.argmax(np.abs(error[mask]))])})  # fmt: skip
    inputs = {
        "touchdown_time_s": {"sim": t_td, "record": apollo.t_of("102:45:40")},
        "touchdown_vertical_speed_mps": {"sim": float(result["touchdown_speed_mps"]),
                                         "record": apollo.TOUCHDOWN["vertical_speed_mps"]},
        "altitude_rmse_m": float(result["traj_rmse_m"]),
        "altitude_error_by_segment": segments,
        "high_gate": {
            "t_s": apollo.t_of("102:41:32"),
            "sim_altitude_m": _at(trace, "altitude_m", apollo.t_of("102:41:32")),
            "record_altitude_m": 7129 * apollo.FT,
            "sim_descent_rate_mps": -_at(trace, "vertical_speed_mps", apollo.t_of("102:41:32")),
            "record_descent_rate_mps": 125 * apollo.FT,
            "sim_horizontal_speed_mps": _at(trace, "horizontal_speed_mps", apollo.t_of("102:41:32")),
        },
    }  # fmt: skip

    # --- what it was not built from --------------------------------------------------
    callouts = apollo.callouts_si()
    forward, rates = [], []
    for row in callouts:
        if row["t_s"] >= t_td:
            continue
        if row["forward_speed_mps"] is not None:
            window = (t >= row["t_s"] - 13) & (t <= row["t_s"])  # the call can lag the display
            forward.append({
                "get": row["get"], "t_s": row["t_s"], "role": row["forward_role"],
                "record_mps": row["forward_speed_mps"],
                "sim_mps": _at(trace, "horizontal_speed_mps", row["t_s"]),
                "sim_forward_velocity_mps": _at(trace, "vx_mps", row["t_s"]),
                "sim_min_within_13s_before_mps": float(trace["horizontal_speed_mps"][window].min()),
                "sim_max_within_13s_before_mps": float(trace["horizontal_speed_mps"][window].max()),
                "reference_mps": _at(trace, "ref_hspeed_mps", row["t_s"]),
            })  # fmt: skip
        if row["altitude_m"] is not None:
            rates.append({"get": row["get"], "t_s": row["t_s"], "record_altitude_m": row["altitude_m"],
                          "sim_altitude_m": _at(trace, "altitude_m", row["t_s"]),
                          "record_descent_rate_mps": row["descent_rate_mps"],
                          "sim_descent_rate_mps": -_at(trace, "vertical_speed_mps", row["t_s"])})  # fmt: skip
    held = [row for row in forward if row["role"] == "held-out"]
    ratio = [row["sim_mps"] / row["record_mps"] for row in held]
    outside = sum(not (row["sim_min_within_13s_before_mps"] <= row["record_mps"]
                       <= row["sim_max_within_13s_before_mps"]) for row in held)  # fmt: skip

    # throttle history: commands at full throttle point (FTP) and below
    ftp = float(np.max(trace["throttle_cmd"][flight]))
    below = trace["throttle_cmd"][flight] < ftp - 1e-9
    switches = np.flatnonzero(np.diff(below.astype(int)) != 0) + 1
    transitions = [{"t_s": float(t[i]), "to": "throttled" if below[i] else "full",
                    "command": float(trace["throttle_cmd"][i])} for i in switches]  # fmt: skip
    full_time = float(np.sum(~below) / 8.0)
    prop = trace["propellant_kg"]
    burn = []
    for lo, hi in [(0, 98), (98, 219), (219, 353), (353, t_td)]:
        burn.append({"from_s": lo, "to_s": hi,
                     "propellant_kg": _at(trace, "propellant_kg", lo) - _at(trace, "propellant_kg", hi)})  # fmt: skip
    pitch_error = trace["pitch_deg"][flight] - trace["ref_pitch_deg"][flight]

    # the last minute: horizontal velocity swings through zero
    vx = trace["vx_mps"][flight]
    tail = t[flight] > 400.0
    sign_changes = np.flatnonzero(np.diff(np.sign(vx[tail])) != 0)
    hs = trace["horizontal_speed_mps"][flight]
    peaks = []
    index = np.flatnonzero(tail)
    for i in index[1:-1]:
        if hs[i] > hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] > 0.5:
            if peaks and t[i] - peaks[-1]["t_s"] < 2.0:
                continue
            peaks.append({"t_s": float(t[i]), "speed_mps": float(hs[i]), "forward": bool(vx[i] > 0)})
    last10 = (t[flight] > t_td - 10.0)
    last30 = (t[flight] > t_td - 30.0)
    decrements = [math.log(peaks[k]["speed_mps"] / peaks[k + 1]["speed_mps"]) for k in range(len(peaks) - 1)]
    half_periods = [peaks[k + 1]["t_s"] - peaks[k]["t_s"] for k in range(len(peaks) - 1)]
    delta = 2.0 * float(np.mean(decrements)) if decrements else float("nan")
    held_out = {
        "forward_speed_callouts": forward,
        "held_out_callouts": len(held),
        "sim_over_record_ratio_min": float(min(ratio)), "sim_over_record_ratio_max": float(max(ratio)),
        "held_out_callouts_outside_sim_range_even_allowing_13s": int(outside),
        "throttle": {
            "full_throttle_command": ftp,
            "transitions": transitions,
            "seconds_at_full_throttle": full_time,
            "record_throttle_recovery_s": apollo.t_of("102:39:31"),
            "first_throttle_down_s": next((x["t_s"] for x in transitions if x["to"] == "throttled"), None),
            "final_throttle_down_s": next(
                (x["t_s"] for x in reversed(transitions) if x["to"] == "throttled"), None),
        },
        "propellant": {
            "sim_used_kg": float(result["prop_used_kg"]),
            "sim_remaining_kg": float(result["fuel_remaining_kg"]),
            "by_phase": burn,
            "record_remaining_usable_kg": apollo.PROPELLANT["remaining_usable_kg"],
            "record_remaining_total_kg": apollo.PROPELLANT["remaining_total_kg"],
        },
        "pitch": {"rmse_deg": float(result["pitch_rmse_deg"]),
                  "largest_error_deg": float(pitch_error[np.argmax(np.abs(pitch_error))]),
                  "at_touchdown_deg": _at(trace, "pitch_deg", t_td - 0.2),
                  "record_at_touchdown_deg": apollo.TOUCHDOWN["pitch_deg"]},
        "touchdown_horizontal": {
            "sim_speed_mps": float(result["horizontal_speed_mps"]),
            "record_lateral_mps": apollo.TOUCHDOWN["lateral_speed_mps"],
            "record_forward_mps": apollo.TOUCHDOWN["forward_speed_mps"],
            "limit_mps": LIMIT_HS,
        },
        "landing_point_downrange_m": float(result["td_x_m"]),
        "last_minute": {
            "speed_peaks": peaks,
            "reversals_of_direction": int(len(sign_changes)),
            "half_period_s": float(np.mean(half_periods)) if half_periods else None,
            "amplitude_ratio_per_swing": float(np.exp(-np.mean(decrements))) if decrements else None,
            "damping_ratio": delta / math.sqrt(4 * math.pi**2 + delta**2) if decrements else None,
            "share_of_last_10s_over_limit": float(np.mean(hs[last10] > LIMIT_HS)),
            "share_of_last_30s_over_limit": float(np.mean(hs[last30] > LIMIT_HS)),
            "speed_5s_before_touchdown_mps": _at(trace, "horizontal_speed_mps", t_td - 5.0),
            # the sim's altitude is 2.40 m when the footpads touch (apollo/reference.py)
            "footpad_height_5s_before_touchdown_m": _at(trace, "altitude_m", t_td - 5.0) - 2.40,
        },
    }  # fmt: skip
    return {"built_from_the_record": inputs, "descent_rate_callouts": rates, "not_built_from_it": held_out}


def _raw_result(name: str) -> dict[str, str]:
    with (RESULTS / name / "results.csv").open(newline="") as handle:
        return next(csv.DictReader(handle))


def _swing_fit(t: np.ndarray, vx: np.ndarray, window_s: float = 40.0) -> dict:
    """A damped sinusoid through the downrange velocity of the last `window_s` seconds in the air."""
    from scipy.optimize import least_squares

    late = t > t[-1] - window_s
    tau, v = t[late] - t[-1], vx[late]

    def residual(p):
        return p[0] * np.exp(-p[1] * tau) * np.cos(p[2] * tau + p[3]) + p[4] - v

    fits = [least_squares(residual, [1.0, 0.02, 2 * np.pi / 33.0, phase, 0.0]) for phase in (0.0, 1.5, 3.0, 4.5)]
    best = min(fits, key=lambda fit: fit.cost)
    decay, omega = float(best.x[1]), abs(float(best.x[2]))
    return {"period_s": 2 * np.pi / omega, "decay_per_s": decay, "damping_ratio": decay / math.hypot(decay, omega),
            "rms_error_mps": float(np.sqrt(np.mean(best.fun**2)))}  # fmt: skip


NULL_BELOW_M = 40.0  # apollo/controller/src/main.rs TERMINAL_NULL_ALT_M


def terminal() -> dict:
    """The last minute of 48 dispersed descents (traced re-flight of the replay plan)."""
    with (RESULTS / "terminal" / "traces.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = ("t_s", "horizontal_speed_mps", "landed", "altitude_m", "vx_mps", "vertical_speed_mps")
    runs: dict[str, list[tuple[float, ...]]] = {}
    for row in rows:
        runs.setdefault(row["run_id"], []).append(tuple(float(row[name]) for name in columns))
    record = load("terminal")
    t_td = dict(zip(record.run_ids, record.metrics["t_touchdown_s"]))
    hs_td = dict(zip(record.run_ids, record.metrics["horizontal_speed_mps"]))
    offsets = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    over = {offset: 0 for offset in offsets}
    peak, share = [], []
    null_at, null_before, null_speed, under_for, sink, fits = [], [], [], [], [], []
    turns: list[list[tuple[float, float]]] = []
    for run_id, samples in runs.items():
        t, hs, landed, altitude, vx, vertical = (np.array(column) for column in zip(*samples))
        air = landed < 0.5
        for offset in offsets:
            speed = hs_td[run_id] if offset == 0.0 else float(np.interp(t_td[run_id] - offset, t[air], hs[air]))
            over[offset] += speed > LIMIT_HS
        last10 = air & (t > t_td[run_id] - 10.0)
        peak.append(float(hs[last10].max()))
        share.append(float(np.mean(hs[last10] > LIMIT_HS)))

        t, hs, altitude, vx, vertical = t[air], hs[air], altitude[air], vx[air], vertical[air]
        first = int(np.flatnonzero(altitude < NULL_BELOW_M)[0])  # the software starts nulling the drift here
        null_at.append(float(t[first]))
        null_before.append(float(t_td[run_id] - t[first]))
        null_speed.append(float(vx[first]))
        last_over = int(np.flatnonzero(hs > LIMIT_HS)[-1])  # the speed is under the limit from here to touchdown
        under_for.append(float(t_td[run_id] - t[last_over]))
        sink.append(float(-vertical[t > t[-1] - 5.0].mean()))
        fits.append(_swing_fit(t, vx))
        # every reversal of the downrange velocity after the null begins, and the largest speed between two
        sign = np.sign(vx[first:])
        flips = first + 1 + np.flatnonzero(sign[1:] != sign[:-1])
        edges = [*flips.tolist(), len(t)]
        turns.append([(float(t[a]), float(np.abs(vx[a:b]).max())) for a, b in zip(edges[:-1], edges[1:])])
    n = len(runs)
    reversals = min(len(entry) for entry in turns)
    return {
        "runs": n, "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "runs_over_limit_seconds_before_touchdown": [
            {"seconds_before": offset, "runs_over_limit": int(over[offset]), "of": n} for offset in offsets],
        "peak_speed_in_last_10s": summary(peak),
        "share_of_last_10s_over_limit": summary(share),
        "touchdown_time": summary(record.metrics["t_touchdown_s"]),
        "touchdown_horizontal_speed": summary(record.metrics["horizontal_speed_mps"]),
        "null_begins_below_m": NULL_BELOW_M,
        "null_begins_at_s": summary(null_at),
        "null_begins_seconds_before_touchdown": summary(null_before),
        "downrange_speed_when_the_null_begins": summary(null_speed),
        "swing": {key: summary([fit[key] for fit in fits]) for key in fits[0]},
        "reversals_before_touchdown": {"fewest": reversals, "most": max(len(entry) for entry in turns)},
        "reversal_times_s": [summary([entry[k][0] for entry in turns]) for k in range(reversals)],
        "largest_speed_after_each_reversal": [summary([entry[k][1] for entry in turns]) for k in range(reversals)],
        "under_the_limit_for_the_last_s": summary(under_for),
        "descent_rate_last_5s": summary(sink),
        "seconds_per_metre_at_that_rate": summary(1.0 / np.array(sink)),
    }  # fmt: skip


def _scaled_inputs(record: campaign.Campaign) -> tuple[list[str], np.ndarray]:
    """The dispersed inputs of a record, each scaled to [-1, 1] over its declared range."""
    ranges = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    names = list(ranges)
    columns = [2.0 * (record.params[name] - lo) / (hi - lo) - 1.0 for name, (lo, hi) in ranges.items()]
    return names, np.column_stack(columns)


def _linear_fit(record: campaign.Campaign, metric: str) -> dict:
    names, x = _scaled_inputs(record)
    y = record.metrics[metric]
    keep = np.isfinite(y)
    design = np.column_stack([np.ones(int(keep.sum())), x[keep]])
    beta, *_ = np.linalg.lstsq(design, y[keep], rcond=None)
    residual = y[keep] - design @ beta
    reach = float(np.abs(beta[1:]).sum())
    return {
        "runs": int(keep.sum()),
        "r_squared": float(1.0 - residual.var() / y[keep].var()),
        "residual_sd": float(residual.std(ddof=len(beta))),
        "intercept": float(beta[0]),
        "coefficients": dict(sorted(zip(names, map(float, beta[1:])), key=lambda item: -abs(item[1]))),
        "predicted_max_over_box": float(beta[0] + reach),
        "predicted_min_over_box": float(beta[0] - reach),
    }


def _predict(fit: dict, record: campaign.Campaign) -> np.ndarray:
    names, x = _scaled_inputs(record)
    return fit["intercept"] + x @ np.array([fit["coefficients"][name] for name in names])


def _fresh_test(fit: dict, record: campaign.Campaign, metric: str, limit: float) -> dict:
    """A fit made on one sample, tested on the valid runs of another it never saw."""
    y = record.metrics[metric]
    keep = np.isfinite(y)
    error = y[keep] - _predict(fit, record)[keep]
    largest = float(np.max(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    # how far the fit's worst point in the box is from the limit, in units of its own errors
    worst = fit["predicted_max_over_box"] if limit > fit["intercept"] else fit["predicted_min_over_box"]
    gap = abs(limit - worst)
    return {
        "runs": int(keep.sum()), "rmse": rmse, "largest_error": largest,
        "r_squared": float(1.0 - error.var() / y[keep].var()),
        "worst_prediction_in_box": float(worst), "gap_to_limit": float(gap),
        "gap_in_rmse": gap / rmse, "gap_in_largest_errors": gap / largest,
    }  # fmt: skip


def corners() -> dict:
    """Does the dispersion box contain a failure at the default gains? Its corners, flown."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_plans

    dev, flown = load("dev"), load("corners")
    speed, fuel = _linear_fit(dev, "horizontal_speed_mps"), _linear_fit(dev, "fuel_remaining_kg")
    declared = make_plans.REGISTRY["corners"]["corners"]
    # the ends declared before the corners were flown, against the signs of the fit
    agree = {}
    for label, fit, raises in (("fast", speed, True), ("dry", fuel, False)):
        wrong = [name for name, beta in fit["coefficients"].items()
                 if declared[label][name] != ("hi" if (beta > 0) == raises else "lo")]  # fmt: skip
        agree[label] = {"inputs": len(declared[label]), "ends_that_disagree_with_the_fit": wrong,
                        "their_coefficients": {name: fit["coefficients"][name] for name in wrong}}  # fmt: skip
    labels = flown.meta["corner"]
    hs, fl = flown.metrics["horizontal_speed_mps"], flown.metrics["fuel_remaining_kg"]
    predicted_hs, predicted_fl = _predict(speed, flown), _predict(fuel, flown)
    named = {}
    for label in ("fast", "fast_mirror", "dry", "dry_mirror"):
        i = labels.index(label)
        named[label] = {
            "state": flown.state[i],
            "horizontal_speed": float(hs[i]), "horizontal_speed_predicted": float(predicted_hs[i]),
            "fuel_remaining": float(fl[i]), "fuel_remaining_predicted": float(predicted_fl[i]),
            "touchdown_speed": float(flown.metrics["touchdown_speed_mps"][i]),
            "upright_dot": float(flown.metrics["upright_dot"][i]),
            "t_touchdown_s": float(flown.metrics["t_touchdown_s"][i]),
        }  # fmt: skip
    factorial = np.array([label.startswith("factorial_") for label in labels])
    worst = int(np.nanargmax(np.where(factorial, hs, -np.inf)))
    fresh = {}
    if have("certify"):
        unseen = load("certify")
        fresh = {"horizontal_speed": _fresh_test(speed, unseen, "horizontal_speed_mps", LIMIT_HS),
                 "fuel_remaining": _fresh_test(fuel, unseen, "fuel_remaining_kg", 0.0)}  # fmt: skip
    return {
        "fit_from": "dev",
        "horizontal_speed_fit": speed,
        "fuel_remaining_fit": fuel,
        "fit_tested_on_certify": fresh,
        "declared_ends": agree,
        "flown": {
            "runs": flown.planned, "pass": flown.passes, "fail": flown.failures, "unaccounted": flown.unaccounted,
            "horizontal_speed": summary(hs), "fuel_remaining": summary(fl),
            "touchdown_speed": summary(flown.metrics["touchdown_speed_mps"]),
            "upright_dot": summary(flown.metrics["upright_dot"]),
            "largest_fraction_of_speed_limit_used": float(np.nanmax(hs) / LIMIT_HS),
            "largest_error_of_the_fit_horizontal_speed": float(np.nanmax(np.abs(hs - predicted_hs))),
            "largest_error_of_the_fit_fuel_remaining": float(np.nanmax(np.abs(fl - predicted_fl))),
        },
        "named_corners": named,
        "factorial": {
            "runs": int(factorial.sum()), "pass": int(np.sum(flown.outcomes()[factorial])),
            "fastest": {"corner": labels[worst], "horizontal_speed": float(hs[worst]),
                        "predicted": float(predicted_hs[worst])},
            "horizontal_speed": summary(hs[factorial]),
        },
    }  # fmt: skip


def traced() -> dict:
    """Traced re-flights against the untraced records of the same plans: did tracing change anything?"""
    physical = ["horizontal_speed_mps", "touchdown_speed_mps", "fuel_remaining_kg", "td_x_m",
                "td_y_m", "t_touchdown_s", "upright_dot"]  # fmt: skip
    out = {}
    for again, first in (("terminal", "replay_w12_a"), ("stock_traced", "stock"), ("gainbox_traced", "gainbox")):
        if not have(again, first):
            continue
        a, b = load(first), load(again)
        differing = set()
        for metric in physical:
            differing |= set(np.flatnonzero(_raw_metric(first, metric) != _raw_metric(again, metric)).tolist())
        out[again] = {
            "same_plan": a.plan_sha256 == b.plan_sha256, "runs": b.planned,
            "pass": b.passes, "fail": b.failures, "unaccounted": b.unaccounted,
            "untraced_record": first, "untraced_pass": a.passes, "untraced_fail": a.failures,
            "untraced_unaccounted": a.unaccounted,
            "runs_with_a_different_outcome": int(np.sum(np.array(a.state) != np.array(b.state))),
            "runs_differing_in_any_recorded_quantity": len(differing),
            "largest_horizontal_speed_difference": float(np.max(np.abs(
                _raw_metric(first, "horizontal_speed_mps") - _raw_metric(again, "horizontal_speed_mps")))),
        }  # fmt: skip
    return out


def hooks() -> dict:
    """The certificate as a post_campaign hook: what `elodin monte-carlo run` returned."""
    out = {}
    for name in ("hook_pass", "hook_short"):
        directory = RESULTS / name
        if not (directory / "exit_code.txt").exists():
            continue
        entry = {"elodin_exit_code": int((directory / "exit_code.txt").read_text().strip())}
        if (directory / "certificate.json").exists():
            cert = json.loads((directory / "certificate.json").read_text())
            entry.update(runs=cert["record"]["runs_in_record"], passed=cert["record"]["pass"],
                         fail=cert["record"]["fail"], unaccounted=cert["record"]["unaccounted"],
                         gate_claim=cert["gate"]["claim"], gate_verdict=cert["gate"]["verdict"],
                         lower_bound=cert["fixed_size_reading"]["lower_bound"])  # fmt: skip
        out[name] = entry
    return out


def inventory() -> dict:
    """Every record under results/: how many descents it holds and how they are accounted for."""
    rows = []
    for results in sorted(RESULTS.rglob("results.csv")):
        directory = results.parent
        if not (directory / "plan.csv").exists():
            continue
        record = campaign.load(directory, repairs=False)
        settings = directory / "summary.json"
        rows.append({"record": directory.relative_to(RESULTS).as_posix(), "runs": record.planned,
                     "rows_with_a_result": record.planned - sum(why == "no result row" for why in record.reason),
                     "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
                     "runs_with_a_timed_out_exchange": sum(why.startswith("udp_timeouts") for why in record.reason),
                     "workers": json.loads(settings.read_text())["workers"] if settings.exists() else None,
                     "plan_sha256": record.plan_sha256[:16]})  # fmt: skip
    at_12 = [row for row in rows if row["workers"] == 12]
    return {
        "records": rows,
        "campaigns": sum("/" not in row["record"] for row in rows),
        "descents_flown": sum(row["rows_with_a_result"] for row in rows),
        "flown_at_12_workers": sum(row["rows_with_a_result"] for row in at_12),
        "timed_out_at_12_workers": sum(row["runs_with_a_timed_out_exchange"] for row in at_12),
    }


def corner_walks() -> dict:
    """Greedy walks over the corners of the box (scripts/corner_search.py): where each one stopped."""
    out = {}
    for name in ("corner_walk_fast", "corner_walk_dry"):
        path = RESULTS / name / "walk.json"
        if not path.exists():
            continue
        walk = json.loads(path.read_text())
        metric = walk["metric"]
        states = {"pass": 0, "fail": 0, "unaccounted": 0}
        for step in sorted(p for p in (RESULTS / name).iterdir() if (p / "results.csv").exists()):
            flown = campaign.load(step)
            states["pass"] += flown.passes
            states["fail"] += flown.failures
            states["unaccounted"] += flown.unaccounted
        out[name] = {
            "start": walk["start"], "metric": metric, "seek": walk["seek"],
            "flights": walk["flights"], **states,
            "steps_taken": walk["steps_taken"],
            "stopped_at_a_local_worst_case": walk["stopped_at_a_local_worst_case"],
            "start_value": walk["walk"][0][metric], "worst_value": walk["worst_value"],
            "inputs_changed": [entry["changed"] for entry in walk["walk"][1:] if entry.get("moved")],
            "worst_corner": walk["worst_corner"],
        }  # fmt: skip
    return out


def _prediction(name: str) -> dict:
    """What scripts/predict.py wrote down before the campaign ran."""
    return json.loads((ROOT / "campaigns" / name / "prediction.json").read_text(encoding="utf-8"))


def _altimeter_levels(record: campaign.Campaign) -> list[dict]:
    """One row per altimeter error: how the same descents landed with it."""
    bias = np.array([float(x) for x in record.meta["altimeter_bias_m"]])
    ok, valid = record.outcomes(), record.valid()
    if not np.array_equal(record.metrics["altimeter_bias_m"][valid], bias[valid]):
        raise ValueError("a run reports an altimeter error other than the one its plan row asks for")
    speed, when = record.metrics["horizontal_speed_mps"], record.metrics["t_touchdown_s"]
    down, upright = record.metrics["touchdown_speed_mps"], record.metrics["upright_dot"]
    rows = []
    for level in sorted(set(bias.tolist())):
        mask = (bias == level) & valid
        rows.append({
            "altimeter_bias_m": level, "of": int((bias == level).sum()),
            "pass": int(ok[mask].sum()), "fail": int((~ok[mask]).sum()),
            "unaccounted": int(((bias == level) & ~valid).sum()),
            "too_fast_horizontally": int((speed[mask] > LIMIT_HS).sum()),
            "too_fast_down": int((down[mask] > 3.0).sum()),
            "tilted": int((upright[mask] < 0.94).sum()),
            "out_of_propellant": int((record.metrics["fuel_remaining_kg"][mask] <= 0.0).sum()),
            "did_not_land": int((when[mask] < 0.0).sum()),
            "horizontal_speed": summary(speed[mask]), "touchdown_time": summary(when[mask]),
            "touchdown_speed": summary(down[mask]), "upright_dot": summary(upright[mask]),
        })  # fmt: skip
    return rows


def _tolerated(rows: list[dict]) -> dict:
    """The run of tested errors around zero at which every descent lands."""
    levels = [row["altimeter_bias_m"] for row in rows]
    clean = [row["pass"] == row["of"] for row in rows]
    zero = levels.index(0.0)
    low = high = zero
    while low > 0 and clean[low - 1]:
        low -= 1
    while high < len(rows) - 1 and clean[high + 1]:
        high += 1
    return {
        "every_descent_lands_from_m": levels[low], "to_m": levels[high],
        "lowest_error_tested_m": levels[0], "highest_error_tested_m": levels[-1],
        "first_error_above_with_a_failure_m": levels[high + 1] if high < len(rows) - 1 else None,
        "first_error_below_with_a_failure_m": levels[low - 1] if low > 0 else None,
        "errors_at_which_every_descent_fails_m": [row["altimeter_bias_m"] for row in rows if row["pass"] == 0],
        "errors_with_mixed_outcomes_m": [row["altimeter_bias_m"] for row in rows if 0 < row["pass"] < row["of"]],
    }


def altimeter() -> dict:
    """An error in the altitude the flight software is told, default design: forecast against flight."""
    record, forecast = load("altimeter"), _prediction("altimeter")
    rows = _altimeter_levels(record)
    bias = np.array([float(x) for x in record.meta["altimeter_bias_m"]])
    flight = np.array([int(x) for x in record.meta["flight"]])
    ok = record.outcomes()
    speed, when = record.metrics["horizontal_speed_mps"], record.metrics["t_touchdown_s"]
    flights_called, flights_right, mixed_called, mixed_right, missed = 0, 0, 0, 0, []
    zero = np.flatnonzero(bias == 0.0)[np.argsort(flight[bias == 0.0])]  # the error-free flights, in flight order
    for row, told in zip(rows, forecast["levels"], strict=True):
        if row["altimeter_bias_m"] != told["altimeter_bias_m"]:
            raise ValueError("the forecast and the record list different errors")
        mask = bias == row["altimeter_bias_m"]
        order = np.argsort(flight[mask])
        guess = np.array(told["per_flight_horizontal_speed_mps"])
        error = speed[mask][order] - guess
        called = (guess <= LIMIT_HS) == ok[mask][order]
        right = int(called.sum())
        if 0 < row["pass"] < row["of"]:  # an error at which some descents land and some do not
            mixed_called += int(mask.sum())
            mixed_right += right
        missed += [{"altimeter_bias_m": row["altimeter_bias_m"], "flight": int(flight[mask][order][i]),
                    "forecast_horizontal_speed_mps": float(guess[i]), "flown_horizontal_speed_mps": float(speed[mask][order][i])}
                   for i in np.flatnonzero(~called)]  # fmt: skip
        row.update(
            touchdown_time_change=summary(when[mask][order] - when[zero]),
            horizontal_speed_change=summary(speed[mask][order] - speed[zero]),
            forecast_fail=told["predicted_failures"],
            forecast_horizontal_speed_median=told["predicted_horizontal_speed_mps"]["median"],
            forecast_touchdown_time_median=told["predicted_t_touchdown_s"]["median"],
            forecast_method="traces" if row["altimeter_bias_m"] > 0 else ("record" if row["altimeter_bias_m"] == 0 else "extrapolation"),
            flights_whose_outcome_was_forecast=right,
            forecast_error_horizontal_speed={"rms": float(np.sqrt(np.mean(error**2))), "largest": float(np.max(np.abs(error)))},
        )  # fmt: skip
        if row["altimeter_bias_m"] != 0.0:
            flights_called += int(mask.sum())
            flights_right += right

    base = load("replay_w12_a")  # the same 48 descents, flown before the altimeter error existed in the code
    differing = set()
    for metric in (m for m in base.metrics if m in record.metrics):
        differing |= set(np.flatnonzero(record.metrics[metric][zero] != base.metrics[metric]).tolist())

    levels = np.array([row["altimeter_bias_m"] for row in rows])
    median_time = np.array([row["touchdown_time"]["median"] for row in rows])
    near = np.abs(levels) <= 2.0
    seconds_per_metre = float(np.polyfit(levels[near], median_time[near], 1)[0])
    share = np.array([row["pass"] / row["of"] for row in rows])
    grid = np.linspace(levels[0], levels[-1], 32001)
    curve = np.interp(grid, levels, share)  # the share that lands, joined by straight lines between tested errors

    def rate(sd: float) -> float:
        density = np.exp(-0.5 * (grid / sd) ** 2)
        return float((curve * density).sum() / density.sum())

    # an illustration: nobody has said how large the error is
    what_if = [{"error_sd_m": sd, "landing_rate": rate(sd),
                "share_of_errors_inside_the_tested_range": math.erf(levels[-1] / sd / math.sqrt(2.0))}
               for sd in (0.1, 0.2, 0.25, 0.3, 0.5, 1.0, 2.0)]  # fmt: skip
    fine = np.round(np.arange(0.01, 2.0001, 0.01), 2)
    keeps = {str(claim): float(max(sd for sd in fine if rate(float(sd)) >= claim)) for claim in (0.99, 0.999)}

    def worst(side: str) -> dict:
        """How far the forecast was from the flight, over the errors forecast one way."""
        chosen = [row for row in rows if row["forecast_method"] == side]
        return {
            "errors": len(chosen),
            "largest_rms_error_horizontal_speed": max(row["forecast_error_horizontal_speed"]["rms"] for row in chosen),
            "largest_error_horizontal_speed": max(row["forecast_error_horizontal_speed"]["largest"] for row in chosen),
            "largest_error_median_touchdown_time_s": max(
                abs(row["forecast_touchdown_time_median"] - row["touchdown_time"]["median"]) for row in chosen),
        }  # fmt: skip

    failed = record.valid() & ~ok
    other_limit = ((record.metrics["touchdown_speed_mps"] > 3.0) | (record.metrics["upright_dot"] < 0.94)
                   | (record.metrics["fuel_remaining_kg"] <= 0.0) | (when < 0.0))  # fmt: skip
    settings = json.loads((RESULTS / "altimeter" / "summary.json").read_text())
    return {
        "workers": settings["workers"], "wall_minutes": settings["wall_ms"] / 60000.0,
        "flights": int(len(set(flight.tolist()))), "levels_tested": len(rows), "runs": record.planned,
        "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "reflown_rows": len([entry for entry in record.repairs if entry["used"]]),
        "levels": rows, "tolerated": _tolerated(rows),
        "error_free_level_against_replay_w12_a": {
            "runs": int(zero.size), "runs_differing_in_any_recorded_quantity": len(differing)},
        "touchdown_moves_s_per_metre": seconds_per_metre,
        "failures_too_fast_horizontally": int((speed[failed] > LIMIT_HS).sum()),
        "failures_on_any_other_limit": int(other_limit[failed].sum()),
        "forecast": {
            "levels_with_the_forecast_failure_count": int(sum(row["forecast_fail"] == row["fail"] for row in rows)),
            "levels": len(rows),
            "flights_forecast": flights_called, "flights_forecast_right": flights_right,
            "flights_at_errors_with_mixed_outcomes": mixed_called, "of_those_forecast_right": mixed_right,
            "flights_missed": missed,
            "misses_furthest_from_the_limit_mps": max(
                (max(abs(m["forecast_horizontal_speed_mps"] - LIMIT_HS), abs(m["flown_horizontal_speed_mps"] - LIMIT_HS))
                 for m in missed), default=None),
            "read_from_traces": worst("traces"), "extrapolated": worst("extrapolation"),
            "largest_miss_in_failures": max(abs(row["forecast_fail"] - row["fail"]) for row in rows),
            "levels_missed": [{"altimeter_bias_m": row["altimeter_bias_m"], "forecast_fail": row["forecast_fail"],
                               "fail": row["fail"], "method": row["forecast_method"]}
                              for row in rows if row["forecast_fail"] != row["fail"]],
        },
        "landing_rate_if_the_error_were_normal": what_if,
        "largest_error_sd_m_that_keeps_the_landing_rate": keeps,
    }  # fmt: skip


def altimeter_damped() -> dict:
    """The same errors on the design with the attitude gain raised to 0.050."""
    record, forecast = load("altimeter_damped"), _prediction("altimeter_damped")
    rows = _altimeter_levels(record)
    by_level = {row["altimeter_bias_m"]: row for row in rows}
    expected = forecast["expectation"]
    low, high = expected["fails_somewhere_between_m"]
    return {
        "runs": record.planned, "pass": record.passes, "fail": record.failures,
        "unaccounted": record.unaccounted, "levels": rows, "tolerated": _tolerated(rows),
        "expectation": {
            "passes_at_m": {str(level): by_level[level]["pass"] == by_level[level]["of"] for level in expected["passes_at_m"]},
            "fails_somewhere_between_m": [low, high],
            "failures_between": int(sum(row["fail"] for row in rows if low <= row["altimeter_bias_m"] <= high)),
        },
    }  # fmt: skip


def rate_and_gain() -> dict:
    """The edge of the attitude-gain sweep, flown again at the documented guidance rate."""
    slow, fast, forecast = load("cliff"), load("cliff_24hz"), _prediction("cliff_24hz")

    def keys(record):
        return list(zip(np.round(record.params["attitude_gain"], 6).tolist(), [int(x) for x in record.meta["flight"]]))

    index = {key: i for i, key in enumerate(keys(slow))}
    twin = np.array([index[key] for key in keys(fast)])
    for name in slow.params:  # the same descent, row for row
        if not np.array_equal(slow.params[name][twin], fast.params[name]):
            raise ValueError(f"cliff_24hz does not fly rows of the cliff plan ({name})")
    gain = fast.params["attitude_gain"]
    hs_fast, hs_slow = fast.metrics["horizontal_speed_mps"], slow.metrics["horizontal_speed_mps"][twin]
    ok_fast, ok_slow = fast.outcomes(), slow.outcomes()[twin]
    rows = []
    for told in forecast["levels"]:
        mask = np.isclose(gain, told["attitude_gain"])
        rows.append({
            "attitude_gain": told["attitude_gain"], "of": int(mask.sum()),
            "pass_at_8hz": int(ok_slow[mask].sum()), "pass_at_24hz": int(ok_fast[mask].sum()),
            "forecast_pass_at_24hz": told["predicted_passes"], "forecast_range": told["predicted_passes_range"],
            "horizontal_speed_at_8hz": summary(hs_slow[mask]), "horizontal_speed_at_24hz": summary(hs_fast[mask]),
            "paired_change": summary(hs_fast[mask] - hs_slow[mask]),
        })  # fmt: skip
    gains = np.array([row["attitude_gain"] for row in rows])

    def crossing(key: str) -> float | None:
        median = np.array([row[key]["median"] for row in rows])
        above = np.flatnonzero(median > LIMIT_HS)
        if above.size == 0 or above[-1] == len(rows) - 1:
            return None
        k = above[-1]
        return float(np.interp(LIMIT_HS, median[[k + 1, k]], gains[[k + 1, k]]))

    return {
        "runs": fast.planned, "pass": fast.passes, "fail": fast.failures, "unaccounted": fast.unaccounted,
        "exchanges_per_run": summary(fast.metrics["udp_exchanges"]),
        "levels": rows,
        "gain_where_median_speed_meets_limit_at_8hz": crossing("horizontal_speed_at_8hz"),
        "gain_where_median_speed_meets_limit_at_24hz": crossing("horizontal_speed_at_24hz"),
        "descents_that_fail_at_8hz_and_land_at_24hz": int((~ok_slow & ok_fast).sum()),
        "descents_that_land_at_8hz_and_fail_at_24hz": int((ok_slow & ~ok_fast).sum()),
        "paired_change_all_levels": summary(hs_fast - hs_slow),
        "forecast_change": forecast["change_in_touchdown_speed_at_default_gains_mps"]["median"],
    }  # fmt: skip


def fourteenth() -> dict:
    """The certification population with one input added, a drawn altimeter error: forecast, flight, certificate."""
    record, forecast = load("fourteenth"), _prediction("fourteenth")
    claim = certificate.load_claim(ROOT / "campaigns" / "fourteenth" / "claim.toml")
    cert = certificate.build(record, claim)
    certificate.write(cert, RESULTS / "fourteenth")
    drawn = np.array([float(x) for x in record.meta["altimeter_bias_m"]])
    valid, ok = record.valid(), record.outcomes()
    # a drawn error has 17 digits; the runner hands it on with 16, so compare to a picometre, not to the bit
    applied_off = float(np.abs(record.metrics["altimeter_bias_m"][valid] - drawn[valid]).max())
    if applied_off > 1e-12:
        raise ValueError("a run reports an altimeter error other than the one its plan row asks for")
    speed = record.metrics["horizontal_speed_mps"]
    guess = np.array(forecast["per_row_horizontal_speed_mps"])
    usable = valid & (drawn > forecast["speed_forecast_holds_for_error_above_m"])
    error = speed[usable] - guess[usable]
    bands = []
    for told in forecast["by_error"]:
        low = -np.inf if told["error_above_m"] is None else told["error_above_m"]
        high = np.inf if told["up_to_m"] is None else told["up_to_m"]
        rows = (drawn > low) & (drawn <= high)
        bands.append({"error_above_m": told["error_above_m"], "up_to_m": told["up_to_m"], "rows": int(rows.sum()),
                      "fail": int((~ok[rows & valid]).sum()), "forecast_fail": told["predicted_failures"],
                      "unaccounted": int((rows & ~valid).sum())})  # fmt: skip
    failed = valid & ~ok
    other = forecast["second_method"]
    settings = json.loads((RESULTS / "fourteenth" / "summary.json").read_text())
    return {
        "certificate": cert,
        "error_sd_m": forecast["error_sd_m"],
        "runs": record.planned, "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "reflown_rows": len([entry for entry in record.repairs if entry["used"]]),
        "landing_share": record.passes / record.planned,
        "drawn_error": summary(drawn),
        "rows_with_an_error_above_one_sd": int((drawn > forecast["error_sd_m"]).sum()),
        "rows_expected_above_one_sd": record.planned * 0.5 * math.erfc(1.0 / math.sqrt(2.0)),
        "first_failures_at_plan_rows": (np.flatnonzero(valid & ~ok)[:3] + 1).tolist(),
        "largest_difference_between_drawn_and_applied_error_m": applied_off,
        "failures_too_fast_horizontally": int((speed[failed] > LIMIT_HS).sum()),
        "failures_on_any_other_limit": int(((record.metrics["touchdown_speed_mps"][failed] > 3.0)
                                            | (record.metrics["upright_dot"][failed] < 0.94)
                                            | (record.metrics["fuel_remaining_kg"][failed] <= 0.0)
                                            | (record.metrics["t_touchdown_s"][failed] < 0.0)).sum()),
        "smallest_error_that_failed_m": float(drawn[failed].min()) if failed.any() else None,
        "largest_error_that_landed_m": float(drawn[valid & ok].max()),
        "by_error": bands,
        "forecast": {
            "fail": forecast["predicted_failures"], "landing_share": forecast["predicted_landing_share"],
            "rows_whose_outcome_was_forecast": int(((guess <= LIMIT_HS) == ok)[valid].sum()), "rows": int(valid.sum()),
            "forecast_fail_but_landed": int(((guess > LIMIT_HS) & ok & valid).sum()),
            "forecast_land_but_failed": int(((guess <= LIMIT_HS) & ~ok & valid).sum()),
            "speed_error": {"rows": int(usable.sum()), "rms": float(np.sqrt(np.mean(error**2))),
                            "largest": float(np.max(np.abs(error))), "mean": float(error.mean())},
            "second_method_expected_fail": other["expected_failures_in_this_plan"],
            "second_method_sd": other["sd_if_rows_were_independent_coin_flips"],
            "second_method_population_landing_rate": other["landing_rate_of_the_population"],
        },
        "horizontal_speed": summary(speed[valid]), "touchdown_time": summary(record.metrics["t_touchdown_s"][valid]),
        "workers": settings["workers"], "wall_minutes": settings["wall_ms"] / 60000.0,
    }  # fmt: skip


def landing_radar_record() -> dict:
    """What Apollo 11's landing-radar record pins about the altitude error (analysis/landing_radar.py)."""
    import landing_radar  # noqa: E402

    return landing_radar.summary()


def _first_run(name: str) -> dict:
    """How the record stood before any re-flight, and why rows were re-flown."""
    first = campaign.load(RESULTS / name, repairs=False)
    reasons: dict[str, int] = {}
    for why in first.reason:
        if why:
            key = why.split(" = ")[0]
            reasons[key] = reasons.get(key, 0) + 1
    with (RESULTS / name / "results.csv").open(newline="") as handle:
        silent = [row for row in csv.DictReader(handle) if row.get("udp_exchanges") and float(row["udp_exchanges"]) == 0.0]
    return {"pass": first.passes, "fail": first.failures, "unaccounted": first.unaccounted, "why_unaccounted": reasons,
            "runs_with_no_exchange": {"runs": len(silent), "scored_pass_by_the_runner": sum(row["passed"] == "true" for row in silent),
                                      "workers": sorted({int(row["worker_id"]) for row in silent})}}  # fmt: skip


def _against_error_free(record: campaign.Campaign, rows: np.ndarray) -> dict:
    """The same descents in results/replay_w12_a, flown with no altimeter error."""
    base = load("replay_w12_a")
    flight = np.array([int(x) for x in record.meta["flight"]])[rows]
    out = {}
    for metric, key in (("horizontal_speed_mps", "speed_change_mps"), ("t_touchdown_s", "touchdown_shift_s"),
                        ("fuel_remaining_kg", "propellant_change_kg"), ("t_throttle_down_s", "throttle_down_shift_s")):
        out[key] = summary(record.metrics[metric][rows] - base.metrics[metric][flight])
    # the sim's altitude against the example's reference, RMS over the whole descent (traj_rmse)
    out["altitude_rms_from_reference_m"] = {"with_the_error": summary(record.metrics["traj_rmse_m"][rows]),
                                            "without": summary(base.metrics["traj_rmse_m"][flight])}
    # when guidance first commands the engine below its fixed throttle point
    first, before = record.metrics["t_throttle_down_s"][rows], base.metrics["t_throttle_down_s"][flight]
    out["first_throttle_down"] = {"earlier_by_over_5_s": int((first < before - 5.0).sum()),
                                  "later_by_over_5_s": int((first > before + 5.0).sum()),
                                  "now_in_the_first_second": int(((first < 1.0) & (before >= 1.0)).sum())}
    return out  # fmt: skip


def _replay_level(record: campaign.Campaign, rows: np.ndarray, forecast: dict) -> dict:
    ok, valid = record.outcomes(), record.valid()
    speed = record.metrics["horizontal_speed_mps"][rows]
    guess = np.array(forecast["per_flight_horizontal_speed_mps"])
    miss = speed - guess
    return {
        "runs": int(rows.size), "pass": int((ok[rows] & valid[rows]).sum()), "fail": int((~ok[rows] & valid[rows]).sum()),
        "unaccounted": int((~valid[rows]).sum()),
        "forecast_fail": forecast["predicted_failures"],
        "rows_whose_outcome_was_forecast": int(((guess <= LIMIT_HS) == ok[rows]).sum()),
        "horizontal_speed": summary(speed), "forecast_horizontal_speed": summary(guess),
        "speed_error": {"rms": float(np.sqrt(np.mean(miss**2))), "largest": float(np.max(np.abs(miss)))},
        "fastest_touchdown_mps": float(speed.max()),
        "rows_within_0_05_mps_of_the_limit": int((np.abs(speed - LIMIT_HS) < 0.05).sum()),
        "forecast_touchdown_shift_s": forecast["touchdown_shift_s"],
        **_against_error_free(record, rows),
    }  # fmt: skip


def altimeter_replays() -> dict:
    """Apollo 11's own altitude errors, and a radar at its specification, flown through the example."""
    out = {}
    for name in ("radar_replay", "lockon_replay"):
        record, forecast = load(name), _prediction(name)
        profile = np.array(record.meta["altimeter_profile"])
        levels = {}
        for told in forecast["levels"]:
            rows = np.flatnonzero(profile == told["altimeter_profile"])
            levels[told["altimeter_profile"]] = {"error_m": told["error_m"], **_replay_level(record, rows, told)}
        out[name] = {"runs": record.planned, "pass": record.passes, "fail": record.failures,
                     "unaccounted": record.unaccounted, "first_run": _first_run(name),
                     "reflown_rows": len([entry for entry in record.repairs if entry["used"]]), "levels": levels}  # fmt: skip
    record, forecast = load("spec_noise"), _prediction("spec_noise")
    rows = np.arange(record.planned)
    fails = record.failures + record.unaccounted
    out["spec_noise"] = {
        "runs": record.planned, "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "first_run": _first_run("spec_noise"), "reflown_rows": len([entry for entry in record.repairs if entry["used"]]),
        "descents": len(set(record.meta["flight"])), "noise_draws_per_descent": len(set(record.meta["draw"])),
        "sigma_m": forecast["sigma_m"],
        # the 192 rows are 48 descents x 4 noise draws, so this treats them as if independent
        "failure_rate_upper_bound_95": 1.0 - binomial.lower_bound(record.passes, record.planned, ALPHA) if fails == 0 else None,
        # ... and this counts a descent, with its four draws, as one unit
        "failure_rate_upper_bound_95_by_descent": (
            1.0 - binomial.lower_bound(len(set(record.meta["flight"])), len(set(record.meta["flight"])), ALPHA)
            if fails == 0 else None),
        **_replay_level(record, rows, forecast),
    }  # fmt: skip
    if have("fourteenth"):
        constant = load("fourteenth")
        out["constant_error_of_the_same_size"] = {
            "campaign": "fourteenth", "error_sd_m": 0.5, "runs": constant.planned, "fail": constant.failures,
            "failure_share": constant.failures / constant.planned,
            "failure_rate_at_least_95": 1.0 - binomial.upper_bound(constant.passes, constant.planned, ALPHA),
        }  # fmt: skip
    return out


def _markov_series(seed: int, every_s: float, tau_s: float) -> np.ndarray:
    """apollo/main.py's noise for one row, in standard deviations."""
    z = np.random.default_rng(seed).standard_normal(4096)
    rho = 0.0 if tau_s <= 0.0 else math.exp(-every_s / tau_s)
    for k in range(1, z.size):
        z[k] = rho * z[k - 1] + math.sqrt(1.0 - rho * rho) * z[k]
    return z


def persistence() -> dict:
    """One size of altimeter error at five durations, on the same descents and noise (campaigns/persistence)."""
    record, forecast = load("persistence"), _prediction("persistence")
    base = load("replay_w12_a")
    tau = np.array([float(x) for x in record.meta["altimeter_noise_tau_s"]])
    flight = np.array([int(x) for x in record.meta["flight"]])
    draw = np.array([int(x) for x in record.meta["draw"]])
    ok, valid = record.outcomes(), record.valid()
    speed, t_td = record.metrics["horizontal_speed_mps"], record.metrics["t_touchdown_s"]
    # What each run applied (its result.json, kept by scripts/collect_result_fields.py),
    # against its plan row: the seed, the standard deviation, the persistence per reading,
    # and the error at the last exchange, in the noise window at touchdown or the one before.
    def result_fields(directory: Path) -> dict[str, dict[str, str]]:
        with (directory / "result_fields.csv").open(newline="") as handle:
            return {row["run_id"]: row for row in csv.DictReader(handle)}

    fields = result_fields(RESULTS / "persistence")
    for entry in record.repairs:
        if entry["used"]:  # the row's result is the re-flight's
            fields[entry["run_id"]] = result_fields(RESULTS / "persistence" / entry["source"])[entry["run_id"]]
    sd = np.array([float(x) for x in record.meta["altimeter_noise_sd_m"]])
    every = np.array([float(x) for x in record.meta["altimeter_noise_every_s"]])
    seeds = np.array([int(x) for x in record.meta["altimeter_noise_seed"]])
    off, mismatched = [], 0
    for i in np.flatnonzero(valid):
        row = fields[record.run_ids[i]]
        series = _markov_series(int(seeds[i]), float(every[i]), float(tau[i])) * sd[i]
        rho = 0.0 if tau[i] <= 0.0 else math.exp(-every[i] / tau[i])
        mismatched += (float(row["altimeter_noise_seed"]) != seeds[i] or float(row["altimeter_noise_sd"]) != sd[i]
                       or abs(float(row["altimeter_noise_rho"]) - rho) > 1e-12)  # fmt: skip
        windows = {int((t_td[i] - 0.125) // every[i]), int(t_td[i] // every[i])}
        off.append(min(abs(series[w] - float(row["altimeter_error_last"])) for w in windows))
    constant = tau == np.inf
    unit = {(int(f), int(d)): bool(o) for f, d, o, c in zip(flight, draw, ok & valid, constant) if c}
    levels = []
    for told in forecast["levels"]:
        rows = np.flatnonzero(tau == float(told["altimeter_noise_tau_s"]))
        guess = np.array(told["per_flight_horizontal_speed_mps"])
        miss = speed[rows] - guess
        passes = int((ok[rows] & valid[rows]).sum())
        failed = rows[~ok[rows] & valid[rows]]
        here = [bool(ok[i] and valid[i]) for i in rows]
        then = [unit[(int(flight[i]), int(draw[i]))] for i in rows]
        levels.append({
            "altimeter_noise_tau_s": told["altimeter_noise_tau_s"], "per_reading_persistence": told["per_reading_persistence"],
            "runs": int(rows.size), "pass": passes, "fail": int(failed.size), "unaccounted": int((~valid[rows]).sum()),
            "forecast_fail": told["predicted_failures"],
            "rows_whose_outcome_was_forecast": int(((guess <= LIMIT_HS) == ok[rows]).sum()),
            "speed_error": {"rms": float(np.sqrt(np.mean(miss**2))), "largest": float(np.max(np.abs(miss)))},
            "failure_rate_95": {"at_least": 1.0 - binomial.upper_bound(passes, int(rows.size), ALPHA),
                                "at_most": 1.0 - binomial.lower_bound(passes, int(rows.size), ALPHA)},
            "descents_with_a_failure": len(set(flight[failed].tolist())),
            "fail_here_but_land_with_the_constant": sum((not h) and t for h, t in zip(here, then)),
            "land_here_but_fail_with_the_constant": sum(h and (not t) for h, t in zip(here, then)),
            "horizontal_speed": summary(speed[rows]), "fastest_touchdown_mps": float(speed[rows].max()),
            "touchdown_shift_s": summary(t_td[rows] - base.metrics["t_touchdown_s"][flight[rows]]),
        })  # fmt: skip
    descents = len(set(flight.tolist()))
    failed = valid & ~ok
    return {
        "runs": record.planned, "pass": record.passes, "fail": record.failures, "unaccounted": record.unaccounted,
        "first_run": _first_run("persistence"), "reflown_rows": len([entry for entry in record.repairs if entry["used"]]),
        "descents": descents, "noise_draws_per_descent": len(set(draw.tolist())),
        "error_sd_m": float(sd[0]), "reading_every_s": float(every[0]),
        "rows_whose_outcome_was_forecast": sum(level["rows_whose_outcome_was_forecast"] for level in levels),
        "failures_too_fast_horizontally": int((speed[failed] > LIMIT_HS).sum()),
        "failures_on_any_other_limit": int(((record.metrics["touchdown_speed_mps"][failed] > 3.0)
                                            | (record.metrics["upright_dot"][failed] < 0.94)
                                            | (record.metrics["fuel_remaining_kg"][failed] <= 0.0)
                                            | (t_td[failed] < 0.0)).sum()),
        "runs_whose_noise_settings_differ_from_the_plan": mismatched,
        "largest_difference_between_planned_and_applied_error_m": float(max(off)) if off else None,
        # with no failure at a level, the descent as the unit (its draws together)
        "failure_rate_upper_bound_95_by_descent_when_none_fails": 1.0 - binomial.lower_bound(descents, descents, ALPHA),
        "forecast_constant_level_from_the_flown_sweep": forecast["constant_level_from_the_flown_sweep"]["predicted_failures"],
        "model_check_on_the_flown_constant_sweep": forecast["model_check_on_the_flown_constant_sweep"]["outcomes_given_back"],
        "levels": levels,
        "workers": json.loads((RESULTS / "persistence" / "summary.json").read_text())["workers"],
        "wall_minutes": json.loads((RESULTS / "persistence" / "summary.json").read_text())["wall_ms"] / 60000.0,
    }  # fmt: skip


# --------------------------------------------------------------------------------------
SECTIONS = [
    ("planning", planning, ()),
    ("stock", stock, ("stock", "upstream_stock")),
    ("gainbox", gainbox, ("gainbox",)),
    ("hypercubes", hypercubes, ("hypercubes",)),
    ("cliff", cliff, ("cliff",)),
    ("replay", replay, ("replay_w12_a", "replay_w04", "replay_w12_b", "replay_w24")),
    ("guidance_rate", guidance_rate, ("replay_w12_a", "replay_24hz")),
    ("development", development, ("dev",)),
    ("certify", certify, ("certify",)),
    ("comparisons", comparisons, ("ab_stock",)),
    ("gates", gates, ()),
    ("fidelity", fidelity, ("nominal",)),
    ("terminal", terminal, ("terminal",)),
    ("corners", corners, ("dev", "corners")),
    ("traced", traced, ()),
    ("hooks", hooks, ()),
    ("corner_walks", corner_walks, ()),
    ("altimeter", altimeter, ("altimeter", "replay_w12_a")),
    ("altimeter_damped", altimeter_damped, ("altimeter_damped",)),
    ("rate_and_gain", rate_and_gain, ("cliff", "cliff_24hz")),
    ("fourteenth", fourteenth, ("fourteenth",)),
    ("landing_radar", landing_radar_record, ()),
    ("altimeter_replays", altimeter_replays, ("radar_replay", "spec_noise", "lockon_replay", "replay_w12_a")),
    ("persistence", persistence, ("persistence", "replay_w12_a")),
    ("inventory", inventory, ()),
]


def compute(only: list[str] | None = None) -> dict:
    numbers = {}
    for name, function, needs in SECTIONS:
        if only and name not in only:
            continue
        if not have(*needs):
            print(f"skip  {name}: missing {[n for n in needs if not have(n)]}")
            continue
        numbers[name] = function()
        print(f"done  {name}")
    return numbers


def _clean(value):
    """JSON-safe copy: finite floats rounded to 10 significant digits."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not math.isfinite(value):
            return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
        return float(f"{value:.10g}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sections", nargs="*")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    numbers = _clean(compute(args.sections or None))
    if args.check:
        committed = json.loads(OUT.read_text())
        different = [name for name in numbers if numbers[name] != committed.get(name)]
        print("numbers.json:", "matches" if not different else f"DIFFERS in {different}")
        return 1 if different else 0
    if args.sections and OUT.exists():
        numbers = {**json.loads(OUT.read_text()), **numbers}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(numbers, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
