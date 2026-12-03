"""The certificate: verdicts, fail-closed accounting, gates."""

from __future__ import annotations

import json

import pytest

from mccert import campaign as K
from mccert import certificate as Z
from mccert import sequential as S
from mccert.__main__ import main
from test_campaign import ok, plan_rows, write_record

LADDER = (0.95, 0.99)


def record(tmp_path, n, rows, name="r"):
    return K.load(write_record(tmp_path / name, plan_rows(n), rows))


def claim(**changes):
    settings = dict(statement="P(soft landing), default design", ladder=LADDER)
    settings.update(changes)
    return Z.Claim(**settings)


def by_claim(cert):
    return {row["claim"]: row for row in cert["ladder"]}


def test_a_clean_campaign_of_59(tmp_path):
    cert = Z.build(record(tmp_path, 59, [ok(i) for i in range(59)]), claim(gate=0.95))
    assert cert["record"]["pass"] == 59 and cert["record"]["unaccounted"] == 0
    assert cert["fixed_size_reading"]["lower_bound"] == pytest.approx(0.05 ** (1 / 59))
    rows = by_claim(cert)
    assert rows[0.95]["fixed_size_verdict"] == S.CERTIFIED
    assert rows[0.95]["failures_allowed_at_this_size"] == 0
    assert rows[0.99]["fixed_size_verdict"] == S.INCONCLUSIVE
    assert rows[0.99]["clean_units_still_needed"] == 299 - 59
    assert rows[0.99]["failures_allowed_at_this_size"] == -1
    # the anytime-valid test needs 88 clean runs for 95%, so 59 are not enough for it
    assert rows[0.95]["sequential_verdict"] == S.INCONCLUSIVE
    assert cert["anytime_valid_reading"]["lower_bound"] < cert["fixed_size_reading"]["lower_bound"]
    assert cert["gate"]["verdict"] == S.CERTIFIED and cert["gate"]["exit_code"] == 0
    assert cert["design_held_fixed"] == {"attitude_gain": 0.04}
    assert cert["population_drawn"]["init_altitude_m"]["distinct"] == 59
    json.dumps(cert)  # serialisable
    text = Z.render(cert)
    assert "59 planned runs: 59 pass, 0 fail, 0 unaccounted" in text
    assert "CERTIFIED" in text


def test_a_missing_run_blocks_certification_but_refutes_nothing(tmp_path):
    rows = [ok(i) for i in range(59) if i != 17]
    cert = Z.build(record(tmp_path, 59, rows), claim(gate=0.95))
    assert cert["record"]["unaccounted"] == 1
    assert cert["record"]["unaccounted_reasons"] == {"no result row": 1}
    assert by_claim(cert)[0.95]["fixed_size_verdict"] == S.INCONCLUSIVE
    assert by_claim(cert)[0.95]["clean_units_still_needed"] == 93 - 59
    assert cert["fixed_size_reading"]["upper_bound"] == 1.0
    assert cert["gate"]["verdict"] == S.INCONCLUSIVE and cert["gate"]["exit_code"] == 2


def test_a_timed_out_exchange_is_not_a_pass(tmp_path):
    rows = [ok(i, timeouts=1.0 if i == 3 else 0.0) for i in range(59)]
    cert = Z.build(record(tmp_path, 59, rows), claim(gate=0.95))
    assert cert["record"]["pass"] == 58 and cert["record"]["unaccounted"] == 1
    assert cert["gate"]["verdict"] == S.INCONCLUSIVE


def test_real_failures_refute(tmp_path):
    rows = [ok(i, passed=i >= 10, speed=1.5 if i < 10 else 0.7) for i in range(59)]
    cert = Z.build(record(tmp_path, 59, rows), claim(gate=0.95))
    assert by_claim(cert)[0.95]["fixed_size_verdict"] == S.REFUTED
    assert by_claim(cert)[0.95]["sequential_verdict"] == S.REFUTED
    assert cert["gate"]["verdict"] == S.REFUTED and cert["gate"]["exit_code"] == 1
    assert cert["fixed_size_reading"]["upper_bound"] < 0.95


def test_a_record_that_is_not_the_committed_plan_is_invalid(tmp_path):
    rec = record(tmp_path, 59, [ok(i) for i in range(59)])
    cert = Z.build(rec, claim(gate=0.95, plan_sha256="0" * 64))
    assert cert["gate"]["verdict"] == Z.INVALID and cert["gate"]["exit_code"] == 3
    assert "PROBLEM" in Z.render(cert)
    good = Z.build(rec, claim(gate=0.95, plan_sha256=rec.plan_sha256))
    assert good["gate"]["verdict"] == S.CERTIFIED
    extra = record(tmp_path, 59, [ok(i) for i in range(60)], name="extra")
    assert Z.build(extra, claim(gate=0.95))["gate"]["verdict"] == Z.INVALID


def test_sequential_method_reads_the_plan_up_to_where_it_stopped(tmp_path):
    rec = record(tmp_path, 300, [ok(i) for i in range(90)])
    cert = Z.build(rec, claim(gate=0.95, method="sequential"))
    assert cert["record"]["plan_rows"] == 300 and cert["record"]["runs_in_record"] == 90
    assert cert["record"]["unaccounted"] == 0
    assert cert["fixed_size_reading"] is None and cert["margins"] == []
    assert cert["gate"] == {"claim": 0.95, "method": "sequential", "verdict": S.CERTIFIED,
                            "units_at_decision": 88, "exit_code": 0}  # fmt: skip
    assert "the first 90 of 300 planned runs" in Z.render(cert)
    # the fixed method reads the same record as 210 runs that never reported
    fixed = Z.build(rec, claim(gate=0.95))
    assert fixed["record"]["unaccounted"] == 210 and fixed["gate"]["verdict"] == S.INCONCLUSIVE


def test_sequential_looks_only_at_batch_ends(tmp_path):
    rec = record(tmp_path, 300, [ok(i) for i in range(120)])
    cert = Z.build(rec, claim(gate=0.95, method="sequential", batch=30))
    assert cert["gate"]["units_at_decision"] == 90
    # a gap inside the consumed part counts as a failure for certification
    holed = record(tmp_path, 300, [ok(i) for i in range(120) if i != 5], name="holed")
    cert = Z.build(holed, claim(gate=0.95, method="sequential", batch=30))
    assert cert["record"]["unaccounted"] == 1
    assert cert["gate"]["verdict"] == S.INCONCLUSIVE


def test_clusters_as_the_unit(tmp_path):
    rows = [ok(i, passed=i != 4) for i in range(60)]  # one failure, in cluster 2
    cert = Z.build(record(tmp_path, 60, rows), claim(unit="meta.gain_set"))
    assert cert["units"] == {"count": 30, "pass": 29, "fail_or_unaccounted": 1}
    assert cert["fixed_size_reading"]["observed_rate"] == pytest.approx(29 / 30)
    assert cert["margins"] == []
    assert "units        30: 29 clean, 1 with a failure" in Z.render(cert)
    with pytest.raises(KeyError):
        Z.build(record(tmp_path, 60, rows, name="x"), claim(unit="meta.vehicle"))


def test_margins_are_wilks_bounds_and_missing_values_are_worst_case(tmp_path):
    rows = [ok(i, speed=0.50 + 0.001 * i) for i in range(59)]
    margin = Z.Margin("horizontal_speed_mps", 1.0, "upper")
    cert = Z.build(record(tmp_path, 59, rows), claim(margins=(margin,)))
    bounds = {b["content"]: b for b in cert["margins"][0]["bounds"]}
    assert bounds[0.95]["rank"] == 1 and bounds[0.95]["bound"] == pytest.approx(0.558)
    assert bounds[0.95]["inside_limit"] is True
    assert bounds[0.99]["rank"] == 0 and bounds[0.99]["bound"] is None
    assert "95% of flights: at most 0.558 (the 1st worst run), inside the limit" in Z.render(cert)

    lower = Z.Margin("horizontal_speed_mps", 0.52, "lower")
    cert = Z.build(record(tmp_path, 59, rows, name="l"), claim(margins=(lower,)))
    assert cert["margins"][0]["bounds"][0]["bound"] == pytest.approx(0.50)
    assert cert["margins"][0]["bounds"][0]["inside_limit"] is False

    holed = record(tmp_path, 59, [r for i, r in enumerate(rows) if i != 30], name="h")
    cert = Z.build(holed, claim(margins=(margin,)))
    assert cert["margins"][0]["bounds"][0]["bound"] == float("inf")
    assert cert["margins"][0]["bounds"][0]["inside_limit"] is False

    unknown = Z.build(holed, claim(margins=(Z.Margin("no_such_metric", 1.0),)))
    assert "error" in unknown["margins"][0]


def test_claim_file_and_command_line(tmp_path, capsys):
    directory = write_record(tmp_path / "cli", plan_rows(59), [ok(i) for i in range(59)])
    claim_file = tmp_path / "claim.toml"
    claim_file.write_text(
        '[claim]\nstatement = "P(soft landing)"\nconfidence = 0.95\n'
        "ladder = [0.95, 0.99]\ngate = 0.99\n\n"
        '[[margin]]\nmetric = "horizontal_speed_mps"\nlimit = 1.0\nside = "upper"\n'
    )
    loaded = Z.load_claim(claim_file)
    assert loaded.gate == 0.99 and loaded.ladder == (0.95, 0.99)
    assert loaded.margins == (Z.Margin("horizontal_speed_mps", 1.0, "upper"),)

    out = tmp_path / "out"
    code = main(["certify", str(directory), "--claim", str(claim_file), "--out", str(out)])
    assert code == 2  # 59 clean runs do not certify 99%
    assert "INCONCLUSIVE" in capsys.readouterr().out
    saved = json.loads((out / "certificate.json").read_text())
    assert saved["schema"] == Z.SCHEMA
    assert (out / "certificate.txt").read_text().startswith("Monte Carlo certificate")

    assert main(["plan", "--claim", "0.99", "--expect", "0.999"]) == 0
    printed = capsys.readouterr().out
    assert "299 runs" in printed and "473 runs" in printed


def test_compare_command(tmp_path, capsys):
    base =write_record(tmp_path / "base", plan_rows(40, 0.040), [ok(i) for i in range(40)])
    same = write_record(tmp_path / "same", plan_rows(40, 0.042), [ok(i) for i in range(40)])
    worse = write_record(tmp_path / "worse", plan_rows(40, 0.036),
                         [ok(i, passed=i >= 8) for i in range(40)])  # fmt: skip
    assert main(["compare", str(base), str(same)]) == 3  # designs differ, not declared
    assert main(["compare", str(base), str(same), "--design", "attitude_gain"]) == 0
    assert "regressions 0" in capsys.readouterr().out
    assert main(["compare", str(base), str(worse), "--design", "attitude_gain"]) == 1


def test_bad_claims_are_rejected():
    for bad in (dict(confidence=1.2), dict(method="peek"), dict(ladder=(1.5,)), dict(gate=0.0),
                dict(margins=(Z.Margin("x", 1.0, "sideways"),))):  # fmt: skip
        with pytest.raises(ValueError):
            claim(**bad)


def test_reflown_rows_are_listed_with_the_record_as_first_run(tmp_path):
    rows = [ok(i) for i in range(59)]
    rows[40] = ok(40, timeouts=3.0)
    record_dir = write_record(tmp_path / "reflown", plan_rows(59), rows)
    claim = Z.Claim("soft landing", ladder=(0.95,))
    before = Z.build(K.load(record_dir), claim)
    assert before["ladder"][0]["fixed_size_verdict"] == "inconclusive"
    assert before["record"]["reflown_rows"] == [] and before["record"]["as_first_run"] is None

    write_record(record_dir / "repairs" / "01", [plan_rows(59)[40]], [ok(40)])
    after = Z.build(K.load(record_dir), claim)
    assert after["ladder"][0]["fixed_size_verdict"] == "certified"
    assert after["record"]["as_first_run"] == {"pass": 58, "fail": 0, "unaccounted": 1}
    assert (after["record"]["pass"], after["record"]["unaccounted"]) == (59, 0)
    text = Z.render(after)
    assert "re-flown: run_0000040 (plan row 41) was udp_timeouts = 3.0; flown again from the same plan row: pass" in text
    assert "as first run: 58 pass, 0 fail, 1 unaccounted" in text
    assert Z.build(K.load(record_dir, repairs=False), claim)["ladder"][0]["fixed_size_verdict"] == "inconclusive"
