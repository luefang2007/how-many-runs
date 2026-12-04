"""Accounting: every planned run ends as pass, fail or unaccounted."""

from __future__ import annotations

import numpy as np

from mccert import campaign as K

PLAN_HEADER = "run_id,seed,param.attitude_gain,param.init_altitude_m,meta.gain_set"
RESULT_HEADER = "run_id,status,passed,valid,scored_valid,horizontal_speed_mps,udp_timeouts"


def write_record(directory, plan_rows, result_rows, plan_header=PLAN_HEADER):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "plan.csv").write_text("\n".join([plan_header, *plan_rows]) + "\n")
    if result_rows is not None:
        (directory / "results.csv").write_text("\n".join([RESULT_HEADER, *result_rows]) + "\n")
    return directory


def plan_rows(n, gain=0.04):
    return [f"run_{i:07d},{i + 1},{gain},{11650.0 + i},{i // 2}" for i in range(n)]


def ok(i, passed=True, speed=0.7, timeouts=0.0):
    return f"run_{i:07d},ok,{str(passed).lower()},true,true,{speed},{timeouts}"


def test_join_is_in_plan_order_whatever_order_runs_finished(tmp_path):
    rows = [ok(2, False, 1.4), ok(0), ok(3), ok(1)]
    record = K.load(write_record(tmp_path / "a", plan_rows(4), rows))
    assert record.run_ids == [f"run_{i:07d}" for i in range(4)]
    assert record.state == [K.PASS, K.PASS, K.FAIL, K.PASS]
    assert record.outcomes().tolist() == [True, True, False, True]
    assert (record.passes, record.failures, record.unaccounted) == (3, 1, 0)
    assert record.complete
    assert record.metrics["horizontal_speed_mps"].tolist() == [0.7, 0.7, 1.4, 0.7]
    assert record.params["init_altitude_m"].tolist() == [11650.0, 11651.0, 11652.0, 11653.0]
    assert record.meta["gain_set"] == ["0", "0", "1", "1"]
    assert record.seeds == [1, 2, 3, 4]
    assert len(record.plan_sha256) == 64 and len(record.results_sha256) == 64


def test_every_way_a_run_can_be_unaccounted(tmp_path):
    rows = [
        ok(0),
        # run 1: no row at all
        "run_0000002,failed,false,true,true,inf,0.0",  # the runner gave up
        "run_0000003,ok,true,false,true,0.7,0.0",  # marked invalid
        "run_0000004,ok,true,true,false,0.7,0.0",  # the scorer could not read it
        ok(5, timeouts=2.0),  # a guidance exchange timed out: stale commands
        ok(6),
        ok(6),  # the same run reported twice
        ok(9),  # a row nobody planned
    ]
    record = K.load(write_record(tmp_path / "b", plan_rows(7), rows))
    assert record.state == [K.PASS] + [K.UNACCOUNTED] * 6
    assert record.reason[1] == "no result row"
    assert "failed" in record.reason[2]
    assert record.reason[3] == record.reason[4] == "marked invalid"
    assert record.reason[5].startswith("udp_timeouts")
    assert record.reason[6] == "more than one result row"
    assert record.extra_rows == ["run_0000009"]
    assert not record.complete
    # an unaccounted run counts against certification and is ignored by refutation
    assert record.outcomes().sum() == 1
    assert record.outcomes(unaccounted_as=True).sum() == 7
    assert np.isnan(record.metrics["horizontal_speed_mps"][5])


def test_a_run_that_never_reached_its_flight_software_is_unaccounted(tmp_path):
    """A sim whose guidance socket could not be opened flies open loop and crashes; the
    runner and the scorer call that a valid failure. Its zero exchanges say otherwise."""
    directory = tmp_path / "c"
    directory.mkdir()
    (directory / "plan.csv").write_text("\n".join([PLAN_HEADER, *plan_rows(3)]) + "\n")
    header = "run_id,status,passed,valid,scored_valid,horizontal_speed_mps,udp_timeouts,udp_exchanges"
    rows = ["run_0000000,ok,true,true,true,0.7,0.0,3729.0",
            "run_0000001,ok,false,true,true,146.9,0.0,0.0",  # no guidance: a crash at 164 s
            "run_0000002,ok,false,true,true,1.2,0.0,3729.0"]  # fmt: skip
    (directory / "results.csv").write_text("\n".join([header, *rows]) + "\n")
    record = K.load(directory)
    assert record.state == [K.PASS, K.UNACCOUNTED, K.FAIL]
    assert record.reason[1] == "udp_exchanges = 0.0"


def test_a_record_with_no_results_is_all_unaccounted(tmp_path):
    record = K.load(write_record(tmp_path / "c", plan_rows(3), None))
    assert record.unaccounted == 3 and record.results_sha256 == ""


def test_head_is_the_record_after_n_runs(tmp_path):
    record = K.load(write_record(tmp_path / "d", plan_rows(4), [ok(0), ok(1, False), ok(2)]))
    first = record.head(2)
    assert first.planned == 2 and first.state == [K.PASS, K.FAIL]
    assert first.params["init_altitude_m"].tolist() == [11650.0, 11651.0]
    assert record.planned == 4


def test_same_draws(tmp_path):
    a = K.load(write_record(tmp_path / "e", plan_rows(4, gain=0.040), [ok(i) for i in range(4)]))
    b = K.load(write_record(tmp_path / "f", plan_rows(4, gain=0.036), [ok(i) for i in range(4)]))
    assert not K.same_draws(a, b)
    assert K.same_draws(a, b, ignore=("attitude_gain",))
    shifted = [row.replace("11650.0", "11649.0") for row in plan_rows(4, gain=0.036)]
    c = K.load(write_record(tmp_path / "g", shifted, [ok(i) for i in range(4)]))
    assert not K.same_draws(a, c, ignore=("attitude_gain",))


def test_checking_against_the_committed_plan(tmp_path):
    record_dir = write_record(tmp_path / "h", plan_rows(3), [ok(i) for i in range(3)])
    committed = tmp_path / "committed.csv"
    committed.write_text("\n".join([PLAN_HEADER, *plan_rows(5)]) + "\n")
    record = K.load(record_dir, plan=committed)
    assert record.planned == 5 and record.unaccounted == 2
    assert record.plan_sha256 == K.sha256(committed)


def test_a_reflight_replaces_only_an_unaccounted_row_with_the_same_inputs(tmp_path):
    rows = [ok(0), ok(1, timeouts=3.0), ok(2, False, 1.4), ok(3, timeouts=1.0), ok(4, timeouts=2.0)]
    record_dir = write_record(tmp_path / "i", plan_rows(6), rows)
    plan = plan_rows(6)
    # re-flights: row 1 (valid now), row 2 (a valid failure: must stand), row 3 flown with
    # other inputs, row 4 timed out again, and a row from some other plan
    other_inputs = plan[3].replace("11653.0", "11000.0")
    stranger = "run_0000099,100,0.04,11700.0,49"
    write_record(record_dir / "repairs" / "01", [plan[1], plan[2], other_inputs, plan[4], stranger],
                 [ok(1, True, 0.66), ok(2, True, 0.5), ok(3), ok(4, timeouts=1.0), ok(99)])  # fmt: skip

    first = K.load(record_dir, repairs=False)
    assert (first.passes, first.failures, first.unaccounted) == (1, 1, 4) and first.repairs == []

    record = K.load(record_dir)
    assert record.state == [K.PASS, K.PASS, K.FAIL, K.UNACCOUNTED, K.UNACCOUNTED, K.UNACCOUNTED]
    assert record.metrics["horizontal_speed_mps"][1] == 0.66  # the re-flight's own result
    assert record.metrics["horizontal_speed_mps"][2] == 1.4  # the failure was not replaced
    assert record.reason[1] == "" and record.reason[5] == "no result row"
    assert record.results_sha256 == first.results_sha256  # the record's own files are untouched
    log = {entry["run_id"]: entry for entry in record.repairs}
    assert [entry["used"] for entry in record.repairs] == [True, False, False, False, False]
    assert log["run_0000001"]["plan_row"] == 2 and log["run_0000001"]["was"].startswith("udp_timeouts")
    assert log["run_0000001"]["now"] == K.PASS and log["run_0000001"]["source"] == "repairs/01"
    assert "stands" in log["run_0000002"]["note"]
    assert "seed and sampled values" in log["run_0000003"]["note"]
    assert "unaccounted too" in log["run_0000004"]["note"]
    assert log["run_0000099"]["plan_row"] == 0 and "not a row" in log["run_0000099"]["note"]
    # the record after two runs keeps the re-flights of its own rows (and the stray one)
    assert [entry["run_id"] for entry in record.head(2).repairs] == ["run_0000001", "run_0000099"]


def test_a_reflown_failure_counts_as_a_failure(tmp_path):
    record_dir = write_record(tmp_path / "j", plan_rows(3), [ok(0), ok(1, timeouts=3.0), ok(2)])
    write_record(record_dir / "repairs" / "01", [plan_rows(3)[1]], [ok(1, False, 1.2)])
    record = K.load(record_dir)
    assert record.state == [K.PASS, K.FAIL, K.PASS] and record.complete


def test_a_reflight_flown_with_another_setting_is_not_used(tmp_path):
    # a meta column can carry a setting that changes the flight, such as an altimeter error
    record_dir = write_record(tmp_path / "k", plan_rows(2), [ok(0), ok(1, timeouts=1.0)])
    changed = plan_rows(2)[1].rsplit(",", 1)[0] + ",7"
    write_record(record_dir / "repairs" / "01", [changed], [ok(1)])
    record = K.load(record_dir)
    assert record.state == [K.PASS, K.UNACCOUNTED]
    assert not record.repairs[0]["used"] and "seed and sampled values" in record.repairs[0]["note"]
