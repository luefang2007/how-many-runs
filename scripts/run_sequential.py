"""Run a planned campaign batch by batch and stop when the claim is decided.

    python scripts/run_sequential.py <plan-name> <label> --claim <claim.toml> [--workers N]

The plan is fixed before the first run and is consumed in plan order. After every
batch (`batch` in the claim file) the anytime-valid test is evaluated on everything
run so far; the campaign stops at the first batch where the gate claim is certified or
refuted, or when the plan runs out. Looking after every batch costs no confidence:
the test's error rate holds at every look (see mccert/sequential.py).

A batch is always run to completion before it is read. Runs finish out of order
inside a batch, and failing runs can take longer than passing ones, so reading
whatever has finished first would bias the record.

Exit code: 0 certified, 1 refuted, 2 plan exhausted without a decision, 3 bad record.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mccert import campaign, certificate, sequential  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", help="campaigns/<plan>/plan.csv")
    parser.add_argument("label", help="record goes to results/<label>/")
    parser.add_argument("--claim", type=Path, required=True)
    parser.add_argument("--campaign", default="campaigns/campaign.toml")
    parser.add_argument("--sim", default="apollo/main.py")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    claim = certificate.load_claim(args.claim)
    if claim.method != "sequential" or claim.gate is None or claim.unit != "run":
        parser.error('the claim file must set method = "sequential", a gate, and unit = "run"')

    plan_path = ROOT / "campaigns" / args.plan / "plan.csv"
    record = ROOT / "results" / args.label
    out = Path("out") / args.label
    if (record / "results.csv").exists():
        print(f"refusing to overwrite {record}: a campaign record already exists", file=sys.stderr)
        return 3
    header, *rows = plan_path.read_text(encoding="utf-8").splitlines()
    shutil.rmtree(ROOT / out, ignore_errors=True)
    (ROOT / out).mkdir(parents=True)
    record.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(plan_path, record / "plan.csv")

    done, batch_index, started = 0, 0, time.time()
    results: list[dict[str, str]] = []
    while done < len(rows):
        size = min(claim.batch, len(rows) - done)
        batch_plan = out / f"plan_{batch_index:04d}.csv"
        batch_out = out / f"batch_{batch_index:04d}"
        (ROOT / batch_plan).write_text("\n".join([header, *rows[done : done + size]]) + "\n")
        command = ["elodin", "monte-carlo", "run", args.sim, "--campaign", args.campaign,
                   "--plan", str(batch_plan), "--out", str(batch_out)]  # fmt: skip
        if args.workers:
            command += ["--workers", str(args.workers)]
        subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

        with (ROOT / batch_out / "results.csv").open(newline="", encoding="utf-8") as handle:
            results += list(csv.DictReader(handle))
        columns = list(dict.fromkeys(name for row in results for name in row))
        with (record / "results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        done += size
        batch_index += 1

        so_far = campaign.load(record).head(done)
        decision = sequential.first_decision(
            so_far.outcomes(False), claim.gate, claim.alpha, claim.batch, so_far.outcomes(True)
        )
        print(
            f"after {done:>5} runs: {so_far.passes} pass, {so_far.failures} fail, "
            f"{so_far.unaccounted} unaccounted -> {decision.verdict}",
            flush=True,
        )
        if decision.verdict != sequential.INCONCLUSIVE:
            break

    cert = certificate.build(campaign.load(record), claim)
    certificate.write(cert, record)
    print()
    print(certificate.render(cert))
    print(f"{done} of {len(rows)} planned runs used, {time.time() - started:.0f} s")
    return cert["gate"]["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
