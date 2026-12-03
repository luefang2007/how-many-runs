"""Re-fly the plan rows of a record that have no valid result, and file them with it.

    python scripts/repair.py <label> [--workers 2] [--campaign campaigns/campaign.toml]

A run is unaccounted when the test rig misbehaved (here: a guidance exchange timed out
and the sim reused a stale command), when the runner gave up on it, or when its row is
missing. Such a row is flown again from its own line of the plan: the same run_id, the
same seed, the same sampled values. Nothing else is flown, and a row that already has
a valid result is never touched, whether it passed or failed.

The re-flights go to results/<label>/repairs/<NN>/ as a small record of their own
(plan.csv with the re-flown rows, results.csv, summary.json). The campaign's own
files are not rewritten. `mccert.campaign.load` applies the re-flights and lists each
one in the certificate, next to the counts of the campaign as first run.

Use few workers: a re-flight that times out again repairs nothing.
Exit code: 0 every row now has a valid result (or none needed one), 1 otherwise.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mccert import campaign  # noqa: E402

KEEP = ("results.csv", "summary.json", "campaign.resolved.json", "campaign_summary.txt")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label", help="the record in results/<label>/")
    parser.add_argument("--campaign", default="campaigns/campaign.toml", help="the settings the campaign ran with")
    parser.add_argument("--sim", default="apollo/main.py")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--missing", action="store_true",
                        help="also fly planned rows that have no result row at all")  # fmt: skip
    args = parser.parse_args()

    record_dir = ROOT / "results" / args.label
    record = campaign.load(record_dir)
    wanted = [
        i for i, state in enumerate(record.state)
        if state == campaign.UNACCOUNTED and (args.missing or record.reason[i] != "no result row")
    ]  # fmt: skip
    if not wanted:
        print(f"{args.label}: every row that ran has a valid result; nothing to re-fly")
        return 0

    header, *rows = (record_dir / "plan.csv").read_text(encoding="utf-8").splitlines()
    done = sorted(p.name for p in (record_dir / "repairs").iterdir()) if (record_dir / "repairs").is_dir() else []
    name = f"{len(done) + 1:02d}"
    out = Path("out") / f"{args.label}_repair_{name}"
    shutil.rmtree(ROOT / out, ignore_errors=True)
    (ROOT / out).mkdir(parents=True)
    plan = ROOT / out / "plan.csv"
    plan.write_text("\n".join([header, *(rows[i] for i in wanted)]) + "\n", encoding="utf-8")
    for i in wanted:
        print(f"re-flying {record.run_ids[i]} (plan row {i + 1}): {record.reason[i]}")

    command = ["elodin", "monte-carlo", "run", args.sim, "--campaign", args.campaign,
               "--plan", str(out / "plan.csv"), "--out", str(out / "run"), "--workers", str(args.workers)]  # fmt: skip
    code = subprocess.run(command, cwd=ROOT, check=False).returncode
    if not (ROOT / out / "run" / "results.csv").exists():
        print(f"the re-flight wrote no results (elodin exit code {code})", file=sys.stderr)
        return 1

    target = record_dir / "repairs" / name
    target.mkdir(parents=True)
    shutil.copyfile(plan, target / "plan.csv")
    for file in KEEP:
        if (ROOT / out / "run" / file).exists():
            shutil.copyfile(ROOT / out / "run" / file, target / file)

    after = campaign.load(record_dir)
    for entry in after.repairs:
        if entry["source"] == f"repairs/{name}":
            print(f"  {entry['run_id']}: {entry['now']}" + ("" if entry["used"] else f" (not used: {entry['note']})"))
    left = sum(
        state == campaign.UNACCOUNTED and (args.missing or why != "no result row")
        for state, why in zip(after.state, after.reason)
    )
    print(f"{args.label}: {after.passes} pass, {after.failures} fail, {after.unaccounted} unaccounted "
          f"after re-flying {len(wanted)} row(s); filed in {target.relative_to(ROOT)}")  # fmt: skip
    return 0 if left == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
