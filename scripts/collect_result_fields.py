"""Keep result fields that results.csv does not carry, next to the record.

    python scripts/collect_result_fields.py <label> <field> [<field> ...]

hooks/score.py copies a fixed set of each run's result into results.csv. Some campaigns
need more of it in the record: persistence, for instance, checks the altimeter error each
run applied against its plan. This reads every `out/<label>/runs/*/result.json` and writes
the named fields, one row per run, to `results/<label>/result_fields.csv`; re-flights in
`out/<label>_repair_NN` go to `results/<label>/repairs/NN/result_fields.csv`. A run without
a result.json, or without a field, gets an empty cell.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect(out: Path, record: Path, fields: list[str]) -> int:
    runs = sorted(p for p in (out / "runs").iterdir() if p.is_dir()) if (out / "runs").is_dir() else []
    record.mkdir(parents=True, exist_ok=True)
    with (record / "result_fields.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run_id", *fields])
        for run in runs:
            try:
                result = json.loads((run / "result.json").read_text())
            except (OSError, ValueError):
                result = {}
            writer.writerow([run.name, *("" if result.get(name) is None else repr(float(result[name])) for name in fields)])
    return len(runs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("fields", nargs="+")
    args = parser.parse_args()
    print(f"{args.label}: {collect(ROOT / 'out' / args.label, ROOT / 'results' / args.label, args.fields)} runs")
    for out in sorted((ROOT / "out").glob(f"{args.label}_repair_*")):
        number = out.name.rsplit("_", 1)[1]
        record = ROOT / "results" / args.label / "repairs" / number
        print(f"{out.name}: {collect(out, record, args.fields)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
