"""Reduce run traces written by apollo/main.py to what the record keeps.

    python scripts/thin_trace.py one  <trace.csv> <out.csv>
        Every fifth row, starting at the second: the rows on which the sim exchanged
        state and command with the controller (8 per second as shipped). All columns,
        six significant digits.

    python scripts/thin_trace.py tail <trace-dir> <out.csv[.gz]> [--from 380] [--every 1]
        One file for a whole campaign: run_id plus a few columns, rows from the given
        time on, every n-th of them. For looking at the last minute of many descents
        (--from 380), or at whole descents once a second (--from 0 --every 8 on a
        trace written 8 times a second).

A target ending in .gz is written gzip-compressed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

TAIL_COLUMNS = ["t_s", "altitude_m", "vertical_speed_mps", "horizontal_speed_mps", "vx_mps",
                "pitch_deg", "landed"]  # fmt: skip


def _short(value: str) -> str:
    return f"{float(value):.6g}"


def _open_text(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", newline="", encoding="utf-8")
    return path.open(mode, newline="", encoding="utf-8")


def one(source: Path, target: Path) -> int:
    with source.open(newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [row for index, row in enumerate(reader) if index % 5 == 1]
        columns = reader.fieldnames
    target.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(target, "w") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([_short(row[c]) for c in columns] for row in rows)
    return len(rows)


def tail(directory: Path, target: Path, start: float, every: int = 1) -> int:
    count = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with _open_text(target, "w") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["run_id", *TAIL_COLUMNS])
        for source in sorted(directory.glob("trace_run_*.csv")):
            run_id = source.stem[len("trace_"):]  # fmt: skip
            with source.open(newline="") as trace:
                for index, row in enumerate(csv.DictReader(trace)):
                    if index % every == 0 and float(row["t_s"]) >= start:
                        writer.writerow([run_id, *(_short(row[c]) for c in TAIL_COLUMNS)])
                        count += 1
    return count


def read(path: Path) -> dict[str, dict[str, list[float]]]:
    """A file written by `tail`, as {run_id: {column: [values]}} in file order."""
    runs: dict[str, dict[str, list[float]]] = {}
    with _open_text(Path(path), "r") as handle:
        for row in csv.DictReader(handle):
            run = runs.setdefault(row["run_id"], {c: [] for c in TAIL_COLUMNS})
            for column in TAIL_COLUMNS:
                run[column].append(float(row[column]))
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["one", "tail"])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--from", dest="start", type=float, default=380.0)
    parser.add_argument("--every", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "one":
        rows = one(args.source, args.target)
    else:
        rows = tail(args.source, args.target, args.start, max(1, args.every))
    print(f"{args.target}: {rows} rows")


if __name__ == "__main__":
    main()
