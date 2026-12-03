"""Look for a failure at the corners of the dispersion box by flying them.

    python scripts/corner_search.py <label> --start fast --metric horizontal_speed_mps --seek max
    python scripts/corner_search.py <label> --start dry  --metric fuel_remaining_kg   --seek min

Random draws almost never land near a corner of a 13-dimensional box, so a clean
Monte Carlo record says little about the corners. This walks them instead. From a
named starting corner (the `corners` entry of scripts/make_plans.py) it flies
every corner that differs in one input, moves to the worst of them if it is worse
than where it stands, and stops when no single change makes the metric worse: a local
worst case over the 8,192 corners, found with a few dozen flights. The design's gains
stay at the stock values.

This is a search, not a sample. Nothing it flies is drawn from the dispersion
population and none of it enters a rate or a certificate; it can only show that a
failure exists, or report the worst corner it reached.

Each step is a small campaign record in results/<label>/step_<NN>/; the walk itself is
written to results/<label>/walk.json. Runs with no valid result are flown again once
(scripts/repair.py does the same for a campaign) and left out if they fail twice.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_plans  # noqa: E402

from mccert import campaign, plans  # noqa: E402

KEEP = ("results.csv", "summary.json", "campaign.resolved.json")


def fly(label: str, step: str, corners: list[dict[str, str]], meta: list[dict], args, ranges, design) -> campaign.Campaign:
    """Fly a list of corners as one small campaign; return its record (re-flown once if needed)."""
    out = Path("out") / label / step
    record = ROOT / "results" / label / step
    shutil.rmtree(ROOT / out, ignore_errors=True)
    draws = [{name: ranges[name][0 if ends[name] == "lo" else 1] for name in ranges} for ends in corners]
    plans.write_plan(ROOT / out / "plan.csv", draws, design, meta)
    command = ["elodin", "monte-carlo", "run", args.sim, "--campaign", args.campaign,
               "--plan", str(out / "plan.csv"), "--out", str(out / "run"), "--workers", str(args.workers)]  # fmt: skip
    subprocess.run(command, cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    record.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / out / "plan.csv", record / "plan.csv")
    for name in KEEP:
        if (ROOT / out / "run" / name).exists():
            shutil.copyfile(ROOT / out / "run" / name, record / name)
    flown = campaign.load(record)
    again = [i for i, state in enumerate(flown.state) if state == campaign.UNACCOUNTED]
    if again:
        header, *rows = (record / "plan.csv").read_text(encoding="utf-8").splitlines()
        retry = ROOT / out / "retry"
        retry.mkdir(parents=True, exist_ok=True)
        (retry / "plan.csv").write_text("\n".join([header, *(rows[i] for i in again)]) + "\n", encoding="utf-8")
        command[command.index("--plan") + 1] = str(out / "retry" / "plan.csv")
        command[command.index("--out") + 1] = str(out / "retry" / "run")
        command[command.index("--workers") + 1] = "2"
        subprocess.run(command, cwd=ROOT, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if (retry / "run" / "results.csv").exists():
            (record / "repairs" / "01").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(retry / "plan.csv", record / "repairs" / "01" / "plan.csv")
            shutil.copyfile(retry / "run" / "results.csv", record / "repairs" / "01" / "results.csv")
            flown = campaign.load(record)
    return flown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("--start", required=True, help="a named corner of the `corners` plan entry")
    parser.add_argument("--metric", required=True)
    parser.add_argument("--seek", choices=["max", "min"], required=True)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--campaign", default="campaigns/campaign.toml")
    parser.add_argument("--sim", default="apollo/main.py")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    record = ROOT / "results" / args.label
    if (record / "walk.json").exists():
        print(f"refusing to overwrite {record}: a walk is already recorded", file=sys.stderr)
        return 3
    ranges = plans.load_population(ROOT / "campaigns" / "population.toml").variables()
    design = plans.load_design(ROOT / "campaigns" / "designs.toml", "stock")
    here = dict(make_plans.REGISTRY["corners"]["corners"][args.start])
    sign = 1.0 if args.seek == "max" else -1.0
    flip = {"lo": "hi", "hi": "lo"}

    start = fly(args.label, "step_00", [here], [{"corner": args.start}], args, ranges, design)
    if start.state[0] == campaign.UNACCOUNTED:
        print("the starting corner has no valid result", file=sys.stderr)
        return 1
    value, failures, flights = float(start.metrics[args.metric][0]), int(start.failures), 1
    walk = [{"step": 0, "corner": dict(here), "state": start.state[0], args.metric: value, "changed": None}]
    print(f"step  0  start {args.start!r}: {args.metric} = {value:.4f} ({start.state[0]})")
    for step in range(1, args.max_steps + 1):
        names = list(ranges)
        neighbours = [{**here, name: flip[here[name]]} for name in names]
        flown = fly(args.label, f"step_{step:02d}", neighbours, [{"changed": name} for name in names], args, ranges, design)
        flights += flown.planned
        failures += int(flown.failures)
        values = [
            float(flown.metrics[args.metric][i]) if flown.state[i] != campaign.UNACCOUNTED else None
            for i in range(flown.planned)
        ]
        valid = [i for i, v in enumerate(values) if v is not None]
        best = max(valid, key=lambda i: sign * values[i]) if valid else None
        entry = {"step": step, "neighbours": dict(zip(names, values)), "failures": int(flown.failures),
                 "unaccounted": int(flown.unaccounted)}  # fmt: skip
        if best is None or sign * values[best] <= sign * value:
            entry["moved"] = False
            walk.append(entry)
            print(f"step {step:2d}  no single change is worse: stop at {value:.4f}")
            break
        here, value = neighbours[best], values[best]
        entry.update(moved=True, changed=names[best], corner=dict(here), state=flown.state[best])
        entry[args.metric] = value
        walk.append(entry)
        print(f"step {step:2d}  {names[best]} -> {here[names[best]]}: {args.metric} = {value:.4f} ({flown.state[best]})")
    summary = {
        "start": args.start, "metric": args.metric, "seek": args.seek, "flights": flights,
        "failures_found": failures, "steps_taken": sum(1 for e in walk[1:] if e.get("moved")),
        "stopped_at_a_local_worst_case": not walk[-1].get("moved", True) if len(walk) > 1 else False,
        "worst_corner": here, "worst_value": value, "walk": walk,
    }  # fmt: skip
    record.mkdir(parents=True, exist_ok=True)
    (record / "walk.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{args.label}: {flights} flights, {failures} failures, worst {args.metric} = {value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
