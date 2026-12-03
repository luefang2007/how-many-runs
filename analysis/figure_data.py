"""Write the records the figure pages draw (figures/data_<name>.js), from results/.

    python analysis/figure_data.py                 # every figure whose records exist
    python analysis/figure_data.py certificate     # one of them

Each file sets `window.RECORDS` to one JSON object. The pages compute what they print
from these records; statistical quantities that need exact arithmetic (ladder sizes,
tolerance ranks, bounds) are computed here with the tested library and passed along.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import apollo11_record as apollo  # noqa: E402
import thin_trace  # noqa: E402

from mccert import binomial, campaign, certificate, sequential  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NUMBERS = RESULTS / "analysis" / "numbers.json"
STATE = {campaign.PASS: "p", campaign.FAIL: "f", campaign.UNACCOUNTED: "u"}


def have(*names: str) -> bool:
    return all((RESULTS / name / "results.csv").exists() for name in names)


def numbers(section: str) -> dict:
    return json.loads(NUMBERS.read_text(encoding="utf-8"))[section]


def rounded(values, digits: int) -> list:
    return [None if not math.isfinite(v) else round(float(v), digits) for v in values]


# --------------------------------------------------------------------------------------
# shares of all descents whose certified speed bound the certificate page shades; the claim ladder is part of it
SHADE = (0.5, 0.8, 0.9, 0.95, 0.99, 0.9973, 0.99865)


def tolerated_steps(level: float, alpha: float, runs: int) -> list[int]:
    """steps[k]: the smallest campaign in which k failures still certify `level`, up to `runs`.

    One vectorised pass over every campaign size; the library's exact test then confirms
    each step and the size just before it.
    """
    sizes = np.arange(1, runs + 1)
    miss = 1.0 - level
    most = stats.binom.ppf(alpha, sizes, miss).astype(int)  # the smallest f with P(F <= f) >= alpha
    most = np.where(stats.binom.cdf(most, sizes, miss) <= alpha, most, most - 1)  # the largest f a size absorbs
    if np.any(np.diff(most) < 0):
        raise ValueError("tolerated failures must not fall as the campaign grows")
    steps = [int(sizes[np.argmax(most >= k)]) for k in range(int(most.max()) + 1)]
    for k, size in enumerate(steps):
        if not binomial.certifies(k, size, level, alpha):
            raise ValueError(f"{k} failures in {size} runs do not certify {level}")
        if size - 1 > k and binomial.certifies(k, size - 1, level, alpha):
            raise ValueError(f"{size} is not the smallest campaign that absorbs {k} failures at {level}")
    return steps


def certificate_page(record_name: str = "certify") -> dict:
    """The confirmatory campaign: every run in plan order, and the ladder it is read against."""
    record = campaign.load(RESULTS / record_name)
    claim = certificate.load_claim(ROOT / "campaigns" / "certify" / "claim.toml")
    alpha = 1.0 - claim.confidence
    n = record.planned
    cert = certificate.build(record, claim)
    if not set(claim.ladder) <= set(SHADE):
        raise ValueError("the shaded levels must include the claim ladder")
    return {
        "source": f"results/{record_name}",
        "plan_sha256": record.plan_sha256,
        "confidence": claim.confidence,
        "limit": 1.0,
        "state": "".join(STATE[s] for s in record.state),
        "hs": rounded(record.metrics["horizontal_speed_mps"], 4),
        "ladder": [
            {"claim": level, "fixed": binomial.min_runs(level, alpha), "anytime": sequential.clean_stop(level, alpha)}
            for level in claim.ladder
        ],
        "shade": [{"claim": level, "steps": tolerated_steps(level, alpha, n)} for level in SHADE],
        "pass": record.passes,
        "fail": record.failures,
        "unaccounted": record.unaccounted,
        # plan rows flown again because their first flight had no valid result (mccert.campaign.repair)
        "reflown": sorted(entry["plan_row"] for entry in record.repairs if entry["used"]),
        "lower_fixed": cert["fixed_size_reading"]["lower_bound"],
        "lower_anytime": cert["anytime_valid_reading"]["lower_bound"],
    }


# --------------------------------------------------------------------------------------
def _last_minute(record_name: str, seconds: float = 60.0) -> list[dict]:
    """Per run: horizontal speed over the last `seconds` before touchdown, 4 samples a second."""
    record = campaign.load(RESULTS / record_name)
    traces = thin_trace.read(RESULTS / record_name / "traces.csv.gz")
    runs = []
    for index, run_id in enumerate(record.run_ids):
        trace = traces[run_id]
        t = np.array(trace["t_s"])
        hs = np.array(trace["horizontal_speed_mps"])
        air = np.array(trace["landed"]) < 0.5
        t_td = float(record.metrics["t_touchdown_s"][index])
        hs_td = float(record.metrics["horizontal_speed_mps"][index])
        keep = air & (t >= t_td - seconds) & (t < t_td)
        runs.append({
            "attitude_gain": round(float(record.params["attitude_gain"][index]), 6),
            "pass": record.state[index] == campaign.PASS,
            "t_td": round(t_td, 3),
            "hs_td": round(hs_td, 4),
            "t": rounded(t[keep] - t_td, 2),
            "hs": rounded(hs[keep], 3),
        })  # fmt: skip
    return runs


def anatomy_page() -> dict:
    """The stock campaign's 30 runs and their 300 re-flights, last minute of each."""
    stock = _last_minute("stock_traced")
    box = _last_minute("gainbox_traced")
    sets = [int(x) for x in campaign.load(RESULTS / "gainbox_traced").meta["gain_set"]]
    for run, gain_set in zip(box, sets, strict=True):
        run["gain_set"] = gain_set
    for index, run in enumerate(stock):
        run["gain_set"] = index
    return {
        "source": "results/stock_traced, results/gainbox_traced",
        "limit": 1.0,
        "stock": stock,
        "reflights": box,
        "numbers": {"stock": numbers("stock"), "gainbox": numbers("gainbox"),
                    "cliff": {k: v for k, v in numbers("cliff").items() if k != "levels"}},  # fmt: skip
    }


# --------------------------------------------------------------------------------------
def fidelity_page() -> dict:
    """The simulated descents against the Apollo 11 record: speeds over the whole window."""
    nominal_record = campaign.load(RESULTS / "nominal")
    out = {
        "source": "results/nominal, results/terminal, analysis/apollo11_record.py",
        "window_start_get": "%d:%02d:%02d" % apollo.WINDOW_START_GET,
        "callouts": apollo.callouts_si(),
        "touchdown": apollo.TOUCHDOWN,
        "touchdown_t": apollo.t_of("102:45:40"),
        "events": [{"name": name, "t": apollo.t_of(get), "role": role} for name, get, role, _ in apollo.EVENTS],
        "numbers": numbers("fidelity"),
    }  # fmt: skip

    def series(t, hs, vs, landed, t_td):
        t, hs, vs = np.array(t), np.array(hs), np.array(vs)
        air = (np.array(landed) < 0.5) & (t < t_td)
        return {"t": rounded(t[air], 2), "forward": rounded(hs[air], 3), "descent": rounded(-vs[air], 3)}

    import csv

    with (RESULTS / "nominal" / "trace_8hz.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    t_td = float(nominal_record.metrics["t_touchdown_s"][0])
    # once a second until 380 s, then four times a second
    keep = [row for i, row in enumerate(rows) if (i % 8 == 0 if float(row["t_s"]) < 380.0 else i % 2 == 0)]
    out["nominal"] = series(
        [float(r["t_s"]) for r in keep], [float(r["horizontal_speed_mps"]) for r in keep],
        [float(r["vertical_speed_mps"]) for r in keep], [float(r["landed"]) for r in keep], t_td)  # fmt: skip
    out["nominal"]["t_td"] = round(t_td, 3)
    out["nominal"]["hs_td"] = round(float(nominal_record.metrics["horizontal_speed_mps"][0]), 4)
    out["nominal"]["vs_td"] = round(float(nominal_record.metrics["touchdown_speed_mps"][0]), 4)

    if have("terminal") and (RESULTS / "terminal" / "descent_1hz.csv").exists():
        record = campaign.load(RESULTS / "terminal")
        coarse = thin_trace.read(RESULTS / "terminal" / "descent_1hz.csv")
        fine = thin_trace.read(RESULTS / "terminal" / "traces.csv")
        flights = []
        for index, run_id in enumerate(record.run_ids):
            t_td = float(record.metrics["t_touchdown_s"][index])
            a, b = coarse[run_id], fine[run_id]
            early = [i for i, t in enumerate(a["t_s"]) if t < 380.0]
            late = list(range(0, len(b["t_s"]), 2))
            flight = series(
                [a["t_s"][i] for i in early] + [b["t_s"][i] for i in late],
                [a["horizontal_speed_mps"][i] for i in early] + [b["horizontal_speed_mps"][i] for i in late],
                [a["vertical_speed_mps"][i] for i in early] + [b["vertical_speed_mps"][i] for i in late],
                [a["landed"][i] for i in early] + [b["landed"][i] for i in late], t_td)  # fmt: skip
            flight["t_td"] = round(t_td, 3)
            flight["hs_td"] = round(float(record.metrics["horizontal_speed_mps"][index]), 4)
            flights.append(flight)
        out["flights"] = flights
    return out


def altitude_page() -> dict:
    """The altimeter-error sweep: 48 descents flown at every error, and their error-free traces."""
    contact = 2.40  # apollo/sim.py FOOTPAD_HEIGHT_M
    record = campaign.load(RESULTS / "altimeter")
    base = campaign.load(RESULTS / "terminal")  # the same 48 descents, no error, traced
    bias = np.array([float(x) for x in record.meta["altimeter_bias_m"]])
    flight = np.array([int(x) for x in record.meta["flight"]])
    levels = sorted(set(bias.tolist()))
    ok = record.outcomes()
    speed, when = record.metrics["horizontal_speed_mps"], record.metrics["t_touchdown_s"]
    traces = thin_trace.read(RESULTS / "terminal" / "traces.csv")
    flights = []
    for index, run_id in enumerate(base.run_ids):
        rows = np.flatnonzero(flight == index)
        rows = rows[np.argsort(bias[rows])]
        if [float(b) for b in bias[rows]] != levels:
            raise ValueError(f"flight {index} is not flown at every error")
        trace = traces[run_id]
        altitude, hs = np.array(trace["altitude_m"]), np.array(trace["horizontal_speed_mps"])
        near = (np.array(trace["landed"]) < 0.5) & (altitude - contact <= levels[-1] + 0.6)
        flights.append({
            "hs": rounded(speed[rows], 4), "t": rounded(when[rows], 3),
            "state": "".join(STATE[record.state[i]] for i in rows),
            "trace_h": rounded(altitude[near] - contact, 3), "trace_hs": rounded(hs[near], 3),
            "hs_td": round(float(base.metrics["horizontal_speed_mps"][index]), 4),
        })  # fmt: skip
    certified = numbers("certify")["certificate"]["units"]
    return {
        "source": "results/altimeter, results/terminal, campaigns/altimeter/prediction.json",
        "levels": levels, "limit": 1.0, "contact_height_m": contact, "flights": flights,
        "numbers": {"altimeter": numbers("altimeter"),
                    "certify": {"runs": certified["count"], "pass": certified["pass"]}},
    }  # fmt: skip


# --------------------------------------------------------------------------------------
PAGES = {
    "certificate": (certificate_page, lambda: have("certify")),
    "anatomy": (anatomy_page, lambda: have("stock_traced", "gainbox_traced")),
    "fidelity": (fidelity_page, lambda: have("nominal")),
    "altitude": (altitude_page, lambda: have("altimeter", "terminal")),
}


def write(name: str, data: dict) -> Path:
    FIGURES.mkdir(exist_ok=True)
    target = FIGURES / f"data_{name}.js"
    body = json.dumps(data, separators=(",", ":"), allow_nan=False)
    target.write_text(f"window.RECORDS = {body};\n", encoding="utf-8", newline="\n")
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="*", choices=[*PAGES, []], default=[])
    parser.add_argument("--stand-in", help="draw the certificate page from another record (layout work only)")
    args = parser.parse_args()
    for name in args.pages or list(PAGES):
        build, ready = PAGES[name]
        if name == "certificate" and args.stand_in:
            target = write(name, certificate_page(args.stand_in))
        elif not ready():
            print(f"skip  {name}: records missing")
            continue
        else:
            target = write(name, build())
        print(f"wrote {target.relative_to(ROOT)}  ({target.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
