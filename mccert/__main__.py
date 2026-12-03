"""Command line: plan a campaign, certify a record, compare two designs.

    python -m mccert plan --claim 0.99 --expect 0.999
    python -m mccert certify results/certify --claim campaigns/certify/claim.toml
    python -m mccert compare results/ab_stock results/ab_calibrated --design attitude_gain ...

`certify` exits 0 when the gate claim is certified, 1 when it is refuted, 2 when the
evidence is insufficient either way, and 3 when the record is not the declared one.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import binomial, campaign, certificate, paired, sequential


def _plan(args) -> int:
    alpha = 1.0 - args.confidence
    claim = args.claim
    text = certificate._claim_text
    print(f"claim: P(pass) >= {text(claim)} at {text(args.confidence)} confidence")
    print(f"  no failures allowed    {binomial.min_runs(claim, alpha):>7} runs")
    for failures in (1, 2, 3):
        print(f"  {failures} failure{'s' if failures > 1 else ' '} allowed     "
              f"{binomial.min_runs(claim, alpha, failures):>7} runs")  # fmt: skip
    print(f"  looking after every run {sequential.clean_stop(claim, alpha):>6} runs if none fail")
    if args.expect is not None:
        runs, allowed = binomial.plan(claim, args.expect, alpha, args.power)
        zero = binomial.min_runs(claim, alpha)
        print(f"if the true rate is {text(args.expect)}:")
        print(f"  the no-failure campaign passes with probability "
              f"{binomial.power(zero, claim, args.expect, alpha):.1%}")  # fmt: skip
        print(f"  {runs} runs with up to {allowed} failure{'' if allowed == 1 else 's'} pass with probability "
              f"{binomial.power(runs, claim, args.expect, alpha):.1%} (target {args.power:.0%})")  # fmt: skip
    return 0


def _certify(args) -> int:
    claim = certificate.load_claim(args.claim)
    record = campaign.load(args.record, plan=args.plan)
    cert = certificate.build(record, claim)
    if args.out:
        certificate.write(cert, args.out)
    sys.stdout.write(certificate.render(cert))
    return cert["gate"]["exit_code"] if cert["gate"] else 0


def _compare(args) -> int:
    baseline, candidate = campaign.load(args.baseline), campaign.load(args.candidate)
    if not campaign.same_draws(baseline, candidate, ignore=tuple(args.design)):
        print("the two records did not fly the same draws; a paired comparison is not valid")
        return 3
    if baseline.unaccounted or candidate.unaccounted:
        print("unaccounted runs: resolve them before comparing")
        return 3
    alpha = 1.0 - args.confidence
    a, b = baseline.outcomes(), candidate.outcomes()
    table = paired.tabulate(a, b)
    lower = paired.difference_lower_sequence(a, b, alpha)[-1]
    print(f"{table.pairs} paired descents (same draws, two designs)")
    print(f"  both land {table.both_pass}   regressions {table.regression}   "
          f"fixes {table.fix}   both fail {table.both_fail}")  # fmt: skip
    print(f"  P(candidate fails a descent the baseline lands) <= "
          f"{paired.regression_rate_upper(table, alpha):.2%}")  # fmt: skip
    print(f"  pass rate difference, candidate - baseline: {table.difference:+.2%}; "
          f"at least {lower:+.2%} (valid at every look)")  # fmt: skip
    print(f"  exact test that the candidate is worse: p = {paired.mcnemar_exact(table):.4f}")
    worse = paired.mcnemar_exact(table) <= alpha
    return 1 if worse else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mccert", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="how many runs a claim needs")
    plan.add_argument("--claim", type=float, required=True, help="pass rate to certify, e.g. 0.99")
    plan.add_argument("--confidence", type=float, default=0.95)
    plan.add_argument("--expect", type=float, help="the pass rate you believe the system has")
    plan.add_argument("--power", type=float, default=0.9)
    plan.set_defaults(run=_plan)

    certify = commands.add_parser("certify", help="certificate for a campaign record")
    certify.add_argument("record", type=Path, help="directory with plan.csv and results.csv")
    certify.add_argument("--claim", type=Path, required=True, help="claim file (TOML)")
    certify.add_argument("--plan", type=Path, help="the committed plan, if not the record's copy")
    certify.add_argument("--out", type=Path, help="write certificate.json and certificate.txt here")
    certify.set_defaults(run=_certify)

    compare = commands.add_parser("compare", help="two designs flown on the same draws")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument("--design", nargs="*", default=[], help="parameters that differ by design")
    compare.add_argument("--confidence", type=float, default=0.95)
    compare.set_defaults(run=_compare)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
