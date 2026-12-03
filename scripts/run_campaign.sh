#!/usr/bin/env bash
# Run one planned campaign and keep its record.
#
#   scripts/run_campaign.sh <plan-name> [label] [workers] [campaign.toml]
#
# Reads campaigns/<plan-name>/plan.csv, executes it with `elodin monte-carlo run`, and
# copies the small files that make up the record (plan, results, summary, resolved
# settings) to results/<label>/. Per-run databases and logs stay in out/<label>/.
# Run from the repository root, on Linux or macOS, with `elodin` and `cargo` on PATH.
set -euo pipefail

plan_name="$1"
label="${2:-$plan_name}"
workers="${3:-}"
campaign="${4:-campaigns/campaign.toml}"

plan="campaigns/$plan_name/plan.csv"
out="out/$label"
record="results/$label"

[ -f "$plan" ] || { echo "missing $plan (python scripts/make_plans.py $plan_name)" >&2; exit 2; }
if [ -e "$record/results.csv" ]; then
  echo "refusing to overwrite $record: a campaign record already exists" >&2
  exit 3
fi

rm -rf "$out"
args=(apollo/main.py --campaign "$campaign" --plan "$plan" --out "$out")
[ -n "$workers" ] && args+=(--workers "$workers")
elodin monte-carlo run "${args[@]}"

mkdir -p "$record"
cp "$plan" "$record/plan.csv"
for name in results.csv summary.json campaign.resolved.json campaign_summary.txt; do
  cp "$out/$name" "$record/$name"
done
echo "record: $record ($(($(wc -l < "$record/results.csv") - 1)) rows)"
