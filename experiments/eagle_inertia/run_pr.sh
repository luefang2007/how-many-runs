#!/usr/bin/env bash
# Arm PR: the change proposed upstream (branch fix/apollo-lander-eagle-inertia; its sim.py is sim_pr.py here):
# Eagle's moments of inertia per kg at landing, times the mass; the gains as shipped. Forecast: pr_prediction.json
# (written first; its sha256 is logged at launch). One campaign at a time, 12 workers:
#   1. smoke      plan_smoke_D.csv through the working copy (descent 7 at 0 and +1 m)
#   2. stock30    the example's own campaign (spec.toml, 30 runs) from an elodin tree with sim_pr.py
#   3. stock300   spec.toml at 300 samples from the same tree; then the shipped sim.py on the same plan
#   4. replay     plan.csv (48 descents at 0 and +1 m) through the working copy, traced
#   5. sweep      campaigns/altimeter/plan.csv (the 48 descents at 21 errors) through the working copy
# ELODIN: an elodin checkout (examples/apollo-lander as of main 40be345); each tree replaces only its sim.py.
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
T=${T:-~/elodin-work/pr-inertia}  # the elodin trees: $T/pr (sim_pr.py) and $T/ship (apollo/sim.py, as shipped)
: "${ELODIN:?set ELODIN to an elodin checkout}"
LOG=$E/pr_log.txt
echo "start PR $(date)" >> $LOG
(cd $E && sha256sum pr_prediction.json && cat pr_prediction.json.sha256) >> $LOG
if pgrep -x elodin > /dev/null || pgrep -f target/release/apollo-lander-controller > /dev/null; then
  echo "an elodin process is running; stop it first" >> $LOG; exit 1
fi

# 1. smoke, through the working copy with the PR's sim
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim_pr.py $W/apollo/sim.py
mkdir -p $W/campaigns/eagle_inertia $W/campaigns/eagle_inertia_smoke
cp $E/plan.csv $W/campaigns/eagle_inertia/plan.csv
cp $E/plan_smoke_D.csv $W/campaigns/eagle_inertia_smoke/plan.csv
cd $W
rm -rf results/ei_PRsmoke out/ei_PRsmoke
scripts/run_campaign.sh eagle_inertia_smoke ei_PRsmoke 2 $E/campaign_PRsmoke.toml >> $LOG 2>&1 || { echo "smoke failed" >> $LOG; exit 1; }
python - >> $LOG 2>&1 <<'PY'
import csv
rows = list(csv.DictReader(open("results/ei_PRsmoke/results.csv")))
print("smoke:", [(r["run_id"], r["status"], r["soft_landing"], r["horizontal_speed_mps"], r.get("udp_timeouts")) for r in rows])
assert len(rows) == 2 and all(r["soft_landing"].lower() == "true" for r in rows)
PY
[ $? -eq 0 ] || { echo "smoke not soft" >> $LOG; exit 1; }
mkdir -p $E/results; rm -rf $E/results/ei_PRsmoke; cp -r results/ei_PRsmoke $E/results/

# 2-3. the example's own campaign, from two elodin trees that differ only in sim.py
for v in pr ship; do
  mkdir -p $T/$v/examples
  rsync -a --delete --exclude controller/target $ELODIN/examples/apollo-lander/ $T/$v/examples/apollo-lander/
done
cp $E/sim_pr.py $T/pr/examples/apollo-lander/sim.py
cp $SRC/apollo/sim.py $T/ship/examples/apollo-lander/sim.py
sed 's/^n_samples = 30$/n_samples = 300/' $T/pr/examples/apollo-lander/spec.toml > $T/spec300.toml
grep -q '^n_samples = 300$' $T/spec300.toml || { echo "spec300 not made" >> $LOG; exit 1; }

stock() {  # label tree, then --spec FILE or --plan FILE
  local label=$1 tree=$2; shift 2
  echo "$label start $(date)" >> $LOG
  rm -rf $T/out/$label
  (cd $T/$tree && elodin monte-carlo run examples/apollo-lander/main.py --campaign $E/campaign_pr_stock.toml \
     "$@" --out $T/out/$label --workers 12) >> $LOG 2>&1
  rm -rf $E/results/$label; mkdir -p $E/results/$label
  for f in plan.csv results.csv summary.json campaign.resolved.json campaign_summary.txt \
           post_campaign/apollo_lander_report.txt; do
    cp $T/out/$label/$f $E/results/$label/ 2>> $LOG
  done
  echo "$label done $(date)" >> $LOG
}
stock pr_stock30 pr --spec $T/pr/examples/apollo-lander/spec.toml
stock pr_stock300 pr --spec $T/spec300.toml
cp $T/spec300.toml $E/results/pr_stock300/spec300.toml
stock ship_stock300 ship --plan $T/out/pr_stock300/plan.csv

# 4-5. replay and sweep, through the working copy
cd $W
for arm in PR PR_sweep; do rm -rf results/ei_$arm out/ei_$arm; done
echo "replay start $(date)" >> $LOG
scripts/run_campaign.sh eagle_inertia ei_PR 12 $E/campaign_PR.toml >> $LOG 2>&1
python scripts/thin_trace.py tail out/ei_PR results/ei_PR/traces.csv --from 380 >> $LOG 2>&1
rm -rf $E/results/ei_PR; cp -r results/ei_PR $E/results/
echo "sweep start $(date)" >> $LOG
scripts/run_campaign.sh altimeter ei_PR_sweep 12 $E/campaign_PR_sweep.toml >> $LOG 2>&1
rm -rf $E/results/ei_PR_sweep; cp -r results/ei_PR_sweep $E/results/
echo "done PR $(date)" >> $LOG
