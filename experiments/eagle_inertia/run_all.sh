#!/usr/bin/env bash
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
LOG=$E/run_log.txt
echo "start $(date)" >> $LOG
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim.py $W/apollo/sim.py
mkdir -p $W/campaigns/eagle_inertia; cp $E/plan.csv $W/campaigns/eagle_inertia/plan.csv
cd $W
for a in base A B; do
  echo "arm $a start $(date)" >> $LOG
  rm -rf results/ei_$a
  scripts/run_campaign.sh eagle_inertia ei_$a 12 $SRC/experiments/eagle_inertia/campaign_$a.toml >> $LOG 2>&1
  python scripts/thin_trace.py tail out/ei_$a results/ei_$a/traces.csv --from 380 >> $LOG 2>&1
  mkdir -p $E/results; cp -r results/ei_$a $E/results/
  echo "arm $a done $(date)" >> $LOG
done
echo "all done $(date)" >> $LOG
