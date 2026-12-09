#!/usr/bin/env bash
# Arm A (Eagle's inertia, the example's gains) over the altimeter sweep's plan:
# 21 errors x the same 48 descents. Forecast: sweep_prediction.json (written first).
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
LOG=$E/sweep_log.txt
echo "start $(date)" >> $LOG
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim.py $W/apollo/sim.py
cd $W
rm -rf results/ei_A_sweep
scripts/run_campaign.sh altimeter ei_A_sweep 12 $E/campaign_A_sweep.toml >> $LOG 2>&1
mkdir -p $E/results; cp -r results/ei_A_sweep $E/results/
echo "done $(date)" >> $LOG
