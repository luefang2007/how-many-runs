#!/usr/bin/env bash
# The Luminary 099 DAP arm (variant D): Eagle's inertia, the PD replaced by lm_dap.py's on/off RCS law,
# over the first arms' plan (48 descents at 0 and +1 m). Forecast: dap_prediction.json (written first).
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
LOG=$E/dap_log.txt
ARM=${1:-D}
echo "start $ARM $(date)" >> $LOG
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim.py $W/apollo/sim.py
cp $E/lm_dap.py $W/apollo/lm_dap.py
mkdir -p $W/campaigns/eagle_inertia; cp $E/plan.csv $W/campaigns/eagle_inertia/plan.csv
cd $W
rm -rf results/ei_$ARM
scripts/run_campaign.sh eagle_inertia ei_$ARM 12 $E/campaign_$ARM.toml >> $LOG 2>&1
python scripts/thin_trace.py tail out/ei_$ARM results/ei_$ARM/traces.csv --from 380 >> $LOG 2>&1
# RCS propellant at 380 s and at contact, from the full traces (the thinned one drops the column)
python - >> $LOG 2>&1 <<PY
import csv, glob, os
with open("results/ei_$ARM/rcs_from_380.csv", "w") as out:
    out.write("run_id,rcs_380_kg,rcs_contact_kg\n")
    for f in sorted(glob.glob("out/ei_$ARM/trace_*.csv")):
        r380 = rc = None
        for row in csv.DictReader(open(f)):
            if r380 is None and float(row["t_s"]) >= 380.0:
                r380 = float(row["rcs_propellant_kg"])
            if float(row["landed"]) > 0.5:
                rc = float(row["rcs_propellant_kg"])
                break
        out.write(f"{os.path.basename(f)[6:-4]},{r380},{rc}\n")
print("rcs_from_380.csv written")
PY
mkdir -p $E/results; rm -rf $E/results/ei_$ARM; cp -r results/ei_$ARM $E/results/
echo "done $ARM $(date)" >> $LOG
