#!/usr/bin/env bash
# The Luminary 099 DAP with the trim gimbal and Luminary's rate and AOS estimator (variant DGE): as DG, except that the
# jet laws, GTS, TIMEGMBL and 1/ACCONT see OMEGA from the CDU angles through the trap filter and AOS from the
# estimator, over the first arms' plan (48 descents at 0 and +1 m). Forecast: dge_prediction.json (written first; its
# sha256 is logged at launch).
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
LOG=$E/dge_log.txt
ARM=DGE
echo "start $ARM $(date)" >> $LOG
(cd $E && sha256sum dge_prediction.json && cat dge_prediction.sha256) >> $LOG
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim.py $W/apollo/sim.py
cp $E/lm_dap.py $W/apollo/lm_dap.py
python $E/patch_main_dge.py $W/apollo/main.py >> $LOG 2>&1 || exit 1
mkdir -p $W/campaigns/eagle_inertia; cp $E/plan.csv $W/campaigns/eagle_inertia/plan.csv
cd $W
rm -rf results/ei_$ARM out/ei_$ARM
scripts/run_campaign.sh eagle_inertia ei_$ARM 12 $E/campaign_$ARM.toml >> $LOG 2>&1
python scripts/thin_trace.py tail out/ei_$ARM results/ei_$ARM/traces.csv --from 380 >> $LOG 2>&1
# From the full traces: RCS propellant at 380 s and at contact, the trim gimbal from 380 s to contact (as run_dg.sh),
# and the estimator against the truth (counters are running totals in dge_state; contact = the last row before landed).
python - >> $LOG 2>&1 <<PY
import csv, glob, math, os
fr = open("results/ei_$ARM/rcs_from_380.csv", "w")
fr.write("run_id,rcs_380_kg,rcs_contact_kg\n")
fs = open("results/ei_$ARM/dg_stats.csv", "w")
cols = ["run_id", "gts_380", "rcs_380", "tg_380", "na_380", "gts_c", "rcs_c", "tg_c", "na_c", "gq_380_deg",
        "gq_max_380_deg", "gr_max_380_deg", "gq_rms_380_deg", "g_max_all_deg", "allow_frac_380", "allow_frac_all"]
fs.write(",".join(cols) + "\n")
ft = open("results/ei_$ARM/dg_traces.csv", "w")
ft.write("run_id,t_s,gimbal_q_deg,gimbal_r_deg,dg_allowgts,dg_gts,dg_rcs,est_wq_dps,true_wq_dps,est_aq,true_aq\n")
fe = open("results/ei_$ARM/est_stats.csv", "w")
ecols = ["run_id", "wq_err_rms_380", "wq_err_max_380", "wr_err_rms_380", "wr_err_max_380", "wp_err_rms_380",
         "wp_err_max_380", "aq_err_rms_380", "aq_err_max_380", "aq_true_rms_380", "ar_err_rms_380", "ar_err_max_380",
         "wq_err_rms_all", "wr_err_rms_all", "aq_err_rms_all", "traps_p_380", "traps_q_380", "traps_r_380",
         "traps_p_c", "traps_q_c", "traps_r_c"]
fe.write(",".join(ecols) + "\n")


def rms(x):
    return math.sqrt(sum(v * v for v in x) / len(x)) if x else float("nan")


def amax(x):
    return max(map(abs, x)) if x else float("nan")


for f in sorted(glob.glob("out/ei_$ARM/trace_*.csv")):
    rid = os.path.basename(f)[6:-4]
    r380 = rc = None
    a380 = ac = None
    gq, gr, allow, allow_all, gall = [], [], [], [], 0.0
    ew = {k: [] for k in "pqr"}
    ewa = {k: [] for k in "qr"}
    ea = {k: [] for k in "qr"}
    eaa, ta = [], []
    tr380 = trc = None
    for row in csv.DictReader(open(f)):
        t = float(row["t_s"])
        if float(row["landed"]) > 0.5:
            rc = float(row["rcs_propellant_kg"])
            break
        q, r = float(row["gimbal_q_deg"]), float(row["gimbal_r_deg"])
        cnt = [float(row[k]) for k in ("dg_gts", "dg_rcs", "dg_timegmbl", "dg_notallow")]
        traps = [float(row[k]) for k in ("traps_p", "traps_q", "traps_r")]
        gall = max(gall, abs(q), abs(r))
        allow_all.append(float(row["dg_allowgts"]))
        ac = (cnt, q)
        trc = traps
        dw = {k: float(row[f"est_w{k}_dps"]) - float(row[f"true_w{k}_dps"]) for k in "pqr"}
        da = {k: float(row[f"est_a{k}"]) - float(row[f"true_a{k}"]) for k in "qr"}
        ewa["q"].append(dw["q"]); ewa["r"].append(dw["r"]); eaa.append(da["q"])
        if t >= 380.0:
            if r380 is None:
                r380 = float(row["rcs_propellant_kg"])
                a380 = (cnt, q)
                tr380 = traps
            gq.append(q); gr.append(r); allow.append(float(row["dg_allowgts"]))
            for k in "pqr":
                ew[k].append(dw[k])
            for k in "qr":
                ea[k].append(da[k])
            ta.append(float(row["true_aq"]))
            ft.write(f"{rid},{t:.3f},{q:.5g},{r:.5g},{row['dg_allowgts']},{cnt[0]:.0f},{cnt[1]:.0f},"
                     f"{float(row['est_wq_dps']):.5g},{float(row['true_wq_dps']):.5g},{float(row['est_aq']):.5g},"
                     f"{float(row['true_aq']):.5g}\n")
    fr.write(f"{rid},{r380},{rc}\n")
    if a380 is None:
        continue
    fs.write(",".join(str(x) for x in [rid, *a380[0], *ac[0], round(a380[1], 4), round(max(map(abs, gq)), 4),
             round(max(map(abs, gr)), 4), round(math.sqrt(sum(x * x for x in gq) / len(gq)), 4), round(gall, 4),
             round(sum(allow) / len(allow), 4), round(sum(allow_all) / len(allow_all), 4)]) + "\n")
    fe.write(",".join(str(x) for x in [rid, round(rms(ew["q"]), 5), round(amax(ew["q"]), 5), round(rms(ew["r"]), 5),
             round(amax(ew["r"]), 5), round(rms(ew["p"]), 5), round(amax(ew["p"]), 5), round(rms(ea["q"]), 7),
             round(amax(ea["q"]), 7), round(rms(ta), 7), round(rms(ea["r"]), 7), round(amax(ea["r"]), 7),
             round(rms(ewa["q"]), 5), round(rms(ewa["r"]), 5), round(rms(eaa), 7), *tr380, *trc]) + "\n")
print("rcs_from_380.csv, dg_stats.csv, dg_traces.csv, est_stats.csv written")
PY
mkdir -p $E/results; rm -rf $E/results/ei_$ARM; cp -r results/ei_$ARM $E/results/
echo "done $ARM $(date)" >> $LOG
