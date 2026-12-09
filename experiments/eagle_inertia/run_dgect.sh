#!/usr/bin/env bash
# Arm DGECT: arm DGEC (Eagle's inertia; the Luminary 099 DAP with the trim gimbal and the rate and AOS estimator;
# Eagle's centre of gravity off the thrust axis, the gimbal starting at the trim), with the example guidance aiming the
# thrust instead of the body axis (patch_controller_aim.py, patch_main_aim.py: the low-passed gimbal angles, tau 20 s);
# over the first arms' plan (48 descents at 0 and +1 m). Forecast: dgect_prediction.json (written first; its sha256 is
# logged at launch). The working copy's main.py and controller are patched here and restored at the end.
set -uo pipefail
source ~/elodin-venv/bin/activate; source ~/.cargo/env; export PATH=~/.local/bin:$PATH
W=${W:-~/elodin-work/how-many-runs}  # the working copy the campaigns run in
SRC=${SRC:-$(cd "$(dirname "$0")/../.." && pwd)}  # this repository (the flights ran it from a Windows checkout)
E=$SRC/experiments/eagle_inertia
LOG=$E/dgect_log.txt
ARM=DGECT
echo "start $ARM $(date)" >> $LOG
(cd $E && sha256sum dgect_prediction.json && cat dgect_prediction.sha256) >> $LOG
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
cp $E/sim.py $W/apollo/sim.py
cp $E/lm_dap.py $W/apollo/lm_dap.py
python $E/patch_main_dge.py $W/apollo/main.py >> $LOG 2>&1 || exit 1
python $E/patch_main_aim.py $W/apollo/main.py >> $LOG 2>&1 || exit 1
python $E/patch_controller_aim.py $W/apollo/controller/src/main.rs >> $LOG 2>&1 || exit 1
mkdir -p $W/campaigns/eagle_inertia; cp $E/plan.csv $W/campaigns/eagle_inertia/plan.csv
cd $W
rm -rf results/ei_$ARM out/ei_$ARM
scripts/run_campaign.sh eagle_inertia ei_$ARM 12 $E/campaign_$ARM.toml >> $LOG 2>&1
apollo/controller/target/release/apollo-lander-controller --selftest >> $LOG 2>&1
python scripts/thin_trace.py tail out/ei_$ARM results/ei_$ARM/traces.csv --from 380 >> $LOG 2>&1
# From the full traces, as run_dgec.sh (RCS propellant at 380 s and at contact; the gimbal from 380 s to contact; the
# estimator against the truth; the gimbal against the trim; velocities at contact and from 440 s), plus the aim: the
# filtered angles the guidance aimed with against the trim, rows without them, the gimbal minus the aim from 440 s (the
# lean the guidance did not cancel), and the pitch from 440 s.
python - >> $LOG 2>&1 <<PY
import csv, glob, math, os, statistics
fr = open("results/ei_$ARM/rcs_from_380.csv", "w")
fr.write("run_id,rcs_380_kg,rcs_contact_kg\n")
fs = open("results/ei_$ARM/dg_stats.csv", "w")
cols = ["run_id", "gts_380", "rcs_380", "tg_380", "na_380", "gts_c", "rcs_c", "tg_c", "na_c", "gq_380_deg",
        "gq_max_380_deg", "gr_max_380_deg", "gq_rms_380_deg", "g_max_all_deg", "allow_frac_380", "allow_frac_all",
        "trim_q_0_deg", "trim_r_0_deg", "trim_q_380_deg", "trim_q_c_deg", "trim_r_c_deg", "gq_off_max_380_deg",
        "gr_off_max_380_deg", "gq_off_rms_380_deg", "gr_off_rms_380_deg", "g_off_max_all_deg", "gq_off_rms_all_deg",
        "vx_c", "vy_c", "vx_med_440", "vy_med_440", "vy_380", "vy_absmax_380",
        "aim_nan_rows", "aim_q_c_deg", "aim_r_c_deg", "aim_off_trim_max_380_deg", "aim_off_trim_max_all_deg",
        "aim_q_off_trim_rms_all_deg", "gq_minus_aim_mean_440_deg", "gr_minus_aim_mean_440_deg", "pitch_med_440_deg"]
fs.write(",".join(cols) + "\n")
ft = open("results/ei_$ARM/dg_traces.csv", "w")
ft.write("run_id,t_s,gimbal_q_deg,gimbal_r_deg,dg_allowgts,dg_gts,dg_rcs,est_wq_dps,true_wq_dps,est_aq,true_aq,"
         "trim_q_deg,trim_r_deg,vy_mps,aim_q_deg,aim_r_deg\n")
fe = open("results/ei_$ARM/est_stats.csv", "w")
ecols = ["run_id", "wq_err_rms_380", "wq_err_max_380", "wr_err_rms_380", "wr_err_max_380", "wp_err_rms_380",
         "wp_err_max_380", "aq_err_rms_380", "aq_err_max_380", "aq_true_rms_380", "ar_err_rms_380", "ar_err_max_380",
         "wq_err_rms_all", "wr_err_rms_all", "aq_err_rms_all", "traps_p_380", "traps_q_380", "traps_r_380",
         "traps_p_c", "traps_q_c", "traps_r_c"]
fe.write(",".join(ecols) + "\n")
fa = open("results/ei_$ARM/aim_early.csv", "w")
fa.write("run_id,t_s,pitch_deg,aim_q_deg,trim_q_deg,gimbal_q_deg,rcs_propellant_kg,x_m,y_m,altitude_m,vx_mps,vy_mps\n")


def rms(x):
    return math.sqrt(sum(v * v for v in x) / len(x)) if x else float("nan")


def amax(x):
    return max(map(abs, x)) if x else float("nan")


for f in sorted(glob.glob("out/ei_$ARM/trace_*.csv")):
    rid = os.path.basename(f)[6:-4]
    r380 = rc = None
    a380 = ac = None
    gq, gr, allow, allow_all, gall = [], [], [], [], 0.0
    oq, orr, oq_all, oall = [], [], [], 0.0
    ew = {k: [] for k in "pqr"}
    ewa = {k: [] for k in "qr"}
    ea = {k: [] for k in "qr"}
    eaa, ta = [], []
    tr380 = trc = None
    trim0 = trim380 = trimc = None
    vxl, vyl, vy380 = [], [], []
    vc = None
    aim_nan, aimc, aoff380, aoff_all, aq_all, gma_q, gma_r, pl = 0, None, [], [], [], [], [], []
    for row in csv.DictReader(open(f)):
        t = float(row["t_s"])
        if float(row["landed"]) > 0.5:
            rc = float(row["rcs_propellant_kg"])
            break
        q, r = float(row["gimbal_q_deg"]), float(row["gimbal_r_deg"])
        tq, trr = float(row["trim_q_deg"]), float(row["trim_r_deg"])
        aq_, ar_ = float(row["aim_q_deg"]), float(row["aim_r_deg"])
        vx, vy = float(row["vx_mps"]), float(row["vy_mps"])
        if trim0 is None:
            trim0 = (tq, trr)
        trimc = (tq, trr)
        vc = (vx, vy)
        if math.isnan(aq_) or math.isnan(ar_):
            aim_nan += 1
        else:
            aimc = (aq_, ar_)
            ao = max(abs(aq_ - tq), abs(ar_ - trr))
            aoff_all.append(ao)
            aq_all.append(aq_ - tq)
            if t >= 380.0:
                aoff380.append(ao)
            if t >= 440.0:
                gma_q.append(q - aq_)
                gma_r.append(r - ar_)
        if t <= 120.0:
            fa.write(f"{rid},{t:.3f},{row['pitch_deg']},{aq_:.6g},{tq:.6g},{q:.6g},{row['rcs_propellant_kg']},"
                     f"{row['x_m']},{row['y_m']},{row['altitude_m']},{vx:.6g},{vy:.6g}\n")
        cnt = [float(row[k]) for k in ("dg_gts", "dg_rcs", "dg_timegmbl", "dg_notallow")]
        traps = [float(row[k]) for k in ("traps_p", "traps_q", "traps_r")]
        gall = max(gall, abs(q), abs(r))
        oall = max(oall, abs(q - tq), abs(r - trr))
        oq_all.append(q - tq)
        allow_all.append(float(row["dg_allowgts"]))
        ac = (cnt, q)
        trc = traps
        dw = {k: float(row[f"est_w{k}_dps"]) - float(row[f"true_w{k}_dps"]) for k in "pqr"}
        da = {k: float(row[f"est_a{k}"]) - float(row[f"true_a{k}"]) for k in "qr"}
        ewa["q"].append(dw["q"]); ewa["r"].append(dw["r"]); eaa.append(da["q"])
        if t >= 440.0:
            vxl.append(vx); vyl.append(vy); pl.append(float(row["pitch_deg"]))
        if t >= 380.0:
            if r380 is None:
                r380 = float(row["rcs_propellant_kg"])
                a380 = (cnt, q)
                tr380 = traps
                trim380 = tq
            gq.append(q); gr.append(r); allow.append(float(row["dg_allowgts"]))
            oq.append(q - tq); orr.append(r - trr); vy380.append(vy)
            for k in "pqr":
                ew[k].append(dw[k])
            for k in "qr":
                ea[k].append(da[k])
            ta.append(float(row["true_aq"]))
            ft.write(f"{rid},{t:.3f},{q:.5g},{r:.5g},{row['dg_allowgts']},{cnt[0]:.0f},{cnt[1]:.0f},"
                     f"{float(row['est_wq_dps']):.5g},{float(row['true_wq_dps']):.5g},{float(row['est_aq']):.5g},"
                     f"{float(row['true_aq']):.5g},{tq:.6g},{trr:.6g},{vy:.6g},{aq_:.6g},{ar_:.6g}\n")
    fr.write(f"{rid},{r380},{rc}\n")
    if a380 is None:
        continue
    med = lambda x: statistics.median(x) if x else float("nan")  # noqa: E731
    mean = lambda x: statistics.mean(x) if x else float("nan")  # noqa: E731
    fs.write(",".join(str(x) for x in [rid, *a380[0], *ac[0], round(a380[1], 4), round(max(map(abs, gq)), 4),
             round(max(map(abs, gr)), 4), round(math.sqrt(sum(x * x for x in gq) / len(gq)), 4), round(gall, 4),
             round(sum(allow) / len(allow), 4), round(sum(allow_all) / len(allow_all), 4),
             round(trim0[0], 5), round(trim0[1], 5), round(trim380, 5), round(trimc[0], 5), round(trimc[1], 5),
             round(amax(oq), 4), round(amax(orr), 4), round(rms(oq), 4), round(rms(orr), 4), round(oall, 4),
             round(rms(oq_all), 4), round(vc[0], 5), round(vc[1], 5), round(med(vxl), 5), round(med(vyl), 5),
             round(vy380[0], 5), round(amax(vy380), 5),
             aim_nan, round(aimc[0], 5) if aimc else "nan", round(aimc[1], 5) if aimc else "nan",
             round(max(aoff380), 5) if aoff380 else "nan", round(max(aoff_all), 5) if aoff_all else "nan",
             round(rms(aq_all), 5), round(mean(gma_q), 5), round(mean(gma_r), 5), round(med(pl), 4)]) + "\n")
    fe.write(",".join(str(x) for x in [rid, round(rms(ew["q"]), 5), round(amax(ew["q"]), 5), round(rms(ew["r"]), 5),
             round(amax(ew["r"]), 5), round(rms(ew["p"]), 5), round(amax(ew["p"]), 5), round(rms(ea["q"]), 7),
             round(amax(ea["q"]), 7), round(rms(ta), 7), round(rms(ea["r"]), 7), round(amax(ea["r"]), 7),
             round(rms(ewa["q"]), 5), round(rms(ewa["r"]), 5), round(rms(eaa), 7), *tr380, *trc]) + "\n")
print("rcs_from_380.csv, dg_stats.csv, dg_traces.csv, est_stats.csv, aim_early.csv written")
PY
mkdir -p $E/results; rm -rf $E/results/ei_$ARM; cp -r results/ei_$ARM $E/results/
echo "done $ARM $(date)" >> $LOG
# Restore the working copy to the repository's apollo/ (main.py, controller, sim.py) and rebuild the controller.
# rsync keeps the repository file's older mtime, so main.rs is touched first: otherwise cargo keeps the patched binary
# (as it did on the first run of this script; rebuilt by hand, see dgect_log.txt).
rsync -a --exclude out --exclude results --exclude .git $SRC/ $W/
touch apollo/controller/src/main.rs
cargo build --release --manifest-path apollo/controller/Cargo.toml >> $LOG 2>&1
(cmp -s $SRC/apollo/main.py apollo/main.py && cmp -s $SRC/apollo/controller/src/main.rs apollo/controller/src/main.rs \
  && ! grep -q STATE_F64S_AIM apollo/controller/src/main.rs \
  && ! grep -a -q "aim selftest" apollo/controller/target/release/apollo-lander-controller \
  && echo "working copy restored $(date)") >> $LOG 2>&1
