# experiments/eagle_inertia

The records behind section 7 of the [README](../../README.md#7-where-the-swing-comes-from):
`apollo-lander` flown on Eagle's moments of inertia, then with a port of Luminary 099's
attitude autopilot, to find where the 33-second swing of section 5 comes from. 14
campaigns, 2,256 flights, all on 7 December 2026, in WSL 2 on one laptop, with Elodin
0.21.1 and 12 workers. Nothing in `apollo/` was changed. Each arm copies its own sim into
a working copy and, where it needs to, patches the working copy's `main.py` and
controller.

## The arms

Every arm but the sweep flies `plan.csv`: the 48 descents of `campaigns/replay/plan.csv`,
each once with no altimeter error and once with +1 m (`meta.altimeter_bias_m`), 96
flights. The sweep flies `campaigns/altimeter/plan.csv`, the same 48 descents at 21 errors
from −8 to +8 m, 1,008 flights.

| arm | what it changes | flew with | run by | forecast |
| --- | --- | --- | --- | --- |
| `base` | nothing: the example as shipped | `sim_v1.py` | `run_all.sh` | `prediction.json` |
| `A` | the moments of inertia scaled per axis to Eagle's at nominal touchdown (Apollo 11 Mission Report, Table A-I: roll × 0.422, pitch × 0.385, yaw × 0.568); gains unchanged | `sim_v1.py` | `run_all.sh` | `prediction.json` |
| `B` | as A, with the attitude gains scaled by the same factors | `sim_v1.py` | `run_all.sh` | `prediction.json` |
| `A_sweep` | A over the altimeter sweep | `sim_v1.py` | `run_sweep.sh` | `sweep_prediction.json` |
| `W1.25` … `W6.3` | A's inertia; the attitude loop's natural frequency times 1.25, 1.611, 2.5, 4.2 or 6.3, its damping ratio kept at 0.913 | `sim_v2_W.py` | `run_bw.sh` | `bandwidth_prediction.json` |
| `D` | A's inertia; the PD replaced by Luminary 099's RCS jet law (`lm_dap.py`): on/off jets timed every 100 ms, a 1.0° deadband, true body rates, no trim gimbal | `sim_v3_D.py` | `run_dap.sh` | `dap_prediction.json` |
| `DG` | D, with the descent engine on Luminary's trim gimbal (GTS: 0.2°/s, ±6°) | `sim_v4_DG.py` | `run_dg.sh` | `dg_prediction.json` |
| `DGE` | DG, with the body rates and the offset acceleration (AOS) taken from Luminary's own estimator, which reads quantized IMU angles | `sim_v5_DGE.py` | `run_dge.sh` | `dge_prediction.json` |
| `DGEC` | DGE, with Eagle's centre of gravity off the thrust axis (Table A-I) and the gimbal starting at the trim | `sim.py` | `run_dgec.sh` | `dgec_prediction.json` |
| `DGECT` | DGEC, with the example's guidance aiming the thrust instead of the body axis (it low-passes the gimbal angles, τ = 20 s) | `sim.py` | `run_dgect.sh` | `dgect_prediction.json` |

`campaign_<arm>.toml` sets each arm's environment (`APOLLO_INERTIA_VARIANT`,
`APOLLO_WN_SCALE`, `APOLLO_DAP_DB_DEG`, `APOLLO_GUIDANCE_AIM`, the trace). Before each
Luminary arm, and after its forecast, a smoke campaign (`campaign_*smoke.toml`) flew
descent 7 twice (`plan_smoke_D.csv`).

## The forecasts

Each forecast was written before the arm it governs flew, by the `predict_*.py` beside
it, which refuses to overwrite its output. `sha256sum -c *.sha256` checks them;
`prediction.json`, the first, has no hash file. None of them was committed before its
flight: this folder was first committed on 9 December. The times are as recorded: the
forecasts' file times are Windows', the flights' are the WSL clock's, which ran 57 s
ahead.

| forecast | sha256 begins | written | first flight it governs (WSL) |
| --- | --- | ---: | ---: |
| `prediction.json` (base, A, B) | | 03:30:41 | 03:32:26 |
| `sweep_prediction.json` | `aacca2e3c460a4dc` | 03:53:35 | 03:55:23 |
| `bandwidth_prediction.json` | `d3aa7a863e2073d9` | 08:07:43 | 08:12:09 |
| `dap_prediction.json` | `c6f02bcfc67ec761` | 12:13:48 | 12:18:21 (smoke) |
| `dg_prediction.json` | `6af8ceb9ab892808` | 18:34:05 | 18:38:57 (smoke) |
| `dge_prediction.json` | `07bb84362b4eb4d2` | 20:06:53 | 20:08:23 (smoke) |
| `dgec_prediction.json` | `3074c56b236da518` | 20:39:28 | 20:40:48 (smoke) |
| `dgect_prediction.json` | `571a0b17735619ce` | 22:26:17 | 22:28:09 (smoke) |

Before writing some of them I checked the forecast's model on arms already flown:
`bandwidth_check.txt`, `dap_check.txt`, `dgec_detrend_check.txt`.

## Re-running the analyses

The long traces are stored gzipped. Unpack them first, keeping the archives:

```sh
gunzip -k experiments/eagle_inertia/results/*/*.csv.gz
```

Then, from the repository, with Python 3.11+, numpy, pandas and scipy:

```sh
python -I experiments/eagle_inertia/analyze_sweep.py .        # sweep_analysis.txt
python -I experiments/eagle_inertia/analyze_bandwidth.py .    # bandwidth_analysis.txt (bandwidth_flown.json: its rows as JSON)
python -I experiments/eagle_inertia/analyze_dap.py . DGEC     # dgec_analysis.txt; also D, DG, DGE, DGECT
python -I experiments/eagle_inertia/dgect_extra.py .          # dgect_extra_out.txt; also dg_, dge_, dgec_extra.py
python -I experiments/eagle_inertia/figure_data_sweep.py .    # figures/data_altitude_inertia.js
python -I experiments/eagle_inertia/figure_data_swing.py .    # figures/data_swing.js
cd experiments/eagle_inertia && python -I test_lm_dap.py       # the port's checks, a few minutes
```

Each prints what the stored output holds, with three exceptions:

- `analyze_dap.py` gained the forecast-hash line and a few fields (the drift after 440 s,
  the swing measured about it) after D, DG and DGE were analysed. On those arms it prints
  the stored numbers plus the new ones, and it rewrites `dap_flown_<arm>.json` the same
  way.
- `dg_extra_out.txt` and `dge_extra_out.txt` end with the output of `late_rcs_wsl.py`.
- `analysis.txt` (base, A, B) was printed by a script that was not kept.
  `analyze_bandwidth.py` recomputes its failures, medians and swing measures from the
  records (the base, B and A rows of `bandwidth_analysis.txt`), and
  `figure_data_swing.py` prints them again for base and A.

The scripts named `*_wsl.py` read the full traces in the working copy
(`out/ei_<arm>/trace_*.csv`, 2.2 GB for all arms), which are not published; their
outputs are (`*_wsl_out.txt`, `dgect_drift_*_out.txt`). `results/ei_<arm>/traces.csv`
keeps every flight's trace from 380 s on, 8 rows a second; the Luminary arms
add the gimbal, the estimator and, for DGECT, the first 120 s (`aim_early.csv`).

## Flying an arm again

Linux or WSL 2 with Elodin 0.21.1 in `~/elodin-venv`, a Rust toolchain and `rsync`. From
the repository:

```sh
experiments/eagle_inertia/run_dg.sh
```

A run script copies this repository (`SRC`, by default the one it sits in) into a working
copy (`W`, by default `~/elodin-work/how-many-runs`), puts the arm's files into its
`apollo/`, applies the patches the arm needs, flies the plan on 12 workers with
`scripts/run_campaign.sh`, thins the traces and copies `results/ei_<arm>` back here.
`run_dgect.sh` restores the working copy's `apollo/` when it is done. Fly one campaign
at a time: campaigns share UDP ports. A 96-flight arm took 2 to 5 minutes on 12 workers,
the sweep 46.

The scripts copy `sim.py`, which holds every variant. Each arm flew the file as it stood
that day, kept as the `sim_v*.py` the table names; only DGEC and DGECT have flown `sim.py`
itself. To fly an earlier arm with the code it flew, copy its file over `sim.py` first.
`test_aim.sh` builds the aiming controller in `/tmp` and runs its checks
(`aim_test_out.txt`).

## The files

- **The sim and the port.** `sim.py`, `sim_v1.py` to `sim_v5_DGE.py`; `lm_dap.py`, the
  Luminary 099 port, with `LM_DAP_NOTES.md` (what was ported, line by line) and
  `test_lm_dap.py`.
- **Patches**, applied to the working copy only. `patch_main_dg.py` and
  `patch_main_dge.py` add the gimbal and estimator columns to the trace;
  `patch_main_aim.py` and `patch_controller_aim.py` carry the gimbal angles to the
  guidance and let it aim the thrust (checked by `aim_bridge_test.py`,
  `aim_quat_check.py`, `test_aim.sh`).
- **Flights.** `plan.csv`, `plan_smoke_D.csv`, `campaign_*.toml`, `run_*.sh`, and their
  logs (`run_log.txt` for base, A and B; `sweep_log.txt`; `bw_log.txt`; `dap_log.txt`;
  `dg_log.txt` to `dgect_log.txt`).
- **Forecasts.** `prediction.json`, `*_prediction.json`, `*.sha256`, `predict_*.py`.
- **Analyses.** `analyze_*.py`, `*_extra.py`, `*_check.py`, `*_wsl.py`, and what they
  printed: `*_analysis.txt`, `*_flown*.json`, `*_out.txt`, `*_check.txt`.
- **Figures.** `figure_data_sweep.py` and `figure_data_swing.py` write the data of
  `figures/altitude_inertia.html` and `figures/swing.html`.
- **`results/ei_<arm>/`**, as the runner wrote them: `plan.csv`, `results.csv`,
  `summary.json`, `campaign.resolved.json`, `campaign_summary.txt`, `traces.csv.gz`;
  from D on `rcs_from_380.csv`, from DG on `dg_stats.csv` and `dg_traces.csv.gz`, from
  DGE on `est_stats.csv`, for DGECT `aim_early.csv.gz`.

For publishing, and after every flight, the run scripts' paths were turned into `SRC`
and `W` (they were written for one machine), home paths in the logs were shortened to
`~`, 15 Python files and four `.sha256` files were given Unix line endings, and the long
traces were gzipped. Nothing else was changed.
