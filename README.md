# Anchored Soil-Moisture Sensor Fault Repair Across 53 Unseen Stations: Transferable Reconstruction, Fault-Hour Uncertainty and Irrigation Impact

Code for detecting faults in 5 cm soil-moisture readings, repairing them with an anchored LightGBM reconstructor, or
abstaining, with adaptive conformal intervals. The framework is evaluated on NOAA USCRN stations never used in
development and judged by irrigation decisions as well as reconstruction error.

This release contains code, the frozen configurations, the station lists, the fault table and the hyperparameter
table. It contains **no data, no model weights and no results** other than those two tables. Every number can be
regenerated from public USCRN data with the commands below.

## Paper

**Anchored Soil-Moisture Sensor Fault Repair Across 53 Unseen Stations: Transferable Reconstruction, Fault-Hour Uncertainty and Irrigation Impact**

Zafrin Zinat Choudhury, Subrota Sarker Rabin, Md. Faisal Rahman Badal, Afra Tasnia Orchy, Minhaz Uddin Siam and Mahmuda Islam.
Submitted to IEEE IATMSI-2027. The tag `v1.0-iatmsi2027` marks the code as submitted.

## Contents

| Path | What it is |
|---|---|
| `data/` | USCRN `hourly02` download (`download_uscrn.py`), cleaning and eligibility (`clean.py`), chronological splits (`splits.py`), soil texture (`soil.py`) |
| `features/build.py` | Causal features only. The reconstructor never sees the reading it reconstructs; it uses the last trusted 5 cm value. |
| `models/` | Reconstructors (`reconstructors.py`: RF without lags, LightGBM-delta, LOCF, interpolation, Kalman smoother, KNN, SAITS, BRITS) and the anchoring ablation and extra baselines (`variants.py`: RF / LightGBM × absolute / delta, ARX(p), causal Kalman filter) |
| `detectors/` | Rules, CUSUM, cross-depth, Flagit-like, Isolation Forest, LSTM autoencoder, hybrid detector |
| `intervals/` | Split conformal, CQR, adaptive conformal inference (ACI), weighted conformal, local recalibration, gap/rain residual scale |
| `policy/gate.py` | Repair-or-abstain gate and the comparison policies |
| `faults/` | Tuning fault family (`train_family.py`), test fault family (`test_family.py`, never imported by tuning code), input faults, severity grid, placement |
| `irrigation/` | Threshold trigger, FAO-56 bucket, decision metrics |
| `experiments/` | One script per experiment (run order below); `pipeline.py` is the shared online pipeline |
| `edge/` | Export of the compact model to C (`export_m2cgen.py`), the ESP32 PlatformIO project and the laptop latency benchmark. Generated files (exported model, calibration table, test vectors) are not included; `export_m2cgen.py` regenerates them. |
| `figs/` | Figure style and figure scripts |
| `tests/` | Unit tests, including `test_no_leak.py` (tuning code must not import the test fault family) and `test_frozen_guard.py` |
| `config/base.yaml` | Paths, data columns, splits |
| `config/frozen.yaml`, `config/frozen.sha256` | Frozen revision 4 (current), with its SHA-256 |
| `config/history/` | Frozen revisions 1-3, with their SHA-256 |
| `config/HASHES.txt` | SHA-256 of revisions 1-4 |
| `stations/development_and_heldout.csv` | The 25 original stations (`role` = dev for the 5 development stations, heldout for the 20 held-out stations) |
| `stations/fresh.csv` | The fresh station set: 33 stations plus Asheville 8 SSW (WBAN 53877), which is reported separately as a same-site control because it lies 9 km from a development station |
| `results/b11/fault_table.csv` | Every tuning, test and input fault: injection equation, amplitude range, duration, severity levels, realised shares, overlap rule; placement, auxiliary-input corruption, seeds and aggregation |
| `literature/lit_table.csv`, `literature/SCREENING.md` | The literature screening: 54 studies from 2020-2026 rated on six properties (detection, repair, abstention, transfer, calibrated uncertainty, irrigation impact), plus the foundational references; search sources, years and criteria |
| `results/hyperparams.csv` | Every frozen hyperparameter and threshold, with the revision that introduced it |

## Installation

```
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # exact versions of the direct dependencies
python -m pytest -q
```

All reported runs used Python 3.14.6 on Windows 11, CPU only. `requirements-lock.txt` is the full environment
(`pip freeze`). Without data, 63 tests pass and 2 skip.

## Station screening

All 133 contiguous-U.S. USCRN stations are screened by `experiments.e1_stations` with a fixed data-completeness rule that
uses no model score. A station passes only if all four thresholds hold:

- eligible hours are at least **80%** of non-frozen hours (2019-2024);
- eligible hours are at least **50%** of all hours (2019-2024);
- in **every** test season, eligible hours are at least **60%** of non-frozen hours;
- at most **30%** of test-period hours are unusable (missing).

An hour is eligible when SM5 and SM10 lie in [0, 1], both soil temperatures exceed 0 °C and all inputs are finite.
59 stations pass; 25 are selected across seven climate regions (at least 150 km apart), and 33 of the remaining
stations (at least 255 km from any development station) form the fresh cohort.

## Leakage protocol

- Splits are chronological and identical at every station:
  - train: 2019-2021;
  - tune: 2022;
  - calibrate: 2023-01 to 2023-06;
  - test: nine two-month windows from 2023-07 to 2024-12. The first 24 h of each window only warm up the detector state and are not scored.
- Only the 5 development stations are used for fitting, tuning, threshold and model selection. Held-out and fresh stations are used only for scoring. The one exception is the local-recalibration arm of the interval experiment, which uses the first k days of each test window and excludes them from scoring.
- `config/frozen.yaml` holds every hyperparameter and threshold. Every held-out and fresh-station script calls `experiments.common.require_frozen()`, which refuses to run if the file does not match `config/frozen.sha256`.
- Each revision only adds settings, and each was committed before any scoring that used it:
  - **revision 1:** the original selection;
  - **revision 2:** adds hybrid-v3, selected on development data only, before the fresh-station test;
  - **revision 3:** adds the anchoring-ablation variants and the ARX / Kalman-filter baselines, selected on development data only;
  - **revision 4:** adds the alarm-conditional (Mondrian) repair-interval arm, calibrated on development stations with tuning-family faults only (an evaluation arm; no earlier setting or result changes).
  - `revision_history` inside the file records each change.
- The released configuration files differ from the internal ones only in the identifier and comments of one comparison policy (renamed `risk_aware`). The SHA-256 values in this release refer to the released files.

## Seeds

| Use | Seeds |
|---|---|
| Models | 42 |
| Fault placement, tuning | 11, 23, 37, 41, 53. Selection uses 11 and 23; development reports use 37, 41 and 53. |
| Fault placement, test | 101, 202, 303, 404, 505 (the prevalence sensitivity uses 101, 202, 303) |

- Placement random streams are keyed by (seed, station index, window), so every experiment sees identical injections.
- Station indices:
  - original stations: their row in `stations/development_and_heldout.csv`;
  - fresh stations: 25 + their row in `stations/fresh.csv`.

## Run order

Run every command from the repository root as `python -m <module>`. The scripts write to
`results/<experiment>/<timestamp>/` and update `results/<experiment>/latest`.

Runtimes are wall-clock on a 16 GB laptop with 3 threads (`SMFR_NJOBS=3 OMP_NUM_THREADS=3`). Long station loops
cache per station and resume after interruption. `experiments/memguard.py` pauses between stations when free RAM is
below 2.5 GB.

| # | Command | What it does | Runtime |
|---|---|---|---|
| 1 | `data.download_uscrn` | download USCRN hourly02, 2019-2024 | ≈ 55 min |
| 2 | `data.clean` | sentinel values to NaN, flags, eligibility | 15 s |
| 3 | `experiments.e1_stations` | station screening and the 25-station selection (equals `stations/development_and_heldout.csv`) | ≈ 5 min |
| 4 | `experiments.e2_coverage` | test-window coverage per station | 2 s |
| 5 | `experiments.e_recon_dev` | reconstructors on development data (`--skip-deep` leaves out SAITS / BRITS) | ≈ 4.8 h (6 min with `--skip-deep`) |
| 6 | `experiments.e_detect_dev`, `experiments.e_detect_dev_v2` | detector selection on development data | 9 min, 17 min |
| 7 | `experiments.e_policy_dev` | ACI γ, gate thresholds and the risk-aware threshold on development data | 14 min |
| 8 | `experiments.write_frozen` | writes and hashes `config/frozen.yaml`. The released `config/history/frozen_r1_*.yaml` is the result after the risk-aware policy correction (`e_policy_dev --riskaware-only`, 5 min, then `write_frozen --refreeze REASON`). | 1 s |
| 9 | `experiments.e3_intervals` | interval methods on held-out stations | 22 min |
| 10 | `experiments.e3b_anatomy`, `experiments.e3c_kingston`, `experiments.e3d_kingston_case` | coverage anatomy; Kingston screen and case study | 20 min, 12 s, 2 min |
| 11 | `experiments.e4_faults`, `experiments.e4b_far_diag` | detection and repair under the test fault family; false-alarm diagnosis | 6 min, 7 min |
| 12 | `experiments.e5_input_faults` | faults in the detector's own inputs | 15 min |
| 13 | `experiments.e7_compare --skip-deep`, `experiments.e7b_deep` | method comparisons; SAITS / BRITS on held-out stations | 5 min, 30 min |
| 14 | `experiments.e8_ablation` | ablations | 38 min |
| 15 | `experiments.e9_irrigation`, `experiments.e9b_irrigation_diag` | irrigation decisions | 2 min, 7 s |
| 16 | `experiments.e10_stats` | paired Wilcoxon tests (Holm), block bootstrap | 3 s |
| 17 | `experiments.posthoc_excl_kingston` | sensitivity without the Kingston station | 1 s |
| 18 | `experiments.e_detect_dev_v3`, then `experiments.write_frozen_r2` | hybrid-v3 selection on development data; revision 2 | 11 min, 1 s |
| 19 | `experiments.b10_fresh` | builds the fresh station list (equals `stations/fresh.csv`) | 5 s |
| 20 | `experiments.b10_score --set fresh`, `--set control`, `--set heldout_posthoc` | interval, fault and irrigation tests on fresh stations; same-site control; hybrid-v3 post hoc on held-out stations | ≈ 1.7 h, 8 min, ≈ 1 h |
| 21 | `experiments.b11_hourly --set heldout`, `--set fresh` | hourly replay of the fault runs (basis for 22) | ≈ 1 h each |
| 22 | `experiments.b11_analyze`, `experiments.b11_a2_stations` | coverage by hour subset, RMSE conventions, gate risk-coverage and variants, matched-false-alarm analysis, per-seed SD | 3.5 min, ≈ 2 min |
| 23 | `experiments.b11_effects` | effect sizes with bootstrap CIs for the paired tests | 2 s |
| 24 | `experiments.b11_fault_table` | writes `results/b11/fault_table.csv` | 3 s |
| 25 | `experiments.b11_kingston_pair` | Kingston 1 W vs Kingston 1 NW paired-site check | 1 s |
| 26 | `experiments.b11_prevalence` | fault prevalence 1 / 5 / 10 / 20 % | 45 min |
| 27 | `experiments.b11_variants_dev`, then `experiments.write_frozen_r3` | anchoring ablation and baselines selected on development data; revision 3 | 39 min, 1 s |
| 28 | `experiments.b11_variants_score --set original`, `--set fresh` | variant reconstruction and intervals on held-out and fresh stations | 43 min, 55 min |
| 28b | `experiments.b13_mondrian_dev`, then `experiments.write_frozen_r4` | alarm-conditional interval calibrated on development data; revision 4 | 6 min, 1 s |
| 28c | `experiments.b13_mondrian_score`, `experiments.b13_eval`, `experiments.b13_v3_dev` | Mondrian arm on held-out and fresh stations (needs step 21); Table without Kingston and station-level margin tests; hybrid-v3 false alarms on development stations | ≈ 6 min, 1 min, 10 min |
| 29 | `edge.export_m2cgen`, then `pio run` in `edge/esp32`, `edge.laptop_latency` | microcontroller export, build and laptop latency | < 1 min each |
| 30 | `figs.framework`, `figs.paper_col`, `figs.b13_redraw` | framework diagram, column-width figures, and the three full-width figures redrawn at print size from saved CSVs | seconds |

- `write_frozen`, `write_frozen_r2`, `write_frozen_r3` and `write_frozen_r4` refuse to overwrite or skip a revision.
- To reproduce the scoring without re-running the selection, keep the released `config/frozen.yaml`: it contains every setting of revisions 1-4, and revisions 1-3 settings are unchanged in it.

## Reproducing each table and figure

Run the prerequisite steps in the run order first: data, station selection and the development selection with frozen
revisions 1-4 (steps 1-8, 18, 27 and 28b). Each script writes its CSVs to `results/<experiment>/latest/` and its figures to
`figs/`.

| Paper item | Produced by | Output |
|---|---|---|
| Fig. 1, framework diagram | `figs.framework` | `figs/framework.pdf` |
| Fig. 2, coverage and width anatomy (learner × target ablation, normalization, ACI, weighted CP) | `experiments.b11_variants_score --set original` | `figs/e3b_anatomy_2x2.pdf`; `results/b11_variants_original/latest/anatomy_steps.csv`, `intervals_by_station.csv` |
| Table: reconstruction RMSE, held-out and fresh | `experiments.b11_variants_score --set original` and `--set fresh` | `results/b11_variants_<set>/latest/recon_overall.csv`, `recon_by_gap.csv`, `paired_rmse.csv` |
| In-text: interpolation, BRITS / SAITS on a separate gap set | `experiments.e7_compare --skip-deep`, `experiments.e7b_deep` | `results/e7_compare/latest/recon_overall.csv`, `results/e7b_deep/latest/recon_overall.csv` |
| In-text: CQR, weighted CP, on-site recalibration | `experiments.e3_intervals`; fresh: `experiments.b10_score --set fresh` | `results/e3_intervals/latest/coverage_overall.csv`, `results/b10_fresh/latest/coverage_overall.csv` |
| Table: interval coverage by hour type | `experiments.b11_hourly --set heldout` and `--set fresh`, then `experiments.b11_analyze` | `results/b11_analyze/latest/a1_interval_subsets.csv` |
| Fig.: risk-coverage of gate variants | `experiments.b11_analyze` | `figs/b11_risk_coverage.pdf`; `a2_gate_grid.csv`, `a2_gate_matched.csv` |
| In-text: RMSE conventions (per policy, identical hour sets) | `experiments.b11_analyze`, `experiments.b11_a2_stations` | `a2_rmse_conventions.csv`; `results/b11_a2_stations/latest/paired.csv` |
| In-text: prevalence sensitivity | `experiments.b11_prevalence` | `results/b11_prevalence/latest/detection.csv`, `repair.csv` |
| Table: detection (development, held-out, fresh) | `experiments.e4_faults`; `experiments.b10_score --set fresh` and `--set heldout_posthoc` | `results/e4_faults/latest/detection_overall.csv`, `detection_by_station.csv`; `results/b10_fresh/latest/detection_overall.csv`; `results/b10_heldout_posthoc/latest/detection_overall.csv` |
| Table caption: seed-to-seed SD; matched-false-alarm recall | `experiments.b11_analyze` | `a3_per_seed.csv`, `a3_matched_far.csv` |
| In-text: false-alarm diagnosis; ablations | `experiments.e4b_far_diag`; `experiments.e8_ablation` | `results/e4b_far_diag/latest/`; `results/e8_ablation/latest/ablation.csv` |
| Fig.: Kingston real anomalies | `experiments.e3d_kingston_case` (artifact screen: `experiments.e3c_kingston`) | `figs/e3d_kingston_case.pdf`; `results/e3d_kingston_case/latest/events.csv` |
| In-text: Kingston paired-station check | `experiments.b11_kingston_pair` | `results/b11_kingston_pair/latest/summary.csv` |
| Fig.: irrigation decision errors | `experiments.e9_irrigation`, then `figs.paper_col` | `figs/e9_irrigation_col.pdf`; `results/e9_irrigation/latest/trigger.csv`, `bucket.csv` |
| In-text: fresh-cohort irrigation | `experiments.b10_score --set fresh` | `results/b10_fresh/latest/trigger.csv`, `paired_tests.csv` |
| In-text: paired tests, effect sizes and CIs | `experiments.e10_stats`, `experiments.b11_effects` | `results/e10_stats/latest/`; `results/b11_effects/latest/effect_sizes.csv` |
| In-text: ESP32 flash and C-vs-Python agreement | `edge.export_m2cgen`, `pio run` in `edge/esp32`, `edge.laptop_latency` | PlatformIO build report; `results/e11/latest/laptop_latency.json` |
| In-text: alarm-conditional (Mondrian) interval on repaired / abstained / false-alarm hours; gate width sensitivity | `experiments.b13_mondrian_score` | `results/b13_mondrian_score/latest/interval_subsets.csv`, `repaired_station_summary.csv`, `gate_sensitivity.csv` |
| In-text: coverage by hour type without Kingston; station-level margin of the gate over LOCF | `experiments.b13_eval` | `results/b13_eval/latest/table2_excl_kingston.csv`, `margin_station_tests.csv` |
| Check: hybrid-v3 false alarms on development stations | `experiments.b13_v3_dev` | `results/b13_v3_dev/latest/detection_overall.csv` |
| Figures at print size (Fig. 2 and Kingston at 0.8\\textwidth, risk-coverage at 0.9\\textwidth) | `figs.b13_redraw` | `figs/e3b_anatomy_2x2.pdf`, `figs/b11_risk_coverage.pdf`, `figs/e3d_kingston_case.pdf` |
| Fault table (repository) | `experiments.b11_fault_table` | `results/b11/fault_table.csv` |

## License

MIT (see `LICENSE`).
