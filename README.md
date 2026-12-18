# Forecast-Free Causal Dual-Timescale Deep Reinforcement Learning for Zero-Retraining Battery Energy Storage Dispatch Under Market Regime Shifts

Official implementation and reproducibility suite for:

> **Forecast-free causal dual-timescale deep reinforcement learning for zero-retraining battery energy storage dispatch under market regime shifts**  
> Yuanqi Liang, Yingliang Yao, Xiaoyue Du, Guoyu Song, Siyuan Dong, and Meng Xu\*  
> *China Agricultural University; University of International Business and Economics; University of Electronic Science and Technology of China*

- **Zenodo Dataset Archive (Version 1.0)**: [`https://doi.org/10.5281/zenodo.25337564`](https://doi.org/10.5281/zenodo.25337564) (ready-to-run hourly German inputs 2021–2025 + automated Alberta 2021–2024 reconstruction & SHA256 verification workflow)
- **Frozen Model Checkpoints & Dispatch Ledgers (`GitHub Release v1.0.0`)**: [`https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0`](https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0)

![CDTF Architecture Overview](docs/figures/cdtf_architecture.png)

This repository provides:
1. **Core Algorithms & Environments (`src/`, `train.py`, `evaluate_frozen.py`, `run_baselines.py`)**: Causal dual-timescale fusion encoder (`CDTF`, archival ID `B3`), baseline/ablation encoders (`FS4` [`B0`], `FS24` [`B0-L`], `FLAT-P`, `CDTF-Z` [`B3-Z`], `MM-P`), multi-algorithm RL training & reset-buffer periodic warm-start fine-tuning (`DQN`, `DDQN`, continuous `SAC`, `FT-10%`/`FT-20%`), physical-economic OpenAI Gym BESS simulators (contemporaneous step-`t` benchmark convention, zero future lookahead `t'>t`), and deterministic benchmarks (`601-node SOC backward DP references [17- and fine-grid 101-level]`, `MPC-Trail7d`, `MPC-NoTV`, frozen `q25q75`, and `Idle`).
2. **Nine-Year Dataset Pipeline (`data/`, `scripts/data/`, `manifests/dataset_manifest.json`)**: Official Zenodo archive (`10.5281/zenodo.25337564`, Version 1.0), bundled synthetic German industrial load CSVs (`2021–2025`), automated acquisition/preprocessing scripts for SMARD (`CC BY 4.0`), Renewables.ninja (`CC BY-NC 4.0`), and AESO (`2021–2024`), anti-double-FX guards, and locked `SHA256` digests for all 14 hourly input CSVs.
3. **Cryptographic Frozen-Artifact Manifests & Reference Tables (`manifests/`, `reference/`, `reproduce.py`)**: All 9 frozen source-year `H_train=[0,5088)` Z-score scalers (`manifests/frozen_scalers/`), complete 368-run SHA256 inventory (`700` checkpoints, `4,632` evaluation windows), official reference tables (`reference/`), and a batchable/resumable reproduction CLI (`reproduce.py`).

---

## Manuscript-to-Archive Identifier Mapping

| Manuscript Name | Archival Checkpoint / CSV ID | Architecture Description |
|---|---|---|
| `CDTF` | `B3` | Proposed Causal Dual-Timescale Fusion encoder (24-h unidirectional GRU + 7-d prior-UTC linear projection + mask pooling + direct SOC bypass) |
| `FS4` | `B0` | 4-frame single-timescale flat observation stack baseline |
| `FS24` | `B0-L` | 24-frame flat-stacked history control (isolated RTX 4090 ablation; `DE 2025` `N/A` by protocol) |
| `CDTF-Z` | `B3-Z` | Slow-stream zeroed `CDTF` ablation (isolated RTX 4090 ablation) |
| `FLAT-P` | `FLAT-P` | Parameter-matched single-branch flat MLP (isolated RTX 4090 ablation) |
| `MM-P` | `MM-P` | Parameter-matched dual-branch MLP without fast GRU (isolated RTX 4090 ablation) |
| `MM-P-Z` | `MM-P-Z` | Parameter-matched dual-branch MLP with slow stream zeroed (Supplementary Table S19) |

> `train.py --group` and `src/config_protocol.py` (`normalize_group`) accept both manuscript names (`CDTF`, `FS4`, `FS24`, `CDTF-Z`) and archival identifiers (`B3`, `B0`, `B0-L`, `B3-Z`), while immutable Release `v1.0.0` `.zip` archives, `manifests/`, and `reference/` CSVs retain `B3`/`B0`/`B0-L`/`B3-Z` to preserve exact `SHA256` reproducibility.

---

## Shortest Reproduction Commands (Quick Start)

```bash
# 1. Create a clean Python 3.9 environment (setuptools<66 required by gym==0.21.0)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate   |   Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4"
python -m pip install --no-build-isolation -r requirements.txt

# 2. Run automated protocol, physics-parity, anti-leakage & parameter-count unit tests
python -m unittest discover -s tests -v

# 3. Verify FULL SHA256 hashes of all 14 nine-year CSVs, 9 frozen scalers & all 368-run artifacts (fails if any file or hash is missing/mismatched)
python reproduce.py verify --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# 4. [Track A] Reconstruct T1-T4, 84-row 5-family Holm-Bonferroni ledger & paper Tables 4/6 from ledgers
python reproduce.py rebuild-tables --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# 5. [Track B] Re-evaluate frozen checkpoints (using locked source-year scalers) & Wave 0 DP/MPC baselines
#    `--resume` binds cached runs to code, config, input data, scaler, run_meta & checkpoint SHA256 hashes
python reproduce.py eval-frozen --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit --workers 8 --resume

# 6. Emit unified Three-Track (Track A / Track B / Track C) comparison report
python reproduce.py compare --output-dir outputs/repro_audit
```

---

## Repository Structure

```text
├── reproduce.py                     # Unified CLI: verify | rebuild-tables (Track A) | eval-frozen (Track B) | compare
├── train.py                         # Train DRL / structural-ablation / periodic-FT policies from scratch (Track C)
├── evaluate_frozen.py               # Read-only single-run frozen cross-year evaluator & replay verifier
├── run_baselines.py                 # Standalone CLI for DP Oracles, MPC-Trail7d, MPC-NoTV, q25q75, and Idle
├── src/
│   ├── compat.py                    # Legacy module aliases (models_r3, models_ab, algos_ddqn) for SB3 .zip loading
│   ├── config_protocol.py           # Chronological split anchors [0,5088)/[5088,6552), BESS specs & hyperparameters
│   ├── datasets.py                  # 9-year CSV validator, anti-double-FX guard & H_train-only frozen Z-score scaler
│   ├── features_de.py               # Causal 24-h fast + 7-d prior-UTC slow feature pipeline for Germany (332-d / 40-d)
│   ├── features_ab.py               # Causal 24-h fast + 7-d prior-UTC slow feature pipeline for Alberta (228-d / 32-d)
│   ├── history.py                   # 24-frame causal observation buffer for FS24 (B0-L) stacking control
│   ├── physics_numpy.py             # Vectorized float64 BESS transitions & Peukert DOD aging equations
│   ├── repro_tables.py              # Track A ledger-to-table reconstruction & strict cell-level reference comparator
│   ├── environments/                # Physical DODDegradingBESS, GridModel, DE/AB Gym envs & continuous/FS24 (B0-L) wrappers
│   ├── models/                      # PyTorch/SB3 extractors (CDTF [B3], FS4 [B0], FS24 [B0-L], FLAT-P, MM-P, CDTF-Z [B3-Z]) & Double-DQN
│   └── baselines/                   # 601/1201-grid backward DP Oracle, 24-h persistence MPC & q25q75 rules
├── scripts/data/
│   ├── fetch_smard_de.py            # Public SMARD API downloader (chart 4169, one-time 1.45 EUR->CAD conversion)
│   ├── fetch_renewables_ninja_de.py # Renewables.ninja MERRA-2 PV/wind fetcher + upstream DE 2022 fetcher
│   ├── build_de_dataset.py          # German 2021-2025 hourly table builder, synthetic demand & SHA256 check
│   └── build_ab_dataset.py          # Official AESO bulk CSV downloader & 2021-2024 hourly table builder
├── data/
│   ├── README.md                    # Exact schemas, units, UTC/DST rules, FX conversion location & acquisition guide
│   └── DE/2021..2025/               # Bundled MIT synthetic industrial demand CSVs (ind_demand_shift_*.csv, demand_2025.csv)
├── manifests/
│   ├── dataset_manifest.json        # SHA256, dimensions, units & licenses for all 14 nine-year input CSVs
│   ├── frozen_scalers/              # All 9 original H_train=[0,5088) frozen source-year scaler.json files
│   ├── runs_manifest_368.json/.csv  # All 368 production runs, checkpoint save steps & 700 .zip SHA256 hashes
│   ├── evaluations_manifest_368.csv # All 4,632 reference evaluation windows across Waves 0, 1, 2, 3a & 3c
│   ├── ablation_rtx4090_manifest.json # Complete 130-run RTX 4090 ablation manifest (Main Table 7 & Tables S17-S19)
│   ├── ablation_rtx4090_checkpoints.csv # SHA256 inventory of all 250 unmodified RTX 4090 ablation .zip checkpoints
│   ├── release_bundles_manifest.json # Exact inventory of all 9 full-paper release volumes + 1 smoke subset
│   └── RELEASE_SHA256SUMS.txt       # Pre-extraction SHA256 checksums for all 10 release .tar.gz archives
├── reference/
│   ├── tables_368/                  # Official locked 368-run summary CSVs (T1-T5, 84-row 5-family Holm ledger)
│   ├── analysis_368/                # Derived paper reference tables (regimes, FT physical loss, 3-algo B3-B0, Wave 0 DP)
│   └── ablation_rtx4090/            # Archived per-seed evaluation CSVs for Main Table 7 & Supplementary Tables S17-S19
├── environment/
│   ├── requirements-verified-eval.lock # Exact verified package lockfile from frozen-evaluation audit
│   └── server-training-stack.json   # Recorded 4x RTX 3090 & RTX 4090 training server versions (unknowns marked explicitly)
├── docs/
│   ├── figures/
│   │   └── cdtf_architecture.png    # Manuscript Fig. 1 CDTF end-to-end architecture overview
│   ├── PRODUCTION_VS_PUBLIC_DIFF.md # Complete diff vs. 36-file server bundle & ckpt50.zip save-point semantics
│   └── ARTIFACTS_AND_RELEASE_GUIDE.md # Exact wave sizes & release bundle layout (498 runs / 950 checkpoints)
├── reports/
│   ├── AUDIT_REPORT_368.md          # Publishable 368-run audit report (preserves strict 1e-6 CAD mismatch status)
│   ├── audit_summary_368.json       # Machine-readable audit summary & full 114-run strict-gate mismatch list
│   ├── discrete_first_action_divergence.csv # Exact t_div & float32 Q-value gap evidence across all 27 discrete rollouts
│   └── discrete_paper_impact_recomputation.json # Direct full recomputation of paper displayed values, rankings & p-values
├── tests/
│   └── test_reproducibility_contract.py
├── requirements.txt
├── environment.yml
└── LICENSE
```

---

## Reproduction Tracks & Scope Boundaries

To ensure complete scientific transparency, `reproduce.py` strictly distinguishes three verification levels:

| Track | What It Executes | Command | Scope & Artifact Requirements |
|---|---|---|---|
| **Track A: Ledger Reconstruction** | Rebuilds `T1–T4`, the 84-row five-family Holm–Bonferroni statistical ledger, and paper Tables 4 & 6 from existing dispatch ledgers/metadata and checks every cell against `reference/` (`tol = 1e-8` / `1e-6` CAD). | `python reproduce.py rebuild-tables` | Covers all **368/368** production runs (`Tables 1, 3, 4, 5, 6, 8`; `Tables S1–S16`). Per-seed CSV tables for the isolated RTX 4090 ablation (`Table 7`, `Tables S17–S19`) are included in `reference/ablation_rtx4090/`. |
| **Track B: Frozen Model & Baseline Re-Evaluation** | Loads original unmodified `.zip` weights + frozen source-year `scaler.json` (`fit_start=0, fit_end=5088`, **zero target-year refitting**) and steps through OpenAI Gym across all target years/windows; re-solves all 18 Wave 0 DP/MPC/quantile tasks from scratch; verifies `|diff| <= 1e-6 CAD` vs. `manifests/evaluations_manifest_368.csv`. | `python reproduce.py eval-frozen --resume` | Covers all **368/368** production runs (`18` Wave 0 jobs + `350` neural runs across `700` checkpoints = `4,632` windows) when 9-year CSVs (`data/`) and 368-run checkpoints (`artifacts/`) are present. Separately, all **130/130** protocol-isolated RTX 4090 ablation runs (`250` checkpoints for `Table 7` & `Tables S17–S19`) are archived in two companion release bundles (`manifests/ablation_rtx4090_checkpoints.csv`; `14/14` cohorts load-verified and `6` representative cohorts spot-replayed within `<= 1.51e-09 CAD`). |
| **Track C: From-Scratch Training** | Trains new policies on `H_train=[0,5088)`, selects `selected.zip` on unshaped `H_val=[5088,6552)`, freezes `scaler.json`, and evaluates across target years. | `python train.py --market AB --source-year 2022 --algo dqn --group CDTF --seed 101 --run-dir outputs/ab_dqn_cdtf_2022_s101` *(or `--group B3`)* | Entrypoint verified via smoke runs; full 368-run training from scratch (`~60 GPU-h` on `4 × RTX 3090`, `Python 3.9.23 / PyTorch 2.4.0+cu121`) is not re-run during repository audit and will exhibit normal cross-GPU floating-point trajectory variance on different GPU architectures. |

### Batching & Resuming Frozen Re-Evaluation

`eval-frozen` supports filtering and crash-safe resumption across arbitrary subsets or batches:

```bash
# Representative 7-run subset across DE & AB and all 4 RL/FT modes + Wave 0 baselines
python reproduce.py eval-frozen --data-root data --artifacts-root artifacts \
  --run-ids wave0_AB_2024_full wave0_DE_2025_full \
            wave1_AB_dqn_B3_src2022_seed101 wave1_DE_dqn_B3_src2023_seed101 \
            wave2_AB_ft_B3_src2023_seed101_base2022_10pct \
            wave3a_DE_ddqn_B3_src2022_seed101 \
            wave3c_AB_sac_B3_src2022_seed101 \
  --output-dir outputs/repro_smoke --workers 4

# Batch execution (e.g. 50 runs per batch) with automatic checkpointed resume
python reproduce.py eval-frozen --batch-size 50 --batch-index 0 --workers 8 --resume --output-dir outputs/repro_full
python reproduce.py eval-frozen --batch-size 50 --batch-index 1 --workers 8 --resume --output-dir outputs/repro_full
```

---

## Software Environment & Published Audit Summary

- **Production Training Server (`4 × NVIDIA RTX 3090`, Ubuntu 22.04.1)**: `Python 3.9.23`, `PyTorch 2.4.0+cu121`, `Stable-Baselines3 1.7.0`, `Gym 0.21.0`, `NumPy 1.23.5`, `SciPy 1.9.1` (exact evidence and unrecorded fields documented in [`environment/server-training-stack.json`](environment/server-training-stack.json)).
- **Verified Cross-Platform Evaluation Environment**: [`environment/requirements-verified-eval.lock`](environment/requirements-verified-eval.lock) (`Python 3.9.13`, `PyTorch 2.5.1+cu121`, `Stable-Baselines3 1.7.0`, `Gym 0.21.0`, `NumPy 1.21.5`, `Pandas 1.4.4`, `SciPy 1.9.1` on Windows 10 x86_64 CPU). Full publishable audit evidence is committed under [`reports/AUDIT_REPORT_368.md`](reports/AUDIT_REPORT_368.md) and [`reports/audit_summary_368.json`](reports/audit_summary_368.json), explicitly separating four dimensions:
  1. **Track A — Ledger-to-Table Reconstruction (`PASS`)**: `8,395 / 8,395` numeric cells across `T1–T4`, the 84-row five-family Holm–Bonferroni statistical ledger, and paper Tables 4 & 6 match `reference/` under unrelaxed `1e-8` / `1e-6 CAD` tolerances (`max |diff| = 4.657e-09`; `120` hourly FT `.csv.gz` ledgers reconciled with max identity residual `1.310e-10 CAD`).
  2. **Track B — Frozen Evaluation Execution (`COMPLETED_ZERO_ERRORS`)**: All `368 / 368` production runs (`4,632 / 4,632` windows) executed cleanly with `0` runtime errors, `0` missing artifacts, and `100%` frozen source-year `H_train=[0,5088)` scalers.
  3. **Track B — Strict `<= 1e-6 CAD` Numeric Match (`MISMATCH_UNDER_STRICT_1E6`)**: Under the unrelaxed `1e-6 CAD` gate against the Ubuntu 22.04 `4 × RTX 3090` CUDA reference, **`254 / 368` runs (`3,221 / 4,632` episodes)** match strictly `<= 1e-6 CAD` (including `100%` of `Wave 0` [`172/172`] and `Wave 2 FT` [`320/320`], all `<= 4.31e-09 CAD`), while **`114 / 368` runs (`1,411 / 4,632` episodes)** exceed `1e-6 CAD`:
     - **Discrete `DQN` / `Double-DQN` (`24` runs, `33` episodes = `27` distinct rollouts, `max |diff| = 1,016.73 CAD`)**: Direct hour-by-hour ledger replay ([`reports/discrete_first_action_divergence.csv`](reports/discrete_first_action_divergence.csv)) proves `27/27` rollouts have `0.0` SOC divergence prior to their first diverging hour `t_div`, where CPU `|Q_best - Q_ref|` is `0.0` (`11/27` exact float32 ties) to `2.38e-07` (`1–4` float32 ULPs), and `16/27` revert to the RTX 3090 action on local RTX 4060 CUDA. Direct full recomputation substituting all `4,632` replayed episodes ([`reports/discrete_paper_impact_recomputation.json`](reports/discrete_paper_impact_recomputation.json)) shows **`0`** source-year/target/Pareto ranking changes, **`0`** sign flips (`17/18 Selected`, `18/18 ckpt50` `CDTF [B3] > FS4 [B0]` wins unchanged across `DQN`, `DDQN`, and `SAC`), **`0`** significance/marker flips (`max |Δsignflip_p| = 0.0` across all `36` Table 6 rows and all `84` five-family Holm rows), **`0/84`** five-family Holm displayed changes, **`0/156`** `T3` displayed changes, **`0`** `DQN-CDTF [B3] selected` transfer matrix displayed changes, and **`±0.1` `.x5` rounding-boundary shifts** in `11/1,460` `T2` cells, `15/2,304` `T4` cells, and `1/36` Table 6 `ttest_p` (`DE 2021 DQN selected`: `0.844 -> 0.845`).
     - **Continuous `SAC` (`90/90` runs, `1,378/1,380` episodes `> 1e-6 CAD`)**: `max |diff| = 1.690e-02 CAD`, `median |diff| = 8.115e-04 CAD`, `max relative |diff| = 1.499e-07` (8,760-step IEEE-754 `float32` `tanh` rollout precision across CPU vs CUDA).
  4. **Public Binary Download Availability & Complete RTX 4090 Ablation Archive (`PUBLISHED_ON_GITHUB_RELEASES_V1.0.0`)**: All `9` complete paper archive volumes (`7` primary 368-run volumes [`6.481 GB`, `700` checkpoints] + `2` complete RTX 4090 ablation volumes [`2.199 GB`, `130` runs / `250` checkpoints covering all 7 groups `FS4` (`B0`), `FS24` (`B0-L`), `FLAT-P`, `CDTF-Z` (`B3-Z`), `MM-P`, `CDTF` (`B3`), `MM-P-Z` for `Main Table 7` & `Tables S17–S19`]) plus `1` optional 7-run smoke subset (`104.19 MB`) and `SHA256SUMS.txt` are publicly hosted at [`GitHub Release v1.0.0`](https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0) (see [`docs/ARTIFACTS_AND_RELEASE_GUIDE.md`](docs/ARTIFACTS_AND_RELEASE_GUIDE.md)). For the RTX 4090 ablation bundles, `14/14` `(market, 2022, group)` cohorts passed `DQN.load` via `src/compat.py` and `6` representative cross-year replays matched archived scores within `<= 1.513e-09 CAD` (full 130-run RTX 4090 replay not re-executed; `DE 2025` was not scheduled for `FS24` [`B0-L`] and is `N/A` in the manuscript).

---

## Citation & Upstream Attribution

If you use this codebase or dataset workflow in academic work, please cite both our manuscript and the Version 1.0 dataset archive on Zenodo:

```bibtex
@article{liang2026causal,
  author  = {Liang, Yuanqi and Yao, Yingliang and Du, Xiaoyue and Song, Guoyu and Dong, Siyuan and Xu, Meng},
  title   = {Forecast-free causal dual-timescale deep reinforcement learning for zero-retraining battery energy storage dispatch under market regime shifts},
  journal = {Journal of Energy Storage},
  year    = {2026},
  note    = {Submitted manuscript}
}

@misc{liang2026dataset,
  author       = {{[dataset] Y. Liang} and Yao, Yingliang and Du, Xiaoyue},
  title        = {Hourly inputs for cross-year battery storage dispatch: {Germany} (2021--2025) and an {Alberta} reconstruction workflow (2021--2024)},
  howpublished = {Zenodo, Version 1.0},
  year         = {2026},
  doi          = {10.5281/zenodo.25337564}
}
```

Upstream foundational references for the physical storage benchmark and Renewables.ninja solar PV / wind reanalysis inputs:
- Sage, M. & Zhao, Y. F. (2025). *Deep reinforcement learning for economic battery dispatch: A comprehensive comparison of algorithms and experiment design choices*. **Journal of Energy Storage**, 115, 115428. `https://doi.org/10.1016/j.est.2025.115428`
- Pfenninger, S. & Staffell, I. (2016). *Long-term patterns of European PV output using 30 years of validated hourly reanalysis and satellite data*. **Energy**, 114, 1251–1265. `https://doi.org/10.1016/j.energy.2016.08.060`
- Staffell, I. & Pfenninger, S. (2016). *Using bias-corrected reanalysis to simulate current and future wind power output*. **Energy**, 114, 1224–1239. `https://doi.org/10.1016/j.energy.2016.08.068`

---

## License

Released under the [MIT License](LICENSE). Physical battery storage and grid settlement base classes in `src/environments/storage_model.py` and `src/environments/grid_model.py` are adapted from [`masa2203/battery-dispatch-with-DRL`](https://github.com/masa2203/battery-dispatch-with-DRL) (Sage & Zhao, *Journal of Energy Storage*, 2025, MIT License). External market and weather datasets remain subject to their respective upstream terms (SMARD `CC BY 4.0`, Renewables.ninja `CC BY-NC 4.0`, and AESO Website Terms of Use; see [`data/README.md`](data/README.md)).
