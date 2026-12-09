# Dual-Timescale Deep Reinforcement Learning for Zero-Retraining Cross-Year Battery Energy Storage Dispatch

Official implementation and reproducibility suite for:

> **Dual-timescale deep reinforcement learning for zero-retraining cross-year battery energy storage dispatch: Lifecycle economic gains and structural attribution across wholesale and industrial markets**

This repository provides:
1. **Core Algorithms & Environments (`src/`, `train.py`, `evaluate_frozen.py`, `run_baselines.py`)**: Causal dual-timescale fusion encoder (`B3`), baseline/ablation encoders (`B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`), multi-algorithm RL training & chained periodic fine-tuning (`DQN`, `DDQN`, `PPO@876k`, continuous `SAC`, `FT-10%`/`FT-20%`), physical-economic OpenAI Gym BESS simulators, and deterministic benchmarks (`601-grid backward DP Oracle`, `MPC-Trail7d`, `MPC-NoTV`, frozen `q25q75`, and `Idle`).
2. **Nine-Year Dataset Pipeline (`data/`, `scripts/data/`, `manifests/dataset_manifest.json`)**: Bundled synthetic German industrial load CSVs (`2021–2025`), automated acquisition/preprocessing scripts for SMARD (`CC BY 4.0`), Renewables.ninja (`CC BY-NC 4.0`), and AESO (`2021–2024`), anti-double-FX guards, and locked `SHA256` digests for all 14 hourly input CSVs.
3. **Cryptographic Frozen-Artifact Manifests & Reference Tables (`manifests/`, `reference/`, `reproduce.py`)**: All 9 frozen source-year `H_train=[0,5088)` Z-score scalers (`manifests/frozen_scalers/`), complete 460-run SHA256 inventory (`1,068` checkpoints, `7,456` evaluation windows), official reference tables (`reference/`), and a batchable/resumable reproduction CLI (`reproduce.py`).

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

# 3. Verify FULL SHA256 hashes of all 14 nine-year CSVs, 9 frozen scalers & all 460-run artifacts (fails if any file or hash is missing/mismatched)
python reproduce.py verify --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# 4. [Track A] Reconstruct T1-T4, 136-row preregistered ledger & paper Tables 4/6 from ledgers
python reproduce.py rebuild-tables --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit

# 5. [Track B] Re-evaluate frozen checkpoints (using locked source-year scalers) & Wave 0 DP/MPC baselines
#    `--resume` binds cached runs to code, config, input data, scaler, run_meta & checkpoint SHA256 hashes
python reproduce.py eval-frozen --data-root data --artifacts-root artifacts --output-dir outputs/repro_audit --include-preflight --workers 8 --resume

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
│   ├── history.py                   # 24-frame causal observation buffer for B0-L stacking control
│   ├── physics_numpy.py             # Vectorized float64 BESS transitions & Peukert DOD aging equations
│   ├── repro_tables.py              # Track A ledger-to-table reconstruction & strict cell-level reference comparator
│   ├── environments/                # Physical DODDegradingBESS, GridModel, DE/AB Gym envs & continuous/B0-L wrappers
│   ├── models/                      # PyTorch/SB3 extractors (B3, B0, B0-L, FLAT-P, MM-P, B3-Z) & Double-DQN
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
│   ├── runs_manifest_460.json/.csv  # All 460 production runs, checkpoint save steps & 1,068 .zip SHA256 hashes
│   ├── evaluations_manifest_460.csv # All 7,456 reference evaluation windows across Waves 0-3c
│   ├── ablation_rtx4090_manifest.json # Complete 130-run RTX 4090 ablation manifest (Main Table 7 & Tables S18-S20)
│   ├── ablation_rtx4090_checkpoints.csv # SHA256 inventory of all 250 unmodified RTX 4090 ablation .zip checkpoints
│   ├── release_bundles_manifest.json # Exact inventory of all 10 full-paper release volumes + 1 smoke subset
│   └── RELEASE_SHA256SUMS.txt       # Pre-extraction SHA256 checksums for all 11 release .tar.gz archives
├── reference/
│   ├── tables_460/                  # Official locked 460-run summary CSVs (T1-T5, 136-row preregistered ledger)
│   ├── analysis_460/                # Derived paper reference tables (regimes, FT physical loss, 4-algo B3-B0, Wave 0 DP)
│   └── ablation_rtx4090/            # Archived per-seed evaluation CSVs for Main Table 7 & Supplementary Tables S18-S20
├── environment/
│   ├── requirements-verified-eval.lock # Exact verified package lockfile from frozen-evaluation audit
│   └── server-training-stack.json   # Recorded 4x RTX 3090 & RTX 4090 training server versions (unknowns marked explicitly)
├── docs/
│   ├── PRODUCTION_VS_PUBLIC_DIFF.md # Complete diff vs. 36-file server bundle & ckpt50.zip save-point semantics
│   └── ARTIFACTS_AND_RELEASE_GUIDE.md # Exact wave sizes (5.72 GB weights + 2.66 GB ledgers) & release bundle layout
├── reports/
│   ├── AUDIT_REPORT_460.md          # Publishable 460-run audit report (preserves strict 1e-6 CAD mismatch status)
│   ├── audit_summary_460.json       # Machine-readable audit summary & full 114-run strict-gate mismatch list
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
| **Track A: Ledger Reconstruction** | Rebuilds `T1–T4`, the 136-row preregistered statistical ledger, and paper Tables 4 & 6 from existing dispatch ledgers/metadata and checks every cell against `reference/` (`tol = 1e-8` / `1e-6` CAD). | `python reproduce.py rebuild-tables` | Covers all **460/460** production runs (`Tables 1, 3, 4, 5, 6, 8`; `Tables S1–S17`). Per-seed CSV tables for the isolated RTX 4090 ablation (`Table 7`, `Tables S18–S20`) are included in `reference/ablation_rtx4090/`. |
| **Track B: Frozen Model & Baseline Re-Evaluation** | Loads original unmodified `.zip` weights + frozen source-year `scaler.json` (`fit_start=0, fit_end=5088`, **zero target-year refitting**) and steps through OpenAI Gym across all target years/windows; re-solves all 18 Wave 0 DP/MPC/quantile tasks from scratch; verifies `|diff| <= 1e-6 CAD` vs. `manifests/evaluations_manifest_460.csv`. | `python reproduce.py eval-frozen --resume` | Covers all **460/460** production runs (`18` Wave 0 jobs + `442` neural runs across `1,068` checkpoints = `7,456` windows) when 9-year CSVs (`data/`) and 460-run checkpoints (`artifacts/`) are present. Separately, all **130/130** protocol-isolated RTX 4090 ablation runs (`250` checkpoints for `Table 7` & `Tables S18–S20`) are archived in two companion release bundles (`manifests/ablation_rtx4090_checkpoints.csv`; `14/14` cohorts load-verified and `6` representative cohorts spot-replayed within `<= 1.51e-09 CAD`). |
| **Track C: From-Scratch Training** | Trains new policies on `H_train=[0,5088)`, selects `selected.zip` on unshaped `H_val=[5088,6552)`, freezes `scaler.json`, and evaluates across target years. | `python train.py --market AB --source-year 2022 --algo dqn --group B3 --seed 101 --run-dir outputs/ab_dqn_b3_2022_s101` | Entrypoint verified via smoke runs; full 460-run training from scratch (`~80 GPU-h` on `4 × RTX 3090`, `Python 3.9.23 / PyTorch 2.4.0+cu121`) is not re-run during repository audit and will exhibit normal cross-GPU floating-point trajectory variance on different GPU architectures. |

### Batching & Resuming Frozen Re-Evaluation

`eval-frozen` supports filtering and crash-safe resumption across arbitrary subsets or batches:

```bash
# Representative subset across DE & AB and all 5 RL/FT modes + Wave 0 baselines
python reproduce.py eval-frozen --data-root data --artifacts-root artifacts \
  --run-ids wave0_AB_2024_full wave0_DE_2025_full \
            wave1_AB_dqn_B3_src2022_seed101 wave1_DE_dqn_B3_src2023_seed101 \
            wave2_AB_ft_B3_src2023_seed101_base2022_10pct \
            wave3a_DE_ddqn_B3_src2022_seed101 wave3b_AB_ppo_B3_src2022_seed101 \
            wave3c_AB_sac_B3_src2022_seed101 \
  --output-dir outputs/repro_smoke --workers 4

# Batch execution (e.g. 50 runs per batch) with automatic checkpointed resume
python reproduce.py eval-frozen --batch-size 50 --batch-index 0 --workers 8 --resume --output-dir outputs/repro_full
python reproduce.py eval-frozen --batch-size 50 --batch-index 1 --workers 8 --resume --output-dir outputs/repro_full
```

---

## Software Environment & Published Audit Summary

- **Production Training Server (`4 × NVIDIA RTX 3090`, Ubuntu 22.04.1)**: `Python 3.9.23`, `PyTorch 2.4.0+cu121`, `Stable-Baselines3 1.7.0`, `Gym 0.21.0`, `NumPy 1.23.5`, `SciPy 1.9.1` (exact evidence and unrecorded fields documented in [`environment/server-training-stack.json`](environment/server-training-stack.json)).
- **Verified Cross-Platform Evaluation Environment**: [`environment/requirements-verified-eval.lock`](environment/requirements-verified-eval.lock) (`Python 3.9.13`, `PyTorch 2.5.1+cu121`, `Stable-Baselines3 1.7.0`, `Gym 0.21.0`, `NumPy 1.21.5`, `Pandas 1.4.4`, `SciPy 1.9.1` on Windows 10 x86_64 CPU). Full publishable audit evidence is committed under [`reports/AUDIT_REPORT_460.md`](reports/AUDIT_REPORT_460.md) and [`reports/audit_summary_460.json`](reports/audit_summary_460.json), explicitly separating four dimensions:
  1. **Track A — Ledger-to-Table Reconstruction (`PASS`)**: `10,895 / 10,895` numeric cells across `T1–T4`, the 136-row preregistered statistical ledger, and paper Tables 4 & 6 match `reference/` under unrelaxed `1e-8` / `1e-6 CAD` tolerances (`max |diff| = 4.657e-09`; `120` hourly FT `.csv.gz` ledgers reconciled with max identity residual `1.310e-10 CAD`).
  2. **Track B — Frozen Evaluation Execution (`COMPLETED_ZERO_ERRORS`)**: All `460 / 460` production runs (`7,456 / 7,456` windows) executed cleanly with `0` runtime errors, `0` missing artifacts, and `100%` frozen source-year `H_train=[0,5088)` scalers.
  3. **Track B — Strict `<= 1e-6 CAD` Numeric Match (`MISMATCH_UNDER_STRICT_1E6`)**: Under the unrelaxed `1e-6 CAD` gate against the Ubuntu 22.04 `4 × RTX 3090` CUDA reference, **`346 / 460` runs (`6,045 / 7,456` episodes)** match strictly `<= 1e-6 CAD` (including `100%` of `Wave 0` [`172/172`], `Wave 2 FT` [`320/320`], and `Wave 3b + preflight PPO@876k` [`2,824/2,824`], all `<= 4.31e-09 CAD`), while **`114 / 460` runs (`1,411 / 7,456` episodes)** exceed `1e-6 CAD`:
     - **Discrete `DQN` / `Double-DQN` (`24` runs, `33` episodes = `27` distinct rollouts, `max |diff| = 1,016.73 CAD`)**: Direct hour-by-hour ledger replay ([`reports/discrete_first_action_divergence.csv`](reports/discrete_first_action_divergence.csv)) proves `27/27` rollouts have `0.0` SOC divergence prior to their first diverging hour `t_div`, where CPU `|Q_best - Q_ref|` is `0.0` (`11/27` exact float32 ties) to `2.38e-07` (`1–4` float32 ULPs), and `16/27` revert to the RTX 3090 action on local RTX 4060 CUDA. Direct full recomputation substituting all `7,456` replayed episodes ([`reports/discrete_paper_impact_recomputation.json`](reports/discrete_paper_impact_recomputation.json)) shows **`0`** source-year/target/Pareto ranking changes, **`0`** sign flips (`17/18 Selected`, `18/18 ckpt50` off-policy `B3 > B0` wins unchanged), **`0`** significance/marker flips (`max |Δsignflip_p| = 0.0` across all `48` Table 6 rows and all `136` preregistered rows), **`0/136`** preregistered displayed changes, **`0/156`** `T3` displayed changes, **`0`** Main Table 1 (`B3 selected`) displayed changes, and **`±0.1` `.x5` rounding-boundary shifts** in `11/1,460` `T2` cells, `15/3,840` `T4` cells, and `1/48` Table 6 `ttest_p` (`DE 2021 DQN selected`: `0.844 -> 0.845`).
     - **Continuous `SAC` (`90/90` runs, `1,378/1,380` episodes `> 1e-6 CAD`)**: `max |diff| = 1.690e-02 CAD`, `median |diff| = 8.115e-04 CAD`, `max relative |diff| = 1.499e-07` (8,760-step IEEE-754 `float32` `tanh` rollout precision across CPU vs CUDA).
  4. **Public Binary Download Availability & Complete RTX 4090 Ablation Archive (`PUBLISHED_ON_GITHUB_RELEASES_V1.0.0`)**: All `10` complete paper archive volumes (`8` primary 460-run volumes [`7.875 GB`, `1,068` checkpoints] + `2` complete RTX 4090 ablation volumes [`2.200 GB`, `130` runs / `250` checkpoints covering all 7 groups `B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`, `MM-P-Z` for `Main Table 7` & `Tables S18–S20`]) plus `1` optional 8-run smoke subset (`119.41 MB`) and `SHA256SUMS.txt` are publicly hosted at [`GitHub Release v1.0.0`](https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0) (see [`docs/ARTIFACTS_AND_RELEASE_GUIDE.md`](docs/ARTIFACTS_AND_RELEASE_GUIDE.md)). For the RTX 4090 ablation bundles, `14/14` `(market, 2022, group)` cohorts passed `DQN.load` via `src/compat.py` and `6` representative cross-year replays matched archived scores within `<= 1.513e-09 CAD` (full 130-run RTX 4090 replay not re-executed; `DE 2025` was not scheduled for `B0-L` and is `N/A` in the manuscript).

---

## License

Released under the [MIT License](LICENSE). Physical battery storage and grid settlement base classes in `src/environments/storage_model.py` and `src/environments/grid_model.py` are adapted from [`masa2203/battery-dispatch-with-DRL`](https://github.com/masa2203/battery-dispatch-with-DRL) (Sage & Zhao, *Journal of Energy Storage*, 2025, MIT License). External market and weather datasets remain subject to their respective upstream terms (SMARD `CC BY 4.0`, Renewables.ninja `CC BY-NC 4.0`, and AESO Website Terms of Use; see [`data/README.md`](data/README.md)).
