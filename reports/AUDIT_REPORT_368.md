# 368-Run Cross-Platform Reproducibility Audit Report

> **Manuscript-to-Archive Encoder Terminology Note**: Throughout this audit record and underlying SHA256-locked manifests, archival encoder IDs map directly to the finalized manuscript terms as follows: **`CDTF` $\leftrightarrow$ `B3`**, **`FS4` $\leftrightarrow$ `B0`**, **`FS24` $\leftrightarrow$ `B0-L`** (`DE 2025` unscheduled / `N/A` by protocol), **`CDTF-Z` $\leftrightarrow$ `B3-Z`**, **`FLAT-P` $\leftrightarrow$ `FLAT-P`**, **`MM-P` $\leftrightarrow$ `MM-P`**, and **`MM-P-Z` $\leftrightarrow$ `MM-P-Z`**.

This publishable audit summary records the empirical verification results of the locked 368-run production benchmark on a cross-platform Windows 10 x86_64 CPU evaluation environment (`Python 3.9.13`, `PyTorch 2.5.1+cu121`, `SB3 1.7.0`, `Gym 0.21.0`, `NumPy 1.21.5`, `Pandas 1.4.4`, `SciPy 1.9.1`) against the original Ubuntu 22.04 `4 x NVIDIA RTX 3090` CUDA (`Python 3.9.23`, `PyTorch 2.4.0+cu121`) reference archive. **No reference tables were modified and no comparison tolerances (`1e-8` / `1e-6 CAD`) were relaxed.**

---

## 1. Explicit Separation of Reproducibility Statuses

| Dimension | Status | Exact Quantitative Scope |
|---|---|---|
| **Track A — Ledger Reconstruction (`rebuild-tables`)** | **`PASS`** | `8395/8395` numeric cells match locked `reference/` (`max |diff| = 4.657e-09`); `120` hourly FT `.csv.gz` ledgers reconciled (max identity residual `1.310e-10 CAD`). |
| **Track B — Frozen Evaluation Execution (`eval-frozen`)** | **`COMPLETED_ZERO_ERRORS`** | `368/368` production runs (`4,632/4,632` evaluation windows) executed with `0` runtime errors, `0` missing artifacts, and `100%` frozen source-year `H_train=[0,5088)` scalers (zero target-year refitting). |
| **Track B — Strict `<= 1e-6 CAD` Numeric Match** | **`MISMATCH_UNDER_STRICT_1E6`** | **`254/368` runs** (`3,221/4,632` episodes) strictly `<= 1e-6 CAD`; **`114/368` runs** (`1,411/4,632` episodes) exceed `1e-6 CAD` under cross-platform `float32` inference (`24` discrete `DQN`/`Double-DQN` runs + `90` continuous `SAC` runs). Strict gate failure is preserved verbatim. |
| **Full SHA256 Artifact Integrity (`verify`)** | **`PASS` (local complete archive)** | `14/14` datasets, `9/9` bundled scalers, `368/368` `run_meta.json` & `evaluations.json`, `350/350` per-run `scaler.json` & `candidates.json`, and `700/700` `.zip` checkpoints verified by full `SHA256`. |
| **Public Binary Download Availability** | **`PUBLISHED_ON_GITHUB_RELEASES_V1.0.0`** | All `9` complete paper archive volumes (`7` primary 368-run volumes [`6.481 GB`] + `2` complete RTX 4090 ablation volumes [`2.199 GB`, `130` runs / `250` checkpoints]) + `1` optional 7-run smoke subset (`104.19 MB`) and `SHA256SUMS.txt` are publicly hosted and verified at `https://github.com/jkdshwj-glitch/dual-timescale-drl-bess-dispatch/releases/tag/v1.0.0`. |
| **Track C — From-Scratch Training (`train.py`)** | **`NOT_VERIFIED_FULL_BUDGET`** | Short smoke training verified only; full 368-run retraining (~60 GPU-hours on `4 x RTX 3090`) was not re-executed. |

---

## 2. Per-Wave Track B Breakdown Under Strict `1e-6 CAD` Gate

| Wave | Algorithm / Scope | Runs `<= 1e-6 CAD` | Runs `> 1e-6 CAD` | Episodes `<= 1e-6 CAD` | Max `|diff|` (CAD) | Median `|diff|` (CAD) |
|---|---|---:|---:|---:|---:|---:|
| `wave0` | DP Oracles, MPC, q25q75, Idle | `18/18` | `0` | `172/172` | `4.307e-09` | `1.310e-10` |
| `wave1` | DQN (`B0`, `B3`) | `110/130` | `20` | `1991/2020` | `4.075e+02` | `0.000e+00` |
| `wave2` | Periodic FT (`FT-10%`, `FT-20%`) | `80/80` | `0` | `320/320` | `1.164e-10` | `0.000e+00` |
| `wave3a` | Double-DQN (`B0`, `B3`) | `46/50` | `4` | `736/740` | `1.017e+03` | `0.000e+00` |
| `wave3c` | Continuous SAC (`B0`, `B3`) | `0/90` | `90` | `2/1380` | `1.690e-02` | `8.125e-04` |

- **Exact `<= 1e-6 CAD` cohorts (`100%` strict pass)**: `wave0` (`172/172`) and `wave2` FT (`320/320`).
- **Continuous `SAC` (`wave3c`, `90/90` runs `> 1e-6 CAD`)**: Every episode executes cleanly (`0` errors) with `max |diff| = 1.690e-02 CAD` (1.69 cents/year), `median |diff| = 8.115e-04 CAD`, and `max relative |diff| = 1.499e-07`, consistent with 8,760-step IEEE-754 `float32` continuous `tanh` policy rounding across `PyTorch 2.4 Linux RTX 3090` vs `PyTorch 2.5 Windows CPU`.
- **Discrete `DQN` / `Double-DQN` (`24` runs, `33` episodes = `27` distinct rollouts + `6` Q4 slices)**: Complete list of all `114` strict-gate mismatch run IDs is preserved in [`audit_summary_368.json`](audit_summary_368.json).

---

## 3. Direct First-Action Divergence Proof for Discrete Policy Mismatches (`27/27` Rollouts)

Every single one of the `27` distinct discrete mismatching rollouts was stepped hour-by-hour against its original production hourly ledger (`ledgers/<ckpt>_<year>_<window>.csv.gz`). Full 27-rollout data is stored in [`discrete_first_action_divergence.csv`](discrete_first_action_divergence.csv).

- **Bit-identical trajectory prior to `t_div`**: **`27/27` rollouts** have `max |soc_before_cpu - soc_before_ref| = 0.0` right up to the first diverging hour `t_div`.
- **Float32 Q-value near-tie at `t_div`**: In **`27/27` rollouts**, the production RTX 3090 action is Rank #1 (exact `float32` tie `Q_gap = 0.0` in **`11/27`** cases) or Rank #2 (runner-up) on Windows CPU, with **`max |Q_best - Q_ref| = 2.384e-07`** (`1–4` IEEE-754 `float32` ULPs; `max relative gap = 3.400e-06`).
- **Local CUDA cross-check**: Evaluating the identical `t_div` state tensor on a local NVIDIA RTX 4060 (`PyTorch 2.5.1+cu121`) reverts to the original RTX 3090 reference action in **`16/27`** rollouts, including the largest-diff episode (`wave3a_AB_ddqn_B0_src2023_seed103`, `1,016.73 CAD`).

### Top 10 Representative Discrete First-Action Divergences (Sorted by Episode Score Diff)

| Run ID | Ckpt | Target | `t_div` (UTC hour) | `soc_diff` Before `t_div` | Ref Action vs CPU Action (RTX 4060 CUDA) | CPU `|Q_best - Q_ref|` (Rel Gap) | Ref Rank | Episode `|ΔScore|` (CAD) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `wave3a_AB_ddqn_B0_src2023_seed103` | `ckpt50` | `2024` `full` | `1557` | `0.0e+00` | `5` vs `9` (`5`) | `5.960e-08` (`8.82e-08`) | `2` | `1016.73` |
| `wave1_DE_dqn_B0_src2025_seed103` | `ckpt50` | `2022` `full` | `6805` | `0.0e+00` | `9` vs `8` (`9`) | `0.000e+00` (`0.00e+00`) | `2` | `407.50` |
| `wave3a_AB_ddqn_B0_src2023_seed104` | `ckpt50` | `2024` `full` | `3943` | `0.0e+00` | `3` vs `1` (`3`) | `0.000e+00` (`0.00e+00`) | `2` | `248.48` |
| `wave1_AB_dqn_B3_src2024_seed108` | `ckpt50` | `2022` `full` | `8122` | `0.0e+00` | `5` vs `3` (`5`) | `0.000e+00` (`0.00e+00`) | `2` | `219.59` |
| `wave1_DE_dqn_B3_src2021_seed101` | `ckpt50` | `2022` `full` | `1657` | `0.0e+00` | `7` vs `8` (`7`) | `2.980e-08` (`6.72e-08`) | `2` | `194.99` |
| `wave3a_DE_ddqn_B0_src2022_seed105` | `selected` | `2023` `full` | `947` | `0.0e+00` | `10` vs `11` (`11`) | `2.980e-08` (`1.11e-07`) | `2` | `164.48` |
| `wave1_DE_dqn_B3_src2021_seed101` | `ckpt50` | `2024` `full` | `205` | `0.0e+00` | `8` vs `11` (`11`) | `5.960e-08` (`6.95e-08`) | `2` | `151.34` |
| `wave1_DE_dqn_B3_src2025_seed102` | `ckpt50` | `2022` `full` | `8512` | `0.0e+00` | `9` vs `8` (`8`) | `0.000e+00` (`0.00e+00`) | `2` | `81.98` |
| `wave1_AB_dqn_B3_src2022_seed106` | `selected` | `2023` `full` | `4532` | `0.0e+00` | `11` vs `16` (`11`) | `1.192e-07` (`1.95e-07`) | `2` | `78.81` |
| `wave1_DE_dqn_B3_src2021_seed101` | `ckpt50` | `2025` `full` | `2940` | `0.0e+00` | `8` vs `4` (`8`) | `7.451e-09` (`1.53e-07`) | `2` | `77.97` |

---

## 4. Direct Full Recomputation of Paper Displayed Values, Rankings & Statistical Tests

Rather than assuming invariance from small cohort-mean differences, **all `4,632` locally replayed episode scores across all `368` runs** (including all `24` discrete mismatch runs and all `90` continuous SAC runs) were substituted directly into the canonical table-rebuilding and paired statistical pipeline (`paired_tests`, exact dyadic-integer sign-flip test, and Holm-Bonferroni correction). Full machine-readable output is in [`discrete_paper_impact_recomputation.json`](discrete_paper_impact_recomputation.json).

| Paper Output / Statistical Audit | Checked Scope | Displayed Rounding Shifts | Sign Flips | Ranking / Significance Flips | Max Numeric Drift |
|---|---|---:|---:|---:|---|
| **Main Fig. 8 / Tables S8–S9 (DQN `B3` `selected` transfer matrix)** | All `DE`/`AB` `B3 selected` cells in `T2` | **`0`** | `0` | `0` rankings | `max |Δmean| = 0.0079 kCAD` (`B3 selected`) |
| **Canonical `T2` (`table_T2_source_year_matrix_DQN.csv`)** | `1,460` displayed cells (`0.1 kCAD` / `0.1%` / `0.1 EFC`) | **`11`** (`0.75%`, `.x5` boundary shifts) | `0` | `0` source/target rankings | `max |Δmean| = 0.0815 kCAD` (`B0 ckpt50`) |
| **Main Table 3 / `T3` (`table_T3_pareto_lifecycle.csv`)** | `156` displayed cells across 3 horizons | **`0`** | `0` | `0` paradigm rankings | `max |Δmean| = 0.0079 kCAD` |
| **Canonical `T4` (`table_T4_cross_algo_DRL.csv`)** | `2,304` displayed cells (`0.1 kCAD` / `0.1%`) | **`15`** (`0.65%`, `.x5` boundary shifts) | `0` | `0` rankings | `max |Δmean| = 0.0815 kCAD` |
| **Main Table 6 & Fig. 6 (`36` three-algo `B3 - B0` rows)** | `36` rows (`mean_diff`, `ttest_p`, `signflip_p`, `*`/`†`) | **`1`** (`DE 2021 DQN selected` `ttest_p`: `0.844 -> 0.845`) | **`0`** (`17/18` sel, `18/18` ckpt50 unchanged) | **`0`** (`*`/`†` markers & all `signflip_p` exact `0.0` diff) | `max |Δdiff| = 0.0259 kCAD`; `max |Δsignflip_p| = 0.0` |
| **Five-Family Holm Ledger (`84` rows, Tables S4 & S7)** | `84` rows × 5 displayed fields (`diff`, `p`, Holm `p`) | **`0`** | **`0`** | **`0`** (`α=0.05` & `n=5` `0.0625` all unchanged) | `max |Δdiff| = 0.0329 kCAD`; `max |Δsignflip_p| = 0.0`; `max |Δholm_sf| = 0.0` |

### Complete List of All Displayed `.x5` Rounding-Boundary Shifts (Direct Recomputation)

1. **Main Table 6 (`1` cell)**: `('DE', 2021, 'DQN', 'selected')` `ttest_p`: `0.844468` (`0.844`) → `0.844601` (`0.845`) (`|Δ| = 1.33e-4`, both non-significant; `signflip_p` unchanged).
2. **Canonical `T4` (`15` cells; `10` overlap with `T2` + `5` Double-DQN cells)**:
   - `T4` `('AB', 'DoubleDQN', 'B0', 2023, 2024, 'full', 'ckpt50')` `mean_cad`: `7.2` → `7.1` (raw `7161.5866` → `7084.7624`)
   - `T4` `('AB', 'DoubleDQN', 'B0', 2023, 2024, 'full', 'ckpt50')` `sd_cad`: `51.6` → `51.7` (raw `51630.6706` → `51713.4060`)
   - `T4` `('AB', 'DoubleDQN', 'B0', 2023, 2024, 'full', 'ckpt50')` `capture_vs_matched_oracle_pct`: `2.8` → `2.7` (raw `2.7550` → `2.7254`)
   - `T4` `('AB', 'DoubleDQN', 'B0', 2023, 2024, 'full', 'ckpt50')` `idle_adjusted_capture_pct`: `2.8` → `2.7` (raw `2.7550` → `2.7254`)
   - `T4` `('AB', 'DQN', 'B0', 2021, 2022, 'full', 'selected')` `sd_cad`: `25.8` → `25.9` (raw `25839.9264` → `25853.8293`)
   - `T4` `('AB', 'DQN', 'Dual', 2024, 2022, 'full', 'ckpt50')` `sd_cad`: `20.7` → `20.6` (raw `20661.6217` → `20644.3522`)
   - `T4` `('DE', 'DoubleDQN', 'B0', 2022, 2023, 'full', 'selected')` `mean_cad`: `-997.5` → `-997.6` (raw `-997536.7071` → `-997569.6038`)
   - `T4` `('DE', 'DQN', 'B0', 2025, 2022, 'full', 'ckpt50')` `mean_cad`: `-2310.1` → `-2310.2` (raw `-2310069.0318` → `-2310150.5322`)
   - `T4` `('DE', 'DQN', 'B0', 2025, 2022, 'full', 'ckpt50')` `sd_cad`: `117.1` → `117.2` (raw `117092.6882` → `117206.6477`)
   - `T4` `('DE', 'DQN', 'B0', 2025, 2022, 'q4', 'ckpt50')` `mean_cad`: `-468.9` → `-469.0` (raw `-468932.6958` → `-469014.1963`)
   - `T4` `('DE', 'DQN', 'B0', 2025, 2022, 'q4', 'ckpt50')` `sd_cad`: `7.6` → `7.7` (raw `7582.2764` → `7673.1488`)
   - `T4` `('DE', 'DQN', 'B0', 2025, 2022, 'q4', 'ckpt50')` `idle_adjusted_capture_pct`: `39.2` → `39.1` (raw `39.1702` → `39.1176`)
   - `T4` `('DE', 'DQN', 'B0', 2021, 2024, 'full', 'selected')` `sd_cad`: `4.1` → `4.0` (raw `4055.5544` → `4042.5801`)
   - `T4` `('DE', 'DQN', 'Dual', 2021, 2022, 'full', 'ckpt50')` `sd_cad`: `118.5` → `118.6` (raw `118549.8552` → `118590.8365`)
   - `T4` `('DE', 'DQN', 'Dual', 2021, 2024, 'full', 'ckpt50')` `mean_cad`: `-832.5` → `-832.6` (raw `-832521.9051` → `-832552.1741`)
   - `T2`-only `('DE', 'B3', 'ckpt50', 2021, 2025, 'full')` `efc_mean`: `63.0` → `63.1` (raw `63.0374` → `63.0531`)

---

## 5. Protocol-Isolated NVIDIA RTX 4090 Controlled Ablation (`Main Table 7`, `Tables S17–S19`)

- **Complete Weights Retrieved & Packaged Locally (`130` Runs, `250` Unmodified `.zip` Checkpoints)**:
  - All `70` Alberta ablation runs (`AB-FS4` [`B0`], `AB-CDTF` [`B3`], `AB-FLAT-P`, `AB-MM-P`, `AB-CDTF-Z` [`B3-Z`], `AB-FS24` [`B0-L`], `AB-MM-P-Z`: `140` checkpoints) and all `60` Germany ablation runs (`DE-FS4` [`B0`], `DE-CDTF` [`B3`], `DE-FLAT-P`, `DE-MM-P`, `DE-CDTF-Z` [`B3-Z`] across 2022/2023 + `DE-FS24` [`B0-L`] & `DE-MM-P-Z` 2022: `110` checkpoints) were retrieved from the RTX 4090 server, SHA256-indexed in [`../manifests/ablation_rtx4090_checkpoints.csv`](../manifests/ablation_rtx4090_checkpoints.csv), and published as `bess_drl_rtx4090_ablation_AB_70runs.tar.gz` (`1,235.67 MB`) and `bess_drl_rtx4090_ablation_DE_60runs.tar.gz` (`1,016.41 MB`) on GitHub Release `v1.0.0`. (`DE 2025` was never scheduled for `FS24` [`B0-L`] in the original protocol and remains `N/A` in Table 7 / Fig. 7b / Table S17.)
  - **Verification performed (exact scope)**:
    - Windows short-path extraction (`max_path_len <= 113`): **PASS**.
    - `SB3 DQN.load` via `src/compat.py` across all `14/14` `(market, 2022, group)` cohorts: **`14/14` PASS**.
    - Representative cross-year frozen replay against archived RTX 4090 scores (`6/6` cohorts verified within `<= 1.513e-09 CAD`):
      - `AB-B3` (seed `101`, target `2024`): `|diff| = 5.821e-11 CAD`
      - `AB-MM-P` (seed `101`, target `2024`): `|diff| = 0.000e+00 CAD`
      - `AB-B0-L` (seed `101`, target `2024`): `|diff| = 4.802e-10 CAD`
      - `DE-B3` (seed `101`, target `2024`): `|diff| = 1.164e-09 CAD`
      - `DE-B0-L` (seed `101`, target `2024`): `|diff| = 1.513e-09 CAD`
      - `DE-FLAT-P` (seed `101`, target `2025`): `|diff| = 1.048e-09 CAD`
    - *Scope boundary*: Full end-to-end Track B replay across all `130` RTX 4090 runs was not re-executed; Track A statistical tables are bundled in `reference/ablation_rtx4090/` (`5/5` CSVs).
