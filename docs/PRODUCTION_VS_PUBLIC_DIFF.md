# Production Server Codebase vs. Public Repository Comparison

This document records every difference between the frozen 36-file server codebase (`code_bundle_sha256: 3748b3c15c469d51e9eaf25d6c3346ea44992d3b6e8432c3cb3a52a8c547a460` in Supplementary Table S1) that executed the 460-run production benchmark on `4 × NVIDIA RTX 3090` GPUs and this public repository.

**Zero algorithmic, physical, feature-engineering, scaling, or reward equations were changed.** All differences strictly concern package organization, cross-platform paths, removal of cluster queue-scheduling/figure-plotting scripts, and non-mutating reproduction interfaces.

---

## 1. File-by-File Mapping

| Public Repository File | Production Server File (`code/`) | Behavioral Parity & Documented Differences |
|---|---|---|
| `src/environments/storage_model.py` | `vendor/environments/storage_model.py` | **Byte-for-byte identical** (`sha256: 38579d3c...6662e79`). |
| `src/environments/grid_model.py` | `vendor/environments/grid_model.py` | **Byte-for-byte identical** (`sha256: 4de6bc84...d7de9848`). |
| `src/physics_numpy.py` | `physics_numpy.py` | **Identical mathematical implementation** of float64 state transitions, Peukert DOD wear (`beta=1.14`, `N_cyc=6000`, `C_inv=300000`), and 601-grid linear SOC interpolation. |
| `src/features_de.py` | `features_r3.py` | **Identical feature & scaling math** (`24×9` fast window + `24` mask + `7×12` prior-UTC slow stats + `7` mask + rescaled SOC = `332` dims; `4×10 = 40` dims for `B0`; zero-fill prior to `H_train=[0,5088)` Z-score fit and `[-10,10]` clipping). Removed server-local `.npz` disk cache path builder. |
| `src/features_ab.py` | `features_ab.py` | **Identical feature & scaling math** (`24×7` fast window + `24` mask + `7×4` prior-UTC slow stats + `7` mask + rescaled SOC = `228` dims; `4×8 = 32` dims for `B0`). Removed server-local `.npz` file lock cache. |
| `src/datasets.py` | `datasets.py` | **Identical validation, UTC contiguity checks, MW conversions (`demand/1000`, `pv_power + wind_power/1000`), and `H_train=[0,5088)` scaler JSON serialization** (produces identical `scaler_sha256` across all 9 `(market, source_year)` pairs). Added an explicit guard against accidentally applying the `1.45` EUR→CAD conversion twice on already-converted `pool_price` inputs. |
| `src/config_protocol.py` | `config_master.py`, `config_r3.py`, `config_ab.py` | Consolidated constants into one module with zero hardcoded machine paths. Supports both clean `data/<MARKET>/<YEAR>/` and legacy `<MARKET>/处理后数据/<YEAR>/` layouts via `BESS_DATA_ROOT`. |
| `src/environments/env_de.py`, `env_ab.py`, `env_unified.py`, `src/history.py` | `env_r3.py`, `env_ab.py`, `env_unified.py` (+ RTX 4090 `B0-L` history buffer) | **Identical step transitions, action safety projection, cash flow, Peukert degradation, shaped training reward (`-255*(0.8-SOC) - 799*(a-a_actual)^2`), unshaped evaluation score, and hourly ledger columns.** Unified `B0-L` (24-frame stack) wrapper from the isolated RTX 4090 ablation codebase so all 6 architecture groups (`B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`) reside in one package. |
| `src/models/models_de.py`, `models_ab.py`, `models_b0l.py`, `extractors.py`, `algos_ddqn.py` | `models_r3.py`, `models_ab.py`, `extractors.py`, `algos_ddqn.py` | **Identical network topologies, layer widths, LeakyReLU negative slopes (`0.01`), and trainable parameter counts.** |
| `src/compat.py` | *(Top-level flat imports)* | Registers `models_r3`, `models_ab`, `models_b0l`, `algos_ddqn`, and a read-only legacy `models` shim (preserving the historical `models.B3Extractor` `fuse.0.*` parameter path used by `DE` 2022/2023 RTX 4090 attribution checkpoints) in `sys.modules` so Stable-Baselines3 `cloudpickle` loads all `1,068` 460-run `.zip` checkpoints and all `250` RTX 4090 ablation `.zip` checkpoints directly without re-saving weights. |
| `src/baselines/oracle_dp.py`, `mpc_persistence.py`, `quantile_rules.py` | `oracle_dp.py`, `mpc_persistence.py`, `refs_matrix.py` | **Identical 601/1201-grid backward Bellman DP, 24-h persistence MPC (`MPC-Trail7d` & `MPC-NoTV`), `q25q75`, and `Idle` algorithms.** |
| `train.py`, `evaluate_frozen.py`, `run_baselines.py`, `reproduce.py` | `train_worker.py`, `eval_frozen.py`, `wave0_worker.py`, `stats_master.py` | Standalone CLI entrypoints replacing the internal 4-GPU Linux process-pool daemon (`queue_scheduler.py`, `locks.py`, `gate.py`, `post_verify.py`). `evaluate_frozen.py` and `reproduce.py` treat frozen run directories as strictly read-only. |

---

## 2. Exact Checkpoint Naming and Save-Step Semantics (`selected.zip` vs. `ckpt50.zip`)

To preserve cryptographic immutability (`manifests/runs_manifest_460.json`), **no original `.zip` checkpoint file was renamed or re-saved**. Note the exact save-point semantics produced by `CandidateCallback` (`train_worker.py` lines 140–175):

1. **`selected.zip`** (All 442 RL runs):
   - Exact byte copy of the validation candidate checkpoint that achieved the highest unshaped net economic return $R_{\text{raw}}$ on the chronological source-year validation split $H_{\text{val}} = [5088, 6552)$ (`eval_freq = 8,760` steps for `DQN`, `DDQN`, `PPO`, `SAC`; `eval_freq = 4,380` steps for `FT-10%` and `FT-20%`).
2. **`ckpt50.zip`** (Historical filename retained across all waves for pipeline schema uniformity):
   - In `CandidateCallback._on_step`, `self.model.save("ckpt50.zip")` is executed at each validation evaluation trigger (`n_calls % eval_freq == 0` with `num_timesteps <= requested_steps`), so upon run completion `ckpt50.zip` holds the **final validation-grid candidate** of that run:
     - **Wave 1 (`DQN`) & Wave 3a (`DDQN`)** (`requested_steps = 438,000`, `train_freq = 148`, `eval_freq = 8,760`): `ckpt50.zip` is **Candidate #50**, saved at `trigger_step = 438,000` (`n_updates = 435,564`). Because SB3 finishes the active 148-step rollout (`ceil(438000 / 148) * 148 = 438,080` steps, `435,712` total updates), `ckpt50.zip` precedes loop exit by 80 environment steps (1 rollout).
     - **Wave 3c (`SAC`)** (`requested_steps = 438,000`, `train_freq = 16`, `eval_freq = 8,760`): `438,000` is an exact multiple of `16`, so `ckpt50.zip` is **Candidate #50** saved at `trigger_step = 438,000` inside `CandidateCallback._on_step` (`n_updates = 435,568`), immediately before the final 16 gradient updates of that step; training exits at `438,000` environment steps with `grad_updates = 435,584`.
     - **Wave 2 (`FT-10%` / `FT-20%`)** (`requested_steps = 43,800` or `87,600`, `eval_freq = 4,380`): `ckpt50.zip` retains the fixed filename `ckpt50.zip` for schema uniformity but corresponds to **Candidate #10** (`trigger_step = 43,800`, `n_updates = 42,772`, with rollout exit at `43,808` steps and `grad_updates = 42,920` for `FT-10%`) or **Candidate #20** (`trigger_step = 87,600`, `n_updates = 86,580`, with rollout exit at `87,616` steps and `grad_updates = 86,728` for `FT-20%`).
     - **Wave 3b (`PPO@876k`)** (`requested_steps = 876,000`, `n_steps = 2,048`, `n_epochs = 10`, `eval_freq = 8,760`): `ckpt50.zip` is overwritten through **Candidate #100**, saved at `trigger_step = 876,000` during the 428th rollout with **`n_updates = 4,270`** (`427` completed rollouts × `10` epochs). After `trigger_step = 876,000`, SB3 finishes collecting the active 428th rollout at `428 * 2,048 = 876,544` environment steps and executes its final `10`-epoch PPO update, finishing training with **`grad_updates = 4,280`**. In addition, Wave 3b archives:
       - `selected_438k.zip`: best validation checkpoint among Candidates `1..50` (`num_timesteps <= 438,000`, used ONLY in Supplementary Table S11 budget-sensitivity audit);
       - `selected_876k.zip`: best validation checkpoint among Candidates `1..100` (`num_timesteps <= 876,000`, byte-identical to `selected.zip`).
