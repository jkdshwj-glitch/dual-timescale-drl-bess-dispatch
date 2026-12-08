# Dual-Timescale Deep Reinforcement Learning for Zero-Retraining Cross-Year Battery Energy Storage Dispatch

Official core implementation of the dual-timescale state representation (`B3`), multi-algorithm reinforcement learning training (`DQN`, `DDQN`, `PPO`, `SAC`), chained periodic fine-tuning (`FT-10%`, `FT-20%`), controlled structural ablations (`B0`, `B0-L`, `FLAT-P`, `MM-P`, `B3-Z`), and deterministic optimization benchmarks (`DP Oracle`, `MPC-Trail7d`, `MPC-Persist24h`, and frozen `q25q75` quantile dispatch) across wholesale energy arbitrage (**Alberta, Canada**, 2021–2024) and behind-the-meter industrial load following with renewable utilization (**Germany**, 2021–2025).

## Repository Structure

```text
├── src/
│   ├── config_protocol.py           # Chronological split anchors, BESS specs & frozen hyperparameters
│   ├── datasets.py                  # Multi-year CSV loader & H_train-only frozen z-score scaler
│   ├── features_de.py               # Causal 24-h fast + 7-d slow feature pipeline for Germany (332-d / 40-d)
│   ├── features_ab.py               # Causal 24-h fast + 7-d slow feature pipeline for Alberta (228-d / 32-d)
│   ├── history.py                   # 24-frame causal observation buffer for B0-L stacking control
│   ├── physics_numpy.py             # Vectorized float64 BESS state-transition & Peukert DOD aging equations
│   ├── environments/
│   │   ├── storage_model.py         # Physical BESS & DODDegradingBESS simulator
│   │   ├── grid_model.py            # Wholesale arbitrage & industrial load-following grid settlement
│   │   ├── env_de.py                # German industrial BESS OpenAI Gym environment (20 MWh / 2.5 MW)
│   │   ├── env_ab.py                # Alberta arbitrage BESS OpenAI Gym environment (10 MWh / 2.5 MW)
│   │   └── env_unified.py           # Unified discrete (17-action) / continuous (SAC) / B0-L Gym factory
│   ├── models/
│   │   ├── extractors.py            # Unified feature-extractor registry across markets & ablation groups
│   │   ├── models_de.py             # German PyTorch extractors: B3, B0, FLAT-P, MM-P, B3-Z
│   │   ├── models_ab.py             # Alberta PyTorch extractors: B3, B0, FLAT-P, MM-P, B3-Z
│   │   ├── models_b0l.py            # 24-frame identity extractor for B0-L
│   │   └── algos_ddqn.py            # Double-DQN (online action selection + target Q evaluation)
│   └── baselines/
│       ├── oracle_dp.py             # Backward Bellman DP Oracle (17/101 actions, 601/1201 SOC grid + Gym replay)
│       ├── mpc_persistence.py       # Causal 24-h receding-horizon persistence DP MPC (MPC-Trail7d & Persist24h)
│       └── quantile_rules.py        # Zero-retraining source-anchor price-quantile threshold rule (q25q75) & Idle
├── train.py                         # Train RL / structural-ablation / fine-tuned policies & run frozen evaluation
├── evaluate_frozen.py               # Zero-retraining cross-year evaluation & hourly dispatch ledger exporter
├── run_baselines.py                 # CLI runner for DP Oracle, MPC-Trail7d, MPC-Persist24h, q25q75, and Idle
├── data/README.md                   # Input CSV schema and public data source documentation
├── requirements.txt                 # Python package dependencies
└── LICENSE                          # MIT License
```

## Installation

Python 3.9 with PyTorch, Stable-Baselines3 `1.7.0`, and OpenAI Gym `0.21.0` is recommended (matching the production environment `Python 3.9 / PyTorch 2.4.0 / SB3 1.7.0 / Gym 0.21.0`):

```bash
pip install -r requirements.txt
```

Place the processed hourly CSV files under `./data` (see [`data/README.md`](data/README.md)) or point `BESS_DATA_ROOT` to your dataset directory:

```bash
export BESS_DATA_ROOT=/path/to/data
```

## Usage

### 1. Train Dual-Timescale (`B3`) or Baseline (`B0`) Policies Across DRL Algorithms

All observation scalers are fitted strictly on the source-year training window `H_train = [0, 5088)` and frozen permanently across validation (`H_val = [5088, 6552)`), same-year Q4 (`[6552, H_y)`), and all unseen calendar years:

```bash
# Train proposed DQN-B3 on Germany 2022 and evaluate frozen across 2021-2025
python train.py --market DE --source-year 2022 --algo dqn --group B3 --seed 101 --run-dir outputs/de_dqn_b3_2022_s101

# Train Double-DQN, PPO, or continuous-action SAC on Alberta 2022
python train.py --market AB --source-year 2022 --algo ddqn --group B3 --seed 101 --run-dir outputs/ab_ddqn_b3_2022_s101
python train.py --market AB --source-year 2022 --algo ppo  --group B3 --seed 101 --run-dir outputs/ab_ppo_b3_2022_s101
python train.py --market AB --source-year 2022 --algo sac  --group B3 --seed 101 --run-dir outputs/ab_sac_b3_2022_s101
```

### 2. Controlled Structural Ablations (`B0`, `B0-L`, `FLAT-P`, `B3-Z`, `MM-P`, `B3`)

```bash
for GROUP in B0 B0-L FLAT-P B3-Z MM-P B3; do
  python train.py --market DE --source-year 2022 --algo dqn --group "$GROUP" --seed 101 \
    --run-dir "outputs/ablation_DE_${GROUP}_s101"
done
```

### 3. Chained Periodic Fine-Tuning (`FT-10%` / `FT-20%`)

Fine-tuning reuses the parent's frozen observation scaler while reinitializing the `VecNormalize` reward normalizer and replay buffer:

```bash
# FT-10% (43,800 steps) from a frozen 2022 base policy onto 2023, evaluated on unseen 2024
python train.py --market AB --source-year 2023 --algo ft --group B3 --seed 101 \
  --steps 43800 --eval-freq 4380 \
  --parent-dir outputs/ab_dqn_b3_2022_s101 \
  --targets 2024 --run-dir outputs/ab_ft10_2023_from_2022_s101
```

### 4. Zero-Retraining Cross-Year Evaluation & Non-RL Benchmarks

```bash
# Re-evaluate any saved run directory deterministically across all target years
python evaluate_frozen.py --run-dir outputs/de_dqn_b3_2022_s101 --device cpu

# Run perfect-foresight DP Oracle, causal receding-horizon MPC-Trail7d, and frozen q25q75
python run_baselines.py --market AB --year 2024 --window full --strategy oracle_disc17 --output-dir outputs/ab_2024_oracle
python run_baselines.py --market AB --year 2024 --window full --strategy mpc_trail7d   --output-dir outputs/ab_2024_mpc
python run_baselines.py --market AB --year 2024 --window full --strategy q25q75 --source-year 2022 --output-dir outputs/ab_2024_q25q75
```

## License

Released under the [MIT License](LICENSE). Physical storage and grid settlement base classes in `src/environments/storage_model.py` and `src/environments/grid_model.py` are adapted from [`masa2203/battery-dispatch-with-DRL`](https://github.com/masa2203/battery-dispatch-with-DRL) (Sage & Zhao, *Journal of Energy Storage*, 2025).
