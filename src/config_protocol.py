"""Frozen experimental protocol, physical BESS parameters, and RL hyperparameters."""
import os
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BESS_DATA_ROOT", str(REPO_ROOT / "data")))
ARTIFACTS_ROOT = Path(os.environ.get("BESS_ARTIFACTS_ROOT", str(REPO_ROOT / "artifacts")))
OUTPUT_ROOT = Path(os.environ.get("BESS_OUTPUT_ROOT", str(REPO_ROOT / "outputs")))

# Chronological source-year split anchors (hours in UTC)
TRAIN_END = 5088          # H_train = [0, 5088)
VAL_END = 6552            # H_val   = [5088, 6552); H_test = [6552, H_y)

YEARS = {
    "DE": (2021, 2022, 2023, 2024, 2025),
    "AB": (2021, 2022, 2023, 2024),
}
SEEDS = {
    "DE": tuple(range(101, 106)),
    "AB": tuple(range(101, 111)),
}
ARCH_GROUPS = ("B3", "B0", "B0-L", "FLAT-P", "MM-P", "B3-Z")
GROUP_ALIASES = {
    "DUAL": "B3",
    "CDTF": "B3",
    "FS4": "B0",
    "FS24": "B0-L",
    "CDTF-Z": "B3-Z",
}
PAPER_GROUP_LABELS = {
    "B3": "CDTF",
    "B0": "FS4",
    "B0-L": "FS24",
    "FLAT-P": "FLAT-P",
    "MM-P": "MM-P",
    "B3-Z": "CDTF-Z",
}

# Unified RL & VecNormalize protocol
GAMMA = 0.975431
FULL_STEPS = 438_000
FT10_STEPS = 43_800
FT20_STEPS = 87_600
EVAL_FREQ = 8_760
FT_EVAL_FREQ = 4_380
HEAD_ARCH = [256, 512, 512, 256]
ACTIONS = [round(float(a), 6) for a in np.linspace(-1.0, 1.0, 17)]
IDLE_ACTION = 8

# Training-only shaping coefficients (omitted during all validation and test evaluations)
SOC_PENALTY = 255.0
ACTION_CORR_PENALTY = 799.0
SOC_PENALTY_MAX = 0.8
SOC_MEAN, SOC_STD, CLIP = 0.5, 0.3, 10.0
PRICE_OFFSET = 10.0

VECNORM_KW = dict(
    norm_obs=False,
    norm_reward=True,
    gamma=GAMMA,
    clip_reward=10.0,
    epsilon=1e-8,
)

DQN_KW = dict(
    learning_rate=4.75524e-4,
    gamma=GAMMA,
    buffer_size=438_000,
    batch_size=256,
    learning_starts=2429,
    train_freq=148,
    gradient_steps=-1,
    tau=0.435965,
    target_update_interval=10_000,
    exploration_fraction=0.5,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.01,
    max_grad_norm=0.467447,
)

FT_KW = dict(
    DQN_KW,
    learning_rate=1.18881e-4,
    learning_starts=1000,
    buffer_size=87_600,
    target_update_interval=2000,
    exploration_initial_eps=0.20,
)

SAC_KW = dict(
    learning_rate=3e-4,
    buffer_size=438_000,
    batch_size=256,
    learning_starts=2429,
    gamma=GAMMA,
    tau=0.005,
    ent_coef="auto",
    train_freq=(16, "step"),
    gradient_steps=16,
)

STORAGE_DE_KW = dict(
    total_cap=20.0,
    max_soc=0.8,
    min_soc=0.2,
    max_charge_rate=2.5,
    max_discharge_rate=2.5,
    charge_eff=0.92,
    discharge_eff=0.92,
    aux_equip_eff=1.0,
    self_discharge=0.0,
    init_soc=0.5,
    resolution_h=1.0,
    degradation=dict(
        type="DOD",
        battery_capex=300_000,
        k_p=1.14,
        N_fail_100=6_000,
        add_cal_age=False,
        battery_life=20,
    ),
    tracking=False,
)

STORAGE_AB_KW = dict(
    STORAGE_DE_KW,
    total_cap=10.0,
    degradation=dict(STORAGE_DE_KW["degradation"]),
)

AB_AVAIL_POWER = 100.0
DE_SELL_SURPLUS = False


def hours_in_year(year: int) -> int:
    return 8784 if int(year) == 2024 else 8760


def normalize_group(market: str, group: str) -> str:
    market = str(market).upper()
    g = str(group).upper()
    if g.startswith(market + "-"):
        short = g[len(market) + 1:]
    else:
        short = g
    short = GROUP_ALIASES.get(short, short)
    if short not in ARCH_GROUPS:
        raise ValueError(
            f"Unsupported architecture group '{group}'. Choose from {ARCH_GROUPS} or aliases {tuple(GROUP_ALIASES)}."
        )
    return f"{market}-{short}"


def resolve_data_paths(market: str, year: int, data_root=None):
    """Resolve hourly market CSV paths under data/<MARKET>/<YEAR>/ (with legacy layout fallback)."""
    market = str(market).upper()
    year = int(year)
    base = Path(data_root or DATA_ROOT)
    candidates = [
        base / market / str(year),
        base / market / "processed" / str(year),
        base / market / "\u5904\u7406\u540e\u6570\u636e" / str(year),
        base / market,
    ]
    if market == "DE":
        expected_main = f"all_data_{year}.csv"
    elif market == "AB":
        expected_main = f"alberta_{year}_electricity_final.csv"
    else:
        raise ValueError(f"Unsupported market: {market}")
    folder = next(
        (c for c in candidates if (c / expected_main).is_file()),
        next((c for c in candidates if c.is_dir()), candidates[0]),
    )
    if market == "DE":
        main_csv = folder / f"all_data_{year}.csv"
        bundled_dir = REPO_ROOT / "data" / "DE" / str(year)
        demand_candidates = [
            folder / f"ind_demand_shift_{year}.csv",
            folder / f"demand_{year}.csv",
            bundled_dir / f"ind_demand_shift_{year}.csv",
            bundled_dir / f"demand_{year}.csv",
        ]
        demand_csv = next((p for p in demand_candidates if p.is_file()), demand_candidates[1 if year == 2025 else 0])
        return main_csv, demand_csv
    if market == "AB":
        return (folder / f"alberta_{year}_electricity_final.csv",)
