"""Multi-year hourly dataset validation and immutable source-anchor feature scaling."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from src.config_protocol import DATA_ROOT, REPO_ROOT, TRAIN_END, VAL_END, YEARS, hours_in_year, resolve_data_paths
from src.features_de import FeaturesDE, FrozenFeaturesDE
from src.features_ab import fit_scaling as fit_scaling_ab, FrozenFeaturesAB

# Expected annual mean pool_price (CAD/MWh) in processed inputs (DE already includes fixed 1.45 EUR->CAD).
# Used strictly to detect accidental double EUR->CAD (x1.45) conversion on already-converted inputs.
EXPECTED_PRICE_MEAN_CAD = {
    ("DE", 2021): 140.43,
    ("DE", 2022): 341.40,
    ("DE", 2023): 137.98,
    ("DE", 2024): 113.84,
    ("DE", 2025): 129.53,
    ("AB", 2021): 101.75,
    ("AB", 2022): 162.57,
    ("AB", 2023): 133.71,
    ("AB", 2024): 62.78,
}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=16)
def _load_cached_df(market: str, year: int, root_str: str) -> pd.DataFrame:
    if market not in YEARS or year not in YEARS[market]:
        raise ValueError(f"Unsupported market/year: {market} {year}")
    paths = resolve_data_paths(market, year, root_str)
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(
                f"Dataset file not found: {p}. Place processed CSVs under data/{market}/{year}/ "
                f"or set BESS_DATA_ROOT."
            )
    df = pd.read_csv(paths[0], index_col=0)
    calendar = ["cos_h", "sin_h", "cos_w", "sin_w", "cos_m", "sin_m"]
    needed = ["Date", "pool_price"] + calendar
    if market == "DE":
        needed += ["pv_power", "wind_power"]
    missing = sorted(set(needed).difference(df.columns))
    if missing:
        raise ValueError(f"Missing input columns {missing} in {paths[0]}")
    if len(df) != hours_in_year(year):
        raise ValueError(f"{market} {year}: expected {hours_in_year(year)} hours, found {len(df)}")
    dates = pd.to_datetime(df["Date"], utc=True)
    expected = pd.date_range(f"{year}-01-01", periods=hours_in_year(year), freq="h", tz="UTC")
    if not np.array_equal(dates.to_numpy(), expected.to_numpy()):
        raise ValueError(f"{market} {year}: timeline must be a contiguous complete UTC calendar year")
    df["Date"] = dates
    df["date"] = dates
    if market == "DE":
        demand = pd.read_csv(paths[1], index_col=0)
        if "demand" not in demand or len(demand) != len(df):
            raise ValueError(f"Invalid demand header or length in {paths[1]}")
        df["demand"] = demand["demand"].to_numpy(np.float64) / 1000.0
        df["re_power"] = df["pv_power"].to_numpy(np.float64) + df["wind_power"].to_numpy(np.float64) / 1000.0
        if (df[["demand", "re_power"]].to_numpy() < 0).any():
            raise ValueError("Negative demand or renewable power encountered")
        needed += ["demand", "re_power"]
    numeric = [c for c in needed if c != "Date"]
    if not np.isfinite(df[numeric].to_numpy(np.float64)).all():
        raise ValueError(f"{market} {year}: non-finite hourly values detected")
    obs_mean = float(df["pool_price"].to_numpy(np.float64).mean())
    ref_mean = EXPECTED_PRICE_MEAN_CAD.get((market, year))
    if ref_mean is not None and abs(obs_mean - ref_mean * 1.45) < 3.0:
        raise ValueError(
            f"{market} {year}: pool_price mean ({obs_mean:.2f} CAD/MWh) matches 1.45x expected "
            f"CAD mean ({ref_mean:.2f} CAD/MWh). Processed pool_price is ALREADY in CAD/MWh; "
            f"do NOT apply the 1.45 EUR->CAD factor a second time."
        )
    return df


def load_dataset(market: str, year: int, data_root=None) -> pd.DataFrame:
    root = Path(data_root or DATA_ROOT).resolve()
    return _load_cached_df(str(market).upper(), int(year), str(root))


def split_windows(year: int) -> dict:
    return {
        "train": (0, TRAIN_END),
        "val": (TRAIN_END, VAL_END),
        "q4": (VAL_END, hours_in_year(year)),
        "full": (0, hours_in_year(year)),
    }


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def scaler_sha256(scaler: dict) -> str:
    payload = json.dumps(_jsonable(scaler), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fit_scaler(market: str, year: int, data_root=None) -> dict:
    """Fit z-score normalization statistics strictly on source-year H_train = [0, 5088)."""
    market = str(market).upper()
    year = int(year)
    df = load_dataset(market, year, data_root)
    if market == "DE":
        scaling = FeaturesDE(df, 0, TRAIN_END).scaling_arrays()
    elif market == "AB":
        scaling = fit_scaling_ab(df, 0, TRAIN_END)
    else:
        raise ValueError(f"Unsupported market: {market}")
    scaling = _jsonable(scaling)
    scaling.update(
        market=market,
        source_year=year,
        fit_start=0,
        fit_end=TRAIN_END,
        data_sha256={p.name: file_sha256(p) for p in resolve_data_paths(market, year, data_root)},
    )
    return scaling


def save_scaler(scaler: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(scaler), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def load_scaler(path) -> dict:
    scaler = json.loads(Path(path).read_text(encoding="utf-8"))
    if scaler.get("fit_start") != 0 or scaler.get("fit_end") != TRAIN_END:
        raise ValueError("Scaler fit bounds violate the frozen H_train = [0, 5088) protocol")
    return scaler


def make_features(market: str, year: int, scaler: dict, data_root=None):
    market = str(market).upper()
    if scaler.get("market", market) != market:
        raise ValueError("Cannot transfer observation scaler across markets")
    if scaler.get("fit_start", 0) != 0 or scaler.get("fit_end", TRAIN_END) != TRAIN_END:
        raise ValueError("Scaler fit bounds violate the frozen H_train = [0, 5088) protocol")
    df = load_dataset(market, int(year), data_root)
    return FrozenFeaturesDE(df, scaler) if market == "DE" else FrozenFeaturesAB(df, scaler)


def data_fingerprint(market: str, year: int, data_root=None) -> dict:
    return {p.name: file_sha256(p) for p in resolve_data_paths(market, year, data_root)}


def source_statistics(market: str, year: int, data_root=None) -> dict:
    price = load_dataset(market, year, data_root)["pool_price"].to_numpy(np.float64)
    train = price[:TRAIN_END]
    spread = np.ptp(train.reshape(-1, 24), axis=1)
    val_spread = np.ptp(price[TRAIN_END:VAL_END].reshape(-1, 24), axis=1)
    return dict(
        src_train_spread_mean=float(spread.mean()),
        src_train_spread_med=float(np.median(spread)),
        src_train_price_mean=float(train.mean()),
        src_train_neg_pct=float((train < 0).mean() * 100.0),
        val_spread_mean=float(val_spread.mean()),
    )
