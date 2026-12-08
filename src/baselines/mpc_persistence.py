"""Causal 24-h receding-horizon persistence DP Model Predictive Control (MPC-Persist24h & MPC-Trail7d)."""
import time
import numpy as np

from src.baselines.oracle_dp import solve_dp
from src.datasets import load_dataset
from src.environments.env_unified import make_env


def persistence_forecast(df, t: int, horizon: int = 24, market: str = "DE"):
    """Strictly causal 24-h diurnal persistence forecast: current hour t is observed, t+j uses t+j-24."""
    t, horizon = int(t), int(horizon)
    cols = ["pool_price"] + (["re_power", "demand"] if market.upper() == "DE" else [])
    known = np.arange(t, t + horizon, dtype=int) - 24
    known[0] = t
    if np.any(known[1:] >= t):
        raise AssertionError("Causal violation: forecast accessed future timestamp")
    known[known < 0] = t
    return {c: df[c].to_numpy(np.float64)[known].copy() for c in cols}, known


def trailing_completed_day_price(df, t: int) -> float:
    end = (int(t) // 24) * 24
    begin = max(0, end - 7 * 24)
    if begin == end:
        return float(df["pool_price"].iloc[int(t)])
    return float(df["pool_price"].iloc[begin:end].mean())


def run_mpc(
    market: str, year: int, start: int = 0, end: int = None,
    trail7d_tv: bool = True, grid_size: int = 601, horizon: int = 24,
    data_root=None, features=None,
) -> dict:
    market = str(market).upper()
    df = load_dataset(market, year, data_root)
    end = len(df) if end is None else int(end)
    env = make_env(market, year, "B0", start=start, end=end, training=False, features=features, data_root=data_root)
    env.reset()
    grid = np.linspace(0.2, 0.8, int(grid_size))
    t0 = time.perf_counter()
    while env.t < end:
        forecast, _ = persistence_forecast(df, env.t, horizon, market)
        terminal = None
        if trail7d_tv:
            price = trailing_completed_day_price(df, env.t)
            cap = 20.0 if market == "DE" else 10.0
            terminal = (grid - 0.2) * cap * 0.92 * (price + 10.0)
        result = solve_dp(
            market, forecast["pool_price"], forecast.get("re_power"), forecast.get("demand"),
            grid_size=grid_size, initial_soc=env.storage.soc, terminal_value=terminal,
        )
        env.step(int(round((result["actions"][0] + 1.0) * 8)))
    elapsed = time.perf_counter() - t0
    return dict(
        score=float(sum(x["reward_raw"] for x in env.ledger)),
        infer_ms_per_step=1000.0 * elapsed / max(len(env.ledger), 1),
        ledger=env.ledger,
    )
