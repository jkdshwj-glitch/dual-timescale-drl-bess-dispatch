"""Zero-retraining source-anchor price-quantile threshold dispatch (q25q75) and Idle baseline."""
import time
import numpy as np

from src.config_protocol import IDLE_ACTION, TRAIN_END
from src.datasets import load_dataset
from src.environments.env_unified import make_env


def source_quantiles(market: str, source_year: int, quantiles=(0.25, 0.75), data_root=None):
    price = load_dataset(market, source_year, data_root)["pool_price"].to_numpy(np.float64)[:TRAIN_END]
    return tuple(float(x) for x in np.quantile(price, quantiles))


def run_reference(
    market: str, year: int, start: int = 0, end: int = None,
    source_year: int = None, quantiles=(0.25, 0.75), data_root=None, features=None,
) -> dict:
    env = make_env(market, year, "B0", start=start, end=end, training=False, data_root=data_root, features=features)
    env.reset()
    q_bounds = source_quantiles(market, source_year, quantiles, data_root) if source_year is not None else None
    t0 = time.perf_counter()
    while env.t < env.end:
        if q_bounds is None:
            action = IDLE_ACTION
        else:
            price = float(env.price[env.t])
            action = 0 if price <= q_bounds[0] else 16 if price >= q_bounds[1] else IDLE_ACTION
        env.step(action)
    elapsed = time.perf_counter() - t0
    return dict(
        score=float(sum(x["reward_raw"] for x in env.ledger)),
        infer_ms_per_step=1000.0 * elapsed / max(len(env.ledger), 1),
        ledger=env.ledger,
    )
