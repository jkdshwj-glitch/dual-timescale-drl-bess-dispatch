"""Finite-action backward Bellman Dynamic Programming Oracle with exact Gym trajectory verification."""
import numpy as np

from src.datasets import load_dataset
from src.environments.env_unified import make_env
from src.physics_numpy import interpolation_indices, transition


def solve_dp(
    market: str, price, re_power=None, demand=None, grid_size: int = 601,
    n_actions: int = 17, initial_soc: float = 0.5, terminal_value=None,
) -> dict:
    market = str(market).upper()
    price = np.asarray(price, np.float64)
    n = len(price)
    re_power = np.full(n, 100.0) if re_power is None else np.asarray(re_power, np.float64)
    demand = np.zeros(n) if demand is None else np.asarray(demand, np.float64)
    if n_actions not in (17, 101) or grid_size < 3:
        raise ValueError("DP requires 17 or 101 actions and at least 3 SOC grid nodes")
    if len(re_power) != n or len(demand) != n or not np.isfinite(price).all():
        raise ValueError("Invalid DP horizon arrays")

    grid = np.linspace(0.2, 0.8, int(grid_size))
    actions = np.linspace(-1.0, 1.0, int(n_actions))
    values = np.empty((n + 1, len(grid)), dtype=np.float64)
    values[n] = 0.0 if terminal_value is None else np.asarray(terminal_value, np.float64)
    state, control = grid[:, None], actions[None, :]

    static = None
    if market == "AB":
        after, flow, degr, _, _ = transition(market, state, control, 0.0)
        lo, hi, weight = interpolation_indices(grid, after)
        static = (flow, degr, lo, hi, weight)

    for t in range(n - 1, -1, -1):
        if static is None:
            after, _, _, _, reward = transition(market, state, control, price[t], re_power[t], demand[t])
            lo, hi, weight = interpolation_indices(grid, after)
        else:
            flow, degr, lo, hi, weight = static
            reward = flow * (price[t] + 10.0) - degr
        future = values[t + 1]
        q = reward + future[lo] * (1.0 - weight) + future[hi] * weight
        values[t] = q.max(axis=1)

    soc = float(initial_soc)
    seq, socs, rewards = [], [soc], []
    for t in range(n):
        after, _, _, _, reward = transition(market, soc, actions, price[t], re_power[t], demand[t])
        q = reward + np.interp(after, grid, values[t + 1])
        k = int(np.argmax(q))
        seq.append(float(actions[k]))
        rewards.append(float(reward[k]))
        soc = float(after[k])
        socs.append(soc)

    return dict(
        actions=np.asarray(seq),
        soc=np.asarray(socs),
        rewards=np.asarray(rewards),
        dp_value=float(np.interp(initial_soc, grid, values[0])),
        trajectory_raw=float(np.sum(rewards)),
        grid_size=int(grid_size),
        n_actions=int(n_actions),
        terminal_value=float(values[n, 0]),
    )


def replay_actions(
    market: str, year: int, actions, start: int = 0, end: int = None,
    data_root=None, features=None, continuous_action: bool = False,
):
    env = make_env(
        market, year, "B0", training=False, start=start, end=end,
        data_root=data_root, features=features, continuous_action=continuous_action,
    )
    env.reset()
    if len(actions) != env.end - env.start:
        raise ValueError("Action trajectory length does not match Gym evaluation window")
    for a in actions:
        action = np.array([a], np.float64) if continuous_action else int(round((float(a) + 1.0) * 8))
        env.step(action)
    raw = float(sum(x["reward_raw"] for x in env.ledger))
    return raw, env.ledger


def run_oracle(
    market: str, year: int, start: int = 0, end: int = None,
    grid_size: int = 601, n_actions: int = 17, data_root=None, features=None,
) -> dict:
    market = str(market).upper()
    df = load_dataset(market, year, data_root)
    end = len(df) if end is None else int(end)
    part = df.iloc[int(start):end]
    result = solve_dp(
        market,
        part.pool_price.to_numpy(),
        part.re_power.to_numpy() if market == "DE" else None,
        part.demand.to_numpy() if market == "DE" else None,
        grid_size=grid_size,
        n_actions=n_actions,
    )
    raw, ledger = replay_actions(
        market, year, result["actions"], start, end,
        data_root=data_root, features=features, continuous_action=(n_actions == 101),
    )
    diff = abs(result["dp_value"] - raw) / max(abs(raw), 1.0)
    if not np.isclose(raw, result["trajectory_raw"], rtol=0.0, atol=1e-7):
        raise AssertionError("Vectorized transition vs Gym replay mismatch")
    if diff >= 0.0005:
        raise AssertionError(f"DP interpolation/replay relative gap {diff:.8f} exceeds 0.05%")
    result.update(score=raw, ledger=ledger, replay_diff_pct=diff * 100.0)
    return result
