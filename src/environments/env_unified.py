"""Unified Gym environment factory supporting discrete (17-action), continuous (SAC), and all 6 state variants."""
import types
import gym
import numpy as np
from gym import spaces

from src.config_protocol import normalize_group
from src.datasets import fit_scaler, make_features
from src.environments.env_de import BatteryDispatchEnvDE
from src.environments.env_ab import BatteryArbitrageEnvAB
from src.history import FrameHistory


class _ActionAdapter:
    """Extend discrete 17-action BESS environments to continuous [-1, 1] control without altering physics."""

    def __init__(self, *args, continuous_action=False, **kwargs):
        self.continuous_action = bool(continuous_action)
        callback = kwargs.pop("on_step", None)
        self._external_on_step = callback
        kwargs["on_step"] = self._normalize_entry
        super().__init__(*args, **kwargs)
        legacy_step = super().step.__func__
        private_globals = dict(legacy_step.__globals__)
        self._continuous_actions = [0.0]
        private_globals["ACTIONS"] = self._continuous_actions
        self._continuous_step = types.FunctionType(
            legacy_step.__code__, private_globals, legacy_step.__name__
        )
        if self.continuous_action:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def _normalize_entry(self, entry):
        a = entry.get("requested_action", entry.get("action"))
        entry["action"] = float(a)
        entry["requested_action"] = float(a)
        if self.continuous_action:
            entry["action_idx"] = -1
        if self._external_on_step is not None:
            self._external_on_step(entry)

    def step(self, action):
        if self.continuous_action:
            a = float(np.clip(np.asarray(action, np.float64).reshape(-1)[0], -1.0, 1.0))
            if not np.isfinite(a):
                raise ValueError("Non-finite continuous action")
            self._continuous_actions[0] = a
            return self._continuous_step(self, 0)
        idx = int(np.asarray(action).reshape(-1)[0])
        if not 0 <= idx < 17:
            raise ValueError("Discrete action index outside [0, 16]")
        return super().step(idx)


class UnifiedDispatchEnvDE(_ActionAdapter, BatteryDispatchEnvDE):
    pass


class UnifiedArbitrageEnvAB(_ActionAdapter, BatteryArbitrageEnvAB):
    pass


class B0LongHistoryWrapper(gym.Wrapper):
    """Wrap 4-frame B0 environment into 24-frame causal observation stacking (B0-L: 240-d DE / 192-d AB)."""

    def __init__(self, env, market: str):
        super().__init__(env)
        self.market = market.upper()
        self.group = f"{self.market}-B0-L"
        self.frame_dim = 10 if self.market == "DE" else 8
        self.history = FrameHistory(self.frame_dim, n_stack=24)
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(24 * self.frame_dim,), dtype=np.float32
        )

    @property
    def ledger(self):
        return self.env.ledger

    @property
    def storage(self):
        return self.env.storage

    @property
    def t(self):
        return self.env.t

    @property
    def start(self):
        return self.env.start

    @property
    def end(self):
        return self.env.end

    @property
    def price(self):
        return self.env.price

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        return self.history.reset(np.asarray(obs)[-self.frame_dim:])

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if done:
            long_obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            long_obs = self.history.append(np.asarray(obs)[-self.frame_dim:])
        return long_obs, reward, done, info


def make_env(
    market: str, year: int, group: str = "B3", scaler: dict = None,
    training: bool = False, start: int = 0, end: int = None,
    continuous_action: bool = False, data_root=None, features=None,
    seed: int = None, **kwargs,
):
    market = str(market).upper()
    full_group = normalize_group(market, group)
    if features is None:
        if scaler is None:
            scaler = fit_scaler(market, year, data_root)
        features = make_features(market, year, scaler, data_root)
    cls = UnifiedDispatchEnvDE if market == "DE" else UnifiedArbitrageEnvAB
    stop = len(features.df) if end is None else int(end)
    if full_group.endswith("-B0-L"):
        base_env = cls(
            f"{market}-B0", features, int(start), stop,
            training=training, continuous_action=continuous_action, seed=seed, **kwargs,
        )
        return B0LongHistoryWrapper(base_env, market)
    return cls(
        full_group, features, int(start), stop,
        training=training, continuous_action=continuous_action, seed=seed, **kwargs,
    )
