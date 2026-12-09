"""Alberta wholesale electricity arbitrage BESS environment (10 MWh / 2.5 MW)."""
from collections import deque
import gym
import numpy as np
from gym import spaces

from src.config_protocol import (
    AB_AVAIL_POWER, ACTION_CORR_PENALTY, ACTIONS, PRICE_OFFSET,
    SOC_PENALTY, SOC_PENALTY_MAX, STORAGE_AB_KW,
)
from src.environments.grid_model import GridModel
from src.environments.storage_model import DODDegradingBESS


class BatteryArbitrageEnvAB(gym.Env):
    def __init__(
        self, group, features, start, end, training=False, seed=None,
        lambda_soc=SOC_PENALTY, lambda_corr=ACTION_CORR_PENALTY, on_step=None,
    ):
        super().__init__()
        self.group = group
        self.feats = features
        self.start, self.end = int(start), int(end)
        if not 0 <= self.start < self.end <= len(features.df):
            raise ValueError("Invalid evaluation/training window")
        self.training = bool(training)
        self.lambda_soc = float(lambda_soc)
        self.lambda_corr = float(lambda_corr)
        self.on_step = on_step
        self.price = features.price
        self.dates = features.dates

        dim = features.obs_dim(group)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(int(dim),), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.grid = GridModel(demand_profile=False, e_price_fix_fee=PRICE_OFFSET)
        self.storage = None
        self.t = self.start
        self.ledger = []
        self._soc_hist = deque([STORAGE_AB_KW["init_soc"]] * 4, maxlen=4)
        if seed is not None:
            self.seed(seed)

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def reset(self):
        self.storage = DODDegradingBESS(**STORAGE_AB_KW)
        self.t = self.start
        self.ledger = []
        self._soc_hist = deque([self.storage.soc] * 4, maxlen=4)
        return self._make_obs()

    def step(self, action_idx):
        action_idx = int(action_idx)
        a = float(ACTIONS[action_idx])
        t = self.t
        soc_before = float(self.storage.soc)
        flow, degr_cost = self.storage.step(action=a, avail_power=float(AB_AVAIL_POWER))
        soc_after = float(self.storage.soc)
        cash = float(self.grid.get_grid_interaction(flow, {"pool_price": float(self.price[t])}))
        raw = cash - float(degr_cost)

        if flow > 0:
            actual = (
                flow
                / (STORAGE_AB_KW["discharge_eff"] * STORAGE_AB_KW["aux_equip_eff"])
                / STORAGE_AB_KW["max_discharge_rate"]
            )
        elif flow < 0:
            actual = flow / STORAGE_AB_KW["max_charge_rate"]
        else:
            actual = 0.0

        u_soc = float(SOC_PENALTY_MAX - soc_after)
        u_corr = float(abs(a - actual) ** 2)
        soc_pen = u_soc * self.lambda_soc if self.training else 0.0
        corr_pen = u_corr * self.lambda_corr if self.training else 0.0
        reward = raw - soc_pen - corr_pen

        entry = dict(
            idx=t, date=self.dates[t], price=float(self.price[t]),
            avail_charge_power=float(AB_AVAIL_POWER),
            action_idx=action_idx, action=a, requested_action=a,
            actual_action=float(actual), soc_before=soc_before,
            soc_after=soc_after, flow=float(flow), cash=float(cash),
            degr_cost=float(degr_cost), reward_econ=float(raw),
            u_soc=u_soc, u_corr=u_corr,
            lambda_soc=self.lambda_soc, lambda_corr=self.lambda_corr,
            soc_pen=float(soc_pen), corr_pen=float(corr_pen),
            reward_env=float(reward), reward_raw=float(raw),
        )
        self.ledger.append(entry)
        if self.on_step is not None:
            self.on_step(entry)

        self._soc_hist.append(soc_after)
        self.t += 1
        done = self.t >= self.end
        next_obs = np.zeros(self.observation_space.shape, dtype=np.float32) if done else self._make_obs()
        return next_obs, float(reward), bool(done), {"soc": soc_after}

    def _make_obs(self):
        if self.group == "AB-B0":
            out = np.empty(32, np.float32)
            for i in range(4):
                row = max(self.start, self.t - 3 + i)
                out[i * 8:(i + 1) * 8] = self.feats.b0_frame(row, self._soc_hist[i])
            return out
        return self.feats.obs(self.t, float(self.storage.soc), zero_slow=(self.group == "AB-B3-Z"))
