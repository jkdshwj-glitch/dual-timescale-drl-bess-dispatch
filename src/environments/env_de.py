"""German behind-the-meter industrial load-following & renewable utilization BESS environment (20 MWh / 2.5 MW)."""
from collections import deque
import gym
import numpy as np
from gym import spaces

from src.config_protocol import (
    ACTION_CORR_PENALTY, ACTIONS, DE_SELL_SURPLUS, PRICE_OFFSET,
    SOC_PENALTY, SOC_PENALTY_MAX, STORAGE_DE_KW,
)
from src.environments.grid_model import GridModel
from src.environments.storage_model import DODDegradingBESS


class BatteryDispatchEnvDE(gym.Env):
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

        self.df = features.df
        self.price = self.df["pool_price"].to_numpy(np.float64)
        self.demand = self.df["demand"].to_numpy(np.float64)
        self.re_power = self.df["re_power"].to_numpy(np.float64)
        self.dates = self.df["date"].astype(str).to_numpy()

        dim = features.obs_dim(group)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(int(dim),), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

        self.grid = GridModel(
            demand_profile=True, ind_demand=True,
            sell_surplus=DE_SELL_SURPLUS, e_price_fix_fee=PRICE_OFFSET,
        )
        self.storage = None
        self.t = self.start
        self.ledger = []
        self._soc_hist = deque([STORAGE_DE_KW["init_soc"]] * 4, maxlen=4)
        if seed is not None:
            self.seed(seed)

    def seed(self, seed=None):
        self.np_random = np.random.RandomState(seed)
        return [seed]

    def reset(self):
        self.storage = DODDegradingBESS(**STORAGE_DE_KW)
        self.t = self.start
        self.ledger = []
        self._soc_hist = deque([self.storage.soc] * 4, maxlen=4)
        return self._make_obs()

    def step(self, action_idx):
        action_idx = int(action_idx)
        a = float(ACTIONS[action_idx])
        t = self.t
        soc_before = float(self.storage.soc)

        flow, degr_cost = self.storage.step(action=a, avail_power=float(self.re_power[t]))
        soc_after = float(self.storage.soc)

        e_delivered = max(float(self.re_power[t]) + flow, 0.0)
        cash = float(self.grid.get_grid_interaction(
            e_delivered, {"pool_price": float(self.price[t]), "demand": float(self.demand[t])}
        ))
        reward_econ = cash - float(degr_cost)

        if flow > 0:
            eff = (
                STORAGE_DE_KW["discharge_eff"]
                * STORAGE_DE_KW["aux_equip_eff"]
                * (1.0 - STORAGE_DE_KW["self_discharge"])
            )
            actual = flow / eff / STORAGE_DE_KW["max_discharge_rate"]
        elif flow < 0:
            actual = flow / STORAGE_DE_KW["max_charge_rate"]
        else:
            actual = 0.0

        u_soc = float(SOC_PENALTY_MAX - soc_after)
        u_corr = float(abs(a - actual) ** 2)
        soc_pen = u_soc * self.lambda_soc if self.training else 0.0
        corr_pen = u_corr * self.lambda_corr if self.training else 0.0
        reward = reward_econ - soc_pen - corr_pen

        entry = dict(
            idx=t, date=self.dates[t], price=float(self.price[t]),
            demand=float(self.demand[t]), re_power=float(self.re_power[t]),
            action_idx=action_idx, action=a, actual_action=float(actual),
            flow=float(flow), soc_before=soc_before, soc_after=soc_after,
            cash=float(cash), degr_cost=float(degr_cost),
            reward_econ=float(reward_econ), u_soc=u_soc, u_corr=u_corr,
            lambda_soc=self.lambda_soc, lambda_corr=self.lambda_corr,
            soc_pen=float(soc_pen), corr_pen=float(corr_pen),
            reward_env=float(reward), reward_raw=float(reward_econ),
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
        if self.group == "DE-B0":
            out = np.empty(40, np.float32)
            for i in range(4):
                row = max(self.start, self.t - 3 + i)
                out[i * 10:(i + 1) * 10] = self.feats.b0_frame(row, self._soc_hist[i])
            return out
        out = self.feats.static_obs(self.group, self.t).copy()
        if self.group == "DE-B3-Z":
            out[240:331] = 0.0
        soc_val = np.array([self.feats.soc_norm(float(self.storage.soc))], np.float32)
        return np.concatenate([out, soc_val]).astype(np.float32)
