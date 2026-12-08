"""Causal dual-timescale feature construction for the German industrial BESS task (DE).

Observation structures:
  DE-B0   : 4 stacked frames x 10 features = 40 dims
  DE-B0-L : 24 stacked frames x 10 features = 240 dims (via B0LongHistory wrapper)
  DE-B3 / DE-FLAT-P / DE-MM-P / DE-B3-Z :
            fast 24x9 (216) + fast mask (24) + slow 7x12 (84) + slow mask (7) + SOC (1) = 332 dims
"""
import numpy as np
from src.config_protocol import CLIP, SOC_MEAN, SOC_STD

FAST_HOURS, SLOW_DAYS = 24, 7
EXOG = [
    "pool_price", "re_power", "demand",
    "cos_h", "sin_h", "cos_w", "sin_w", "cos_m", "sin_m",
]
SLOW_VARS = ["pool_price", "demand", "re_power"]
N_FAST, N_MASK = FAST_HOURS * len(EXOG), FAST_HOURS
N_SLOW, N_SMASK = SLOW_DAYS * 12, SLOW_DAYS
N_STATIC = N_FAST + N_MASK + N_SLOW + N_SMASK
GROUPS_332 = ("DE-B3", "DE-FLAT-P", "DE-MM-P", "DE-B3-Z")


def _fast_windows(x: np.ndarray):
    n = len(x)
    fast = np.zeros((n, FAST_HOURS, len(EXOG)), np.float32)
    mask = np.zeros((n, FAST_HOURS), np.float32)
    for k in range(FAST_HOURS):
        if k == 0:
            fast[:, -1] = x
            mask[:, -1] = 1.0
        else:
            fast[k:, -1 - k] = x[:-k]
            mask[k:, -1 - k] = 1.0
    return fast, mask


def _daily_stats(df):
    vals = df[SLOW_VARS].to_numpy(np.float64)
    days = vals.reshape(-1, 24, len(SLOW_VARS))
    stats = np.stack(
        [days.mean(axis=1), days.std(axis=1), days.min(axis=1), days.max(axis=1)],
        axis=-1,
    )
    return stats.reshape(len(days), -1).astype(np.float32)


def _slow_features(day_stats: np.ndarray):
    n_days = len(day_stats)
    n = n_days * 24
    slow = np.zeros((n, N_SLOW), np.float32)
    mask = np.zeros((n, N_SMASK), np.float32)
    day_idx = np.arange(n) // 24
    for t in range(n):
        d0 = day_idx[t]
        for k in range(1, SLOW_DAYS + 1):
            d = d0 - k
            if d >= 0:
                slow[t, (k - 1) * 12:(k - 1) * 12 + 12] = day_stats[d]
                mask[t, k - 1] = 1.0
    return slow, mask


def _assemble(df, fast, fmask, slow, smask, f_mean, f_std, s_mean, s_std):
    n = len(df)
    fast_n = np.clip((fast - f_mean) / f_std, -CLIP, CLIP).astype(np.float32)
    slow3 = slow.reshape(n, SLOW_DAYS, 12)
    slow_n = np.clip((slow3 - s_mean) / s_std, -CLIP, CLIP).reshape(n, N_SLOW).astype(np.float32)

    last = fast_n[:, -1, :]
    raw = np.zeros((n, 10), np.float32)
    raw[:, 0] = last[:, 2]        # demand
    raw[:, 2] = last[:, 0]        # pool_price
    raw[:, 3] = last[:, 1]        # re_power
    raw[:, 4:10] = last[:, 3:9]   # cyclic calendar encodings

    static = np.concatenate([fast_n.reshape(n, -1), fmask, slow_n, smask], axis=1)
    obs = {g: static for g in GROUPS_332}
    dim = {g: int(static.shape[1]) + 1 for g in GROUPS_332}
    dim["DE-B0"] = 40
    return dict(
        df=df, n=n, fast=fast_n, slow=slow_n, fmask=fmask, smask=smask,
        raw=raw, obs=obs, dim=dim, f_mean=f_mean, f_std=f_std,
        s_mean=s_mean, s_std=s_std,
    )


class _BaseDEFeatures:
    def soc_norm(self, soc: float) -> float:
        return (float(soc) - SOC_MEAN) / SOC_STD

    def b0_frame(self, t: int, soc: float) -> np.ndarray:
        frame = self.raw[int(t)].copy()
        frame[1] = self.soc_norm(soc)
        return frame

    def obs_dim(self, group: str) -> int:
        return int(self.dim[group])

    def scaling_arrays(self) -> dict:
        return dict(
            f_mean=self.f_mean, f_std=self.f_std,
            s_mean=self.s_mean, s_std=self.s_std,
            soc_mean=SOC_MEAN, soc_std=SOC_STD, clip=CLIP,
        )

    def static_obs(self, group: str, t: int) -> np.ndarray:
        if group == "DE-B0":
            raise ValueError("DE-B0 uses b0_frame()")
        return self.obs[group][int(t)]


class FeaturesDE(_BaseDEFeatures):
    """Fit causal fast/slow feature scalers strictly on source-year [fit_start, fit_end)."""

    def __init__(self, df, fit_start: int, fit_end: int):
        self.df = df
        self.fit_start, self.fit_end = int(fit_start), int(fit_end)
        x = df[EXOG].to_numpy(np.float32)
        fast, fmask = _fast_windows(x)
        slow, smask = _slow_features(_daily_stats(df))
        vf = fmask[self.fit_start:self.fit_end].astype(bool)
        f_mean = fast[self.fit_start:self.fit_end][vf].mean(axis=0)
        f_std = np.maximum(fast[self.fit_start:self.fit_end][vf].std(axis=0), 1e-6)
        vs = smask[self.fit_start:self.fit_end].astype(bool)
        s3 = slow.reshape(len(df), SLOW_DAYS, 12)
        s_mean = s3[self.fit_start:self.fit_end][vs].mean(axis=0)
        s_std = np.maximum(s3[self.fit_start:self.fit_end][vs].std(axis=0), 1e-6)
        self.__dict__.update(_assemble(df, fast, fmask, slow, smask, f_mean, f_std, s_mean, s_std))


class FrozenFeaturesDE(_BaseDEFeatures):
    """Apply immutable source-anchor scaling arrays to any target year without refitting."""

    def __init__(self, df, scaling: dict):
        self.df = df
        x = df[EXOG].to_numpy(np.float32)
        fast, fmask = _fast_windows(x)
        slow, smask = _slow_features(_daily_stats(df))
        self.__dict__.update(_assemble(
            df, fast, fmask, slow, smask,
            np.asarray(scaling["f_mean"], np.float32),
            np.asarray(scaling["f_std"], np.float32),
            np.asarray(scaling["s_mean"], np.float32),
            np.asarray(scaling["s_std"], np.float32),
        ))
