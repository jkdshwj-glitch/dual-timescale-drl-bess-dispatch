"""Causal dual-timescale feature construction for the Alberta wholesale arbitrage task (AB).

Observation structures:
  AB-B0   : 4 stacked frames x 8 features = 32 dims
  AB-B0-L : 24 stacked frames x 8 features = 192 dims (via B0LongHistory wrapper)
  AB-B3 / AB-FLAT-P / AB-MM-P / AB-B3-Z :
            fast 24x7 (168) + fast mask (24) + slow 7x4 (28) + slow mask (7) + SOC (1) = 228 dims
"""
import numpy as np
from src.config_protocol import CLIP, SOC_MEAN, SOC_STD

H, DAYS, STATS = 24, 7, 4
EXOG = ["pool_price", "cos_h", "sin_h", "cos_w", "sin_w", "cos_m", "sin_m"]
N_FAST, N_FMASK = H * len(EXOG), H
N_SLOW, N_SMASK = DAYS * STATS, DAYS
N_STATIC = N_FAST + N_FMASK + N_SLOW + N_SMASK


def raw_features(df):
    x = df[EXOG].to_numpy(np.float32)
    n = len(x)
    if n % 24:
        raise ValueError("Timeline must contain complete 24-hour UTC days")
    fast = np.zeros((n, H, len(EXOG)), np.float32)
    fmask = np.zeros((n, H), np.float32)
    for k in range(H):
        fast[k:, H - 1 - k] = x[:n - k]
        fmask[k:, H - 1 - k] = 1.0

    prices = df["pool_price"].to_numpy(np.float64).reshape(-1, 24)
    daily = np.stack(
        [prices.mean(axis=1), prices.std(axis=1, ddof=0), prices.min(axis=1), prices.max(axis=1)],
        axis=1,
    ).astype(np.float32)
    slow = np.zeros((n, DAYS, STATS), np.float32)
    smask = np.zeros((n, DAYS), np.float32)
    d0 = np.arange(n) // 24
    for k in range(1, DAYS + 1):
        valid = d0 >= k
        slow[valid, k - 1] = daily[d0[valid] - k]
        smask[valid, k - 1] = 1.0
    return fast, fmask, slow, smask


def fit_scaling(df, fit_start: int = 0, fit_end: int = 5088) -> dict:
    if not 0 <= fit_start < fit_end <= len(df):
        raise ValueError("Invalid fit anchors")
    fast, fmask, slow, smask = raw_features(df)
    ff = fast[fit_start:fit_end][fmask[fit_start:fit_end].astype(bool)]
    ss = slow[fit_start:fit_end][smask[fit_start:fit_end].astype(bool)]
    if len(ff) == 0 or len(ss) == 0:
        raise ValueError("Fit anchors contain no available history")
    return dict(
        f_mean=ff.mean(axis=0).astype(np.float32),
        f_std=np.maximum(ff.std(axis=0), np.float32(1e-6)),
        s_mean=ss.mean(axis=0).astype(np.float32),
        s_std=np.maximum(ss.std(axis=0), np.float32(1e-6)),
        soc_mean=SOC_MEAN,
        soc_std=SOC_STD,
        clip=CLIP,
    )


class FrozenFeaturesAB:
    """Apply immutable source-anchor scaling arrays to any Alberta target year."""

    def __init__(self, df, scaling: dict):
        self.df = df
        self.scaling = scaling
        fast, self.fmask, slow, self.smask = raw_features(df)
        fm = np.asarray(scaling["f_mean"], np.float32)
        fs = np.asarray(scaling["f_std"], np.float32)
        sm = np.asarray(scaling["s_mean"], np.float32)
        ss = np.asarray(scaling["s_std"], np.float32)
        if (fm.shape, fs.shape, sm.shape, ss.shape) != ((len(EXOG),), (len(EXOG),), (STATS,), (STATS,)):
            raise ValueError("Unexpected scaling shapes")
        if not all(np.isfinite(a).all() for a in (fm, fs, sm, ss)):
            raise ValueError("Non-finite scaling parameters")
        if np.any(fs < 1e-6) or np.any(ss < 1e-6):
            raise ValueError("Scaling standard deviation below 1e-6 floor")
        self.f_mean, self.f_std = fm, fs
        self.s_mean, self.s_std = sm, ss
        self.fast = np.clip((fast - fm) / fs, -CLIP, CLIP).astype(np.float32)
        self.slow = np.clip((slow - sm) / ss, -CLIP, CLIP).astype(np.float32)
        self.static = np.concatenate(
            [self.fast.reshape(len(df), -1), self.fmask, self.slow.reshape(len(df), N_SLOW), self.smask],
            axis=1,
        ).astype(np.float32)
        self.price = df["pool_price"].to_numpy(np.float64)
        self.dates = df["Date"].astype(str).to_numpy()

    def obs_dim(self, group: str) -> int:
        return 32 if group == "AB-B0" else N_STATIC + 1

    @staticmethod
    def soc_norm(soc: float) -> float:
        return (float(soc) - SOC_MEAN) / SOC_STD

    def b0_frame(self, t: int, soc: float) -> np.ndarray:
        last = self.fast[int(t), -1]
        return np.concatenate([last[:1], np.array([self.soc_norm(soc)], np.float32), last[1:]]).astype(np.float32)

    def obs(self, t: int, soc: float, zero_slow: bool = False) -> np.ndarray:
        out = np.empty(N_STATIC + 1, np.float32)
        out[:N_STATIC] = self.static[int(t)]
        if zero_slow:
            out[192:227] = 0.0
        out[-1] = self.soc_norm(soc)
        return out
