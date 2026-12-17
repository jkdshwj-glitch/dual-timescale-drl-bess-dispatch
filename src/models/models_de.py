"""PyTorch / Stable-Baselines3 feature extractors for Germany (DE, 332-dim CDTF [B3], FS4 [B0], FS24 [B0-L], and CDTF-Z [B3-Z] ablations)."""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from src.models.models_b0l import B0LongExtractor

H, F = 24, 9
N_FAST, N_MASK = H * F, H          # 216, 24
N_SLOW, N_SMASK = 7 * 12, 7        # 84, 7
FAST_HIDDEN, SLOW_HIDDEN = 64, 32
FUSE_IN = FAST_HIDDEN + SLOW_HIDDEN + 2 + 1   # 99
FLAT_WIDTH = 59
MM_FAST_WIDTH = 51


class B0ExtractorDE(BaseFeaturesExtractor):
    """4-frame single-timescale flat stack baseline FS4 (archival identifier: B0)."""
    def __init__(self, observation_space, features_dim=40):
        super().__init__(observation_space, features_dim)

    def forward(self, observations):
        return observations


class _FuseDE(nn.Module):
    def __init__(self, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FUSE_IN, out_dim), nn.LeakyReLU())

    def forward(self, fast_enc, slow_enc, fmask, smask, soc):
        return self.net(torch.cat([
            fast_enc, slow_enc,
            fmask.mean(dim=1, keepdim=True),
            smask.mean(dim=1, keepdim=True),
            soc,
        ], dim=1))


def _split(observations):
    fast = observations[:, :N_FAST]
    fmask = observations[:, N_FAST:N_FAST + N_MASK]
    slow = observations[:, N_FAST + N_MASK:N_FAST + N_MASK + N_SLOW]
    smask = observations[:, N_FAST + N_MASK + N_SLOW:N_FAST + N_MASK + N_SLOW + N_SMASK]
    return fast, fmask, slow, smask, observations[:, -1:]


class B3ExtractorDE(BaseFeaturesExtractor):
    """Proposed causal dual-timescale fusion encoder CDTF (archival ID: B3; also used by CDTF-Z [B3-Z]): Fast GRU(9->64) + Slow MLP(84->32) + Fusion(99->64)."""

    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.gru = nn.GRU(F, FAST_HIDDEN, batch_first=True)
        self.slow = nn.Sequential(nn.Linear(N_SLOW, SLOW_HIDDEN), nn.LeakyReLU())
        self.fuse = _FuseDE(features_dim)

    def forward(self, observations):
        b = observations.shape[0]
        fast, fmask, slow, smask, soc = _split(observations)
        out, _ = self.gru(fast.reshape(b, H, F))
        return self.fuse(out[:, -1], self.slow(slow), fmask, smask, soc)


class FlatPExtractorDE(BaseFeaturesExtractor):
    """Parameter-matched monolithic flat MLP (332 -> 59 -> 64) without fast/slow branch split."""

    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.net = nn.Sequential(
            nn.Linear(N_FAST + N_MASK + N_SLOW + N_SMASK + 1, FLAT_WIDTH),
            nn.LeakyReLU(),
            nn.Linear(FLAT_WIDTH, features_dim),
            nn.LeakyReLU(),
        )

    def forward(self, observations):
        return self.net(observations)


class MMPExtractorDE(BaseFeaturesExtractor):
    """Parameter-matched two-branch MLP replacing fast GRU with fast MLP (216 -> 51 -> 64)."""

    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.fast = nn.Sequential(
            nn.Linear(N_FAST, MM_FAST_WIDTH),
            nn.LeakyReLU(),
            nn.Linear(MM_FAST_WIDTH, FAST_HIDDEN),
            nn.LeakyReLU(),
        )
        self.slow = nn.Sequential(nn.Linear(N_SLOW, SLOW_HIDDEN), nn.LeakyReLU())
        self.fuse = _FuseDE(features_dim)

    def forward(self, observations):
        fast, fmask, slow, smask, soc = _split(observations)
        return self.fuse(self.fast(fast), self.slow(slow), fmask, smask, soc)


EXTRACTORS_DE = {
    "DE-B3": B3ExtractorDE,
    "DE-B3-Z": B3ExtractorDE,
    "DE-FLAT-P": FlatPExtractorDE,
    "DE-MM-P": MMPExtractorDE,
    "DE-B0": B0ExtractorDE,
    "DE-B0-L": B0LongExtractor,
}

# Production checkpoint deserialization aliases (`models_r3` / legacy `models`)
B0Extractor = B0ExtractorDE
B3Extractor = B3ExtractorDE
FlatPExtractor = FlatPExtractorDE
MMPExtractor = MMPExtractorDE
_Fuse = _FuseDE
EXTRACTORS = EXTRACTORS_DE
