"""PyTorch / Stable-Baselines3 feature extractors for Alberta (AB, 228-dim CDTF [B3], FS4 [B0], FS24 [B0-L], and CDTF-Z [B3-Z] ablations)."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from src.models.models_b0l import B0LongExtractor


def _split(obs):
    return obs[:, :168], obs[:, 168:192], obs[:, 192:220], obs[:, 220:227], obs[:, 227:228]


class _FuseAB(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(99, 64), nn.LeakyReLU(0.01))

    def forward(self, fast, slow, fmask, smask, soc):
        return self.net(torch.cat([
            fast, slow,
            fmask.mean(1, keepdim=True),
            smask.mean(1, keepdim=True),
            soc,
        ], dim=1))


class B3ExtractorAB(BaseFeaturesExtractor):
    """Proposed causal dual-timescale fusion encoder CDTF (archival ID: B3; also used by CDTF-Z [B3-Z]): Fast GRU(7->64) + Slow MLP(28->32) + Fusion(99->64)."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=64)
        self.gru = nn.GRU(7, 64, batch_first=True)
        self.slow = nn.Sequential(nn.Linear(28, 32), nn.LeakyReLU(0.01))
        self.fuse = _FuseAB()

    def forward(self, obs):
        fast, fm, slow, sm, soc = _split(obs)
        out, _ = self.gru(fast.reshape(-1, 24, 7))
        return self.fuse(out[:, -1], self.slow(slow), fm, sm, soc)


class FlatPExtractorAB(BaseFeaturesExtractor):
    """Parameter-matched monolithic flat MLP (228 -> 73 -> 64) without fast/slow branch split."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=64)
        self.net = nn.Sequential(
            nn.Linear(228, 73), nn.LeakyReLU(0.01),
            nn.Linear(73, 64), nn.LeakyReLU(0.01),
        )

    def forward(self, obs):
        return self.net(obs)


class MMPExtractorAB(BaseFeaturesExtractor):
    """Parameter-matched two-branch MLP replacing fast GRU with fast MLP (168 -> 60 -> 64)."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=64)
        self.fast = nn.Sequential(
            nn.Linear(168, 60), nn.LeakyReLU(0.01),
            nn.Linear(60, 64), nn.LeakyReLU(0.01),
        )
        self.slow = nn.Sequential(nn.Linear(28, 32), nn.LeakyReLU(0.01))
        self.fuse = _FuseAB()

    def forward(self, obs):
        fast, fm, slow, sm, soc = _split(obs)
        return self.fuse(self.fast(fast), self.slow(slow), fm, sm, soc)


class B0ExtractorAB(BaseFeaturesExtractor):
    """4-frame single-timescale flat stack baseline FS4 (archival identifier: B0)."""
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=32)

    def forward(self, obs):
        return obs


EXTRACTORS_AB = {
    "AB-B3": B3ExtractorAB,
    "AB-B3-Z": B3ExtractorAB,
    "AB-FLAT-P": FlatPExtractorAB,
    "AB-MM-P": MMPExtractorAB,
    "AB-B0": B0ExtractorAB,
    "AB-B0-L": B0LongExtractor,
}

# Production checkpoint deserialization aliases (`models_ab`)
B0Extractor = B0ExtractorAB
B3Extractor = B3ExtractorAB
FlatPExtractor = FlatPExtractorAB
MMPExtractor = MMPExtractorAB
Fuse = _FuseAB
split = _split
EXTRACTORS = EXTRACTORS_AB
