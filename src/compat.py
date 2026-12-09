"""Backward-compatible module aliases for Stable-Baselines3 checkpoint deserialization.

The 460-run production server bundle (`code_bundle_sha256: 3748b3c1...c547a460`) and the
protocol-isolated NVIDIA RTX 4090 ablation runs imported feature extractors and Double-DQN
from flat top-level modules:
  - `models_r3`  -> German extractors (`B0Extractor`, `B3Extractor`, `FlatPExtractor`, `MMPExtractor`)
  - `models_ab`  -> Alberta extractors (`B0Extractor`, `B3Extractor`, `FlatPExtractor`, `MMPExtractor`)
  - `models_b0l` -> Long-history 24-frame stacking extractor (`B0LongExtractor`)
  - `algos_ddqn` -> `DoubleDQN`
  - `models`     -> Legacy German 2022/2023 attribution `B0Extractor` & `B3Extractor`
                    (preserves historical direct `fuse.0.*` sequential parameter path)

Registering these module aliases in `sys.modules` allows `DQN.load()`, `DoubleDQN.load()`,
`PPO.load()`, and `SAC.load()` to load all original unmodified `.zip` weights directly
without re-saving or altering any checkpoint archive.
"""
import sys
import types

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from src.models import algos_ddqn as _algos_ddqn
from src.models import models_ab as _models_ab
from src.models import models_b0l as _models_b0l
from src.models import models_de as _models_de


class _LegacyModelsB3ExtractorDE(BaseFeaturesExtractor):
    """Read-only compatibility extractor for historical DE B3 checkpoints (`models.B3Extractor`)
    whose fusion head was stored directly as `self.fuse = nn.Sequential(...)` (`fuse.0.weight`).
    """

    def __init__(self, observation_space, features_dim=64):
        super().__init__(observation_space, features_dim)
        self.gru = nn.GRU(_models_de.F, _models_de.FAST_HIDDEN, batch_first=True)
        self.slow = nn.Sequential(nn.Linear(_models_de.N_SLOW, _models_de.SLOW_HIDDEN), nn.LeakyReLU())
        self.fuse = nn.Sequential(nn.Linear(_models_de.FUSE_IN, features_dim), nn.LeakyReLU())

    def forward(self, observations):
        b = observations.shape[0]
        fast, fmask, slow, smask, soc = _models_de._split(observations)
        out, _ = self.gru(fast.reshape(b, _models_de.H, _models_de.F))
        return self.fuse(torch.cat([
            out[:, -1],
            self.slow(slow),
            fmask.mean(dim=1, keepdim=True),
            smask.mean(dim=1, keepdim=True),
            soc,
        ], dim=1))


def _build_legacy_models_module() -> types.ModuleType:
    mod = types.ModuleType("models")
    mod.B0Extractor = _models_de.B0ExtractorDE
    mod.B3Extractor = _LegacyModelsB3ExtractorDE
    mod.FlatPExtractor = _models_de.FlatPExtractorDE
    mod.MMPExtractor = _models_de.MMPExtractorDE
    mod.B0LongExtractor = _models_b0l.B0LongExtractor
    return mod


_LEGACY_MODELS_MOD = _build_legacy_models_module()


def register_legacy_module_aliases() -> None:
    sys.modules.setdefault("models_r3", _models_de)
    sys.modules.setdefault("models_ab", _models_ab)
    sys.modules.setdefault("models_b0l", _models_b0l)
    sys.modules.setdefault("algos_ddqn", _algos_ddqn)
    sys.modules.setdefault("models", _LEGACY_MODELS_MOD)


register_legacy_module_aliases()
