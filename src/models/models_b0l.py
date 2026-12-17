"""Identity feature extractor for flat 24-frame observation stacking FS24 (archival identifier: B0-L; 240-d DE / 192-d AB)."""
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class B0LongExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))

    def forward(self, observations):
        return observations
