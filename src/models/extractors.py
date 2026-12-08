"""Unified feature-extractor registry across markets (DE, AB) and all 6 architectural variants."""
from src.config_protocol import normalize_group
from src.models.models_de import EXTRACTORS_DE
from src.models.models_ab import EXTRACTORS_AB


def get_extractor(market: str, group: str):
    full_group = normalize_group(market, group)
    registry = EXTRACTORS_DE if str(market).upper() == "DE" else EXTRACTORS_AB
    return registry[full_group]
