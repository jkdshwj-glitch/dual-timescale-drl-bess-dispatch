"""Unified feature-extractor registry across markets (DE, AB) and all 6 architectural variants: CDTF (B3), FS4 (B0), FS24 (B0-L), FLAT-P, MM-P, and CDTF-Z (B3-Z)."""
from src.config_protocol import normalize_group
from src.models.models_de import EXTRACTORS_DE
from src.models.models_ab import EXTRACTORS_AB


def get_extractor(market: str, group: str):
    full_group = normalize_group(market, group)
    registry = EXTRACTORS_DE if str(market).upper() == "DE" else EXTRACTORS_AB
    return registry[full_group]
