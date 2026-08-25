"""Bidirectional TileMix attention for diffusion transformers.

Public API:
    from tilemix import tilemix_bidirectional_attention, TileMixBidirRouting
    from tilemix import make_krea2_tile_map, make_bidirectional_tile_map
"""

from .kernel import TileMixBidirRouting, tilemix_bidirectional_attention
from .routing import (
    BIDIRECTIONAL_PATTERNS,
    make_bidirectional_tile_map,
    make_krea2_tile_map,
)

__all__ = [
    "TileMixBidirRouting",
    "tilemix_bidirectional_attention",
    "BIDIRECTIONAL_PATTERNS",
    "make_bidirectional_tile_map",
    "make_krea2_tile_map",
]
