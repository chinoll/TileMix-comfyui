"""ComfyUI-TileMix: bidirectional tile-centric mixed-precision attention.

Exposes the Krea 2 TileMix attention patch node.  The Triton kernel loads
lazily, so ComfyUI still starts (with the node hidden) on machines without a
working Triton / CUDA build.
"""

import logging

log = logging.getLogger(__name__)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

try:
    from .tilemix.krea2 import (
        NODE_CLASS_MAPPINGS as KREA2_NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as KREA2_NODE_DISPLAY_NAME_MAPPINGS,
    )

    NODE_CLASS_MAPPINGS.update(KREA2_NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(KREA2_NODE_DISPLAY_NAME_MAPPINGS)
except Exception as error:  # noqa: BLE001 - keep ComfyUI booting if Triton is missing
    log.warning("[TileMix] Krea 2 node not loaded (%s: %s)", type(error).__name__, error)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
