"""Krea 2 (gated single-stream MMDiT) integration for bidirectional TileMix.

Krea 2 joins text and image tokens as ``[text, image]`` and runs GQA with
48 query heads, 12 KV heads, QK RMSNorm, 3-axis RoPE, and a sigmoid attention
gate.  :func:`krea2_tilemix_attention` replaces only ``attn(q, k, v)``:

* every tile that reads a text key block or produces a text query row stays
  FP16, image-image tiles are routed FP16/INT8 by a static layout;
* GQA is handled inside the kernel, so the stock ``repeat_interleave`` of
  K/V to 48 heads is skipped entirely.

The ComfyUI node at the bottom mirrors ``comfy.ldm.krea2.model.Attention``
around that call and falls back to the stock forward for anything it cannot
handle (fp32 inputs, attention masks, short sequences, other models).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import torch

from .kernel import TileMixBidirRouting, tilemix_bidirectional_attention
from .routing import BIDIRECTIONAL_PATTERNS, make_krea2_tile_map

log = logging.getLogger(__name__)


class Krea2TileMixRouter:
    """Builds and caches Krea 2 routing maps per (joint tokens, text tokens)."""

    def __init__(
        self,
        pattern_type: str = "band",
        percentage: float = 0.5,
        *,
        block_m: int = 128,
        block_n: int = 64,
        smooth_k: bool = True,
        qk_fp32_accumulate: bool = False,
        seed: int = 42,
    ):
        if pattern_type not in BIDIRECTIONAL_PATTERNS:
            raise ValueError(f"pattern_type must be one of {BIDIRECTIONAL_PATTERNS}, got {pattern_type!r}")
        if not 0.0 <= percentage <= 1.0:
            raise ValueError(f"percentage must lie in [0, 1], got {percentage}")
        self.pattern_type = pattern_type
        self.percentage = float(percentage)
        self.block_m = int(block_m)
        self.block_n = int(block_n)
        self.smooth_k = bool(smooth_k)
        self.qk_fp32_accumulate = bool(qk_fp32_accumulate)
        self.seed = int(seed)
        self._cache: dict[tuple[int, int], TileMixBidirRouting] = {}

    def routing(self, tokens: int, text_tokens: int, device: torch.device) -> TileMixBidirRouting:
        key = (int(tokens), int(text_tokens))
        routing = self._cache.get(key)
        if routing is None:
            route = make_krea2_tile_map(
                tokens,
                text_tokens,
                self.block_m,
                self.block_n,
                self.pattern_type,
                self.percentage,
                seed=self.seed,
            )
            routing = TileMixBidirRouting(route, self.block_m, self.block_n)
            self._cache[key] = routing
        return routing.to(device)


def krea2_tilemix_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    text_tokens: int,
    router: Krea2TileMixRouter,
) -> torch.Tensor:
    """Attention for one Krea 2 block.

    ``q`` is ``[B, HQ, T, D]`` and ``k``/``v`` are ``[B, HK, T, D]`` after QK
    norm and RoPE, *before* any GQA expansion.  Returns ``[B, HQ, T, D]``.
    """
    routing = router.routing(q.shape[2], text_tokens, q.device)
    return tilemix_bidirectional_attention(
        q, k, v, routing, smooth_k=router.smooth_k, qk_fp32_accumulate=router.qk_fp32_accumulate
    )


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------
class _Unsupported(Exception):
    """An input that should run through Krea's original attention."""


class _DispatchLog:
    def __init__(self) -> None:
        self.active = False
        self.fallbacks: set[str] = set()

    def hit(self, tokens: int, text_tokens: int, int8_fraction: float) -> None:
        if not self.active:
            log.info(
                "[Krea2 TileMix] active (%d joint tokens; %d text tokens exact; %.0f%% of image tiles INT8)",
                tokens,
                text_tokens,
                100.0 * int8_fraction,
            )
            self.active = True

    def miss(self, reason: str) -> None:
        if reason not in self.fallbacks:
            self.fallbacks.add(reason)
            log.info("[Krea2 TileMix] dense fallback: %s", reason)


def _text_length(transformer_options: dict[str, Any], tokens: int) -> int:
    """Read Krea's ``[text_stop, image_stop]`` joint-sequence boundary."""
    img_slice = transformer_options.get("img_slice")
    if not isinstance(img_slice, (tuple, list)) or len(img_slice) != 2:
        raise _Unsupported("Krea img_slice is unavailable")
    text_tokens, image_stop = int(img_slice[0]), int(img_slice[1])
    if text_tokens <= 0 or text_tokens >= tokens or image_stop != tokens:
        raise _Unsupported(f"invalid Krea img_slice={img_slice!r} for {tokens} tokens")
    return text_tokens


def _is_krea2_model(diffusion_model: Any) -> bool:
    """Use structure instead of a version-specific concrete class check."""
    blocks = getattr(diffusion_model, "blocks", None)
    if not blocks or not hasattr(diffusion_model, "txtfusion"):
        return False
    attn = getattr(blocks[0], "attn", None)
    return all(hasattr(attn, name) for name in ("wq", "wk", "wv", "gate", "qknorm", "wo", "heads", "kvheads", "headdim"))


def _apply_rope(q: torch.Tensor, k: torch.Tensor, freqs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    from comfy.ldm.flux.math import apply_rope  # the same helper Krea's stock forward uses

    return apply_rope(q, k, freqs)


def _make_krea2_tilemix_forward(
    attn: Any,
    fallback_forward: Callable[..., torch.Tensor],
    *,
    router: Krea2TileMixRouter,
    min_tokens: int,
    strict: bool,
    dispatch_log: _DispatchLog,
) -> Callable[..., torch.Tensor]:
    """Build a Krea attention forward that changes only ``attn(q, k, v)``."""
    heads, kvheads, head_dim = int(attn.heads), int(attn.kvheads), int(attn.headdim)

    def forward(x, freqs=None, mask=None, transformer_options={}):
        # Keep the untouched inputs so the stock forward (and any third-party
        # attention hook inside it) runs exactly once on the fallback path.
        fallback_inputs = (freqs, mask, transformer_options)
        transformer_options = transformer_options or {}
        try:
            if x.ndim != 3 or x.requires_grad:
                raise _Unsupported("requires inference BLD hidden states")
            if mask is not None:
                raise _Unsupported("attention mask present")
            if x.dtype not in (torch.bfloat16, torch.float16) or x.device.type != "cuda":
                raise _Unsupported("requires bfloat16/float16 on CUDA")
            if heads % kvheads != 0:
                raise _Unsupported(f"invalid GQA heads={heads}, kvheads={kvheads}")
            batch, tokens, _ = x.shape
            if tokens < min_tokens:
                raise _Unsupported(f"{tokens} tokens < minimum {min_tokens}")
            text_tokens = _text_length(transformer_options, tokens)

            # This section mirrors comfy.ldm.krea2.model.Attention.forward.
            transformer_patches = transformer_options.get("patches", {})
            extra_options = transformer_options.copy()
            q, k, v, gate = attn.wq(x), attn.wk(x), attn.wv(x), attn.gate(x)
            q = q.unflatten(-1, (heads, head_dim)).transpose(1, 2)
            k = k.unflatten(-1, (kvheads, head_dim)).transpose(1, 2)
            v = v.unflatten(-1, (kvheads, head_dim)).transpose(1, 2)
            q, k = attn.qknorm(q, k)

            if "block_index" in transformer_options and "attn1_patch" in transformer_patches:
                for patch in transformer_patches["attn1_patch"]:
                    result = patch(q, k, v, pe=freqs, attn_mask=mask, extra_options=extra_options)
                    q, k, v = result.get("q", q), result.get("k", k), result.get("v", v)
                    freqs, mask = result.get("pe", freqs), result.get("attn_mask", mask)
                if mask is not None:
                    raise _Unsupported("attention patch installed a mask")

            if freqs is not None:
                q, k = _apply_rope(q, k, freqs)

            # GQA is resolved inside the kernel: no repeat_interleave of K/V.
            out = krea2_tilemix_attention(q, k, v, text_tokens, router)
            out = out.transpose(1, 2).reshape(batch, tokens, heads * head_dim)

            if "block_index" in transformer_options and "attn1_output_patch" in transformer_patches:
                for patch in transformer_patches["attn1_output_patch"]:
                    out = patch(out, extra_options)
            dispatch_log.hit(tokens, text_tokens, router.routing(tokens, text_tokens, x.device).int8_fraction)
            return attn.wo(out * torch.sigmoid(gate))

        except _Unsupported as error:
            dispatch_log.miss(str(error))
        except Exception as error:  # noqa: BLE001 - preserve original attention by default
            if strict:
                raise
            dispatch_log.miss(f"{type(error).__name__}: {error}")

        freqs, mask, transformer_options = fallback_inputs
        return fallback_forward(x, freqs=freqs, mask=mask, transformer_options=transformer_options)

    forward._krea2_tilemix_fallback = fallback_forward
    return forward


class Krea2TileMixAttentionPatch:
    """Patch Krea 2's gated joint-attention blocks with bidirectional TileMix."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "pattern": (
                    list(BIDIRECTIONAL_PATTERNS),
                    {
                        "default": "band",
                        "tooltip": "Which image-image score tiles compute in INT8. band keeps a diagonal window FP16; "
                        "one routes every image tile to INT8; zero is an FP16-only sanity mode.",
                    },
                ),
                "percentage": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Fraction of image-image tiles routed to INT8 (text tiles always stay FP16).",
                    },
                ),
                "min_tokens": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 256,
                        "max": 131072,
                        "step": 64,
                        "tooltip": "Keep Krea's original attention below this joint text+image token count.",
                    },
                ),
                "smooth_k": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Mean-centre K per head before INT8 quantisation (exact for softmax; improves INT8 accuracy).",
                    },
                ),
                "qk_fp32_accumulate": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Accumulate FP16-tile scores in fp32: SDPA-level accuracy for very sharp attention, "
                        "about 25% slower FP16 tiles.",
                    },
                ),
                "strict": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Raise TileMix errors instead of falling back to Krea's original attention.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = (
        "Patch only Krea 2's gated joint image/text attention with bidirectional TileMix "
        "(FP16/INT8 tile routing). Projections, QK norm, RoPE, sigmoid gate, and output projection remain stock."
    )

    def patch(
        self, model, enabled=True, pattern="band", percentage=0.5, min_tokens=1024, smooth_k=True,
        qk_fp32_accumulate=False, strict=False,
    ):
        if not enabled:
            return (model,)
        diffusion_model = model.get_model_object("diffusion_model")
        if not _is_krea2_model(diffusion_model):
            log.warning("[Krea2 TileMix] expected a Krea 2 SingleStreamDiT; returning model unchanged")
            return (model,)

        patched = model.clone()
        router = Krea2TileMixRouter(
            pattern, float(percentage), smooth_k=bool(smooth_k), qk_fp32_accumulate=bool(qk_fp32_accumulate)
        )
        dispatch_log = _DispatchLog()
        for index in range(len(diffusion_model.blocks)):
            path = f"diffusion_model.blocks.{index}.attn.forward"
            fallback = patched.get_model_object(path)
            fallback = getattr(fallback, "_krea2_tilemix_fallback", fallback)
            patched.add_object_patch(
                path,
                _make_krea2_tilemix_forward(
                    diffusion_model.blocks[index].attn,
                    fallback,
                    router=router,
                    min_tokens=int(min_tokens),
                    strict=bool(strict),
                    dispatch_log=dispatch_log,
                ),
            )
        log.info(
            "[Krea2 TileMix] patched %d blocks (pattern=%s, percentage=%.2f, min_tokens=%d, smooth_k=%s)",
            len(diffusion_model.blocks),
            pattern,
            float(percentage),
            int(min_tokens),
            bool(smooth_k),
        )
        return (patched,)


NODE_CLASS_MAPPINGS = {"Krea2TileMixAttentionPatch": Krea2TileMixAttentionPatch}
NODE_DISPLAY_NAME_MAPPINGS = {"Krea2TileMixAttentionPatch": "Krea 2 TileMix Attention (FP16/INT8 tiles)"}
