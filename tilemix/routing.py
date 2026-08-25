"""Static FP16/INT8 routing maps for bidirectional TileMix attention.

A routing map is a boolean tensor ``[num_head, num_m, num_n]`` at the kernel's
tile granularity (``BLOCK_M`` x ``BLOCK_N``), where ``True`` marks a score tile
computed in INT8 and ``False`` marks one kept in FP16.  Unlike the causal
kernel there is no 64-column packing limit, so 16k+ token sequences are routed
at full tile granularity.

The Krea 2 helper treats the joint ``[text, image]`` sequence specially: every
tile that reads a text key block or produces a text query row is forced to
FP16 (an "exact prefix"), and the requested INT8 ``percentage`` is measured
only over the image-image tiles that remain.

This module is self-contained (torch only) and reimplements only the
bidirectional routing policies used by the ComfyUI node.  The tile-centric
mixed-precision idea, and the pattern names, follow TileMix
(https://github.com/HanzhiZhang-Ulrica/TileMix); see the repository NOTICE.
"""

from __future__ import annotations

import torch

BIDIRECTIONAL_PATTERNS = ("zero", "one", "band", "global", "row_rand", "bigbird")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _legal_tiles(num_m: int, num_n: int, block_m: int, block_n: int, exact_prefix: int) -> torch.Tensor:
    """Tiles the routing policy may send to INT8 (those not touching the exact prefix)."""
    m_exact = (exact_prefix + block_m - 1) // block_m
    n_exact = (exact_prefix + block_n - 1) // block_n
    legal = torch.ones((num_m, num_n), dtype=torch.bool)
    legal[:m_exact, :] = False
    legal[:, :n_exact] = False
    return legal


def _band_int8_map(num_m, num_n, block_m, block_n, fp16_per_row: int, first_legal_col: int) -> torch.Tensor:
    """INT8 everywhere except one contiguous window of ``fp16_per_row`` key blocks per query row.

    The window is centred on the query block's diagonal position and slid
    inward at the sequence edges so every row keeps the same FP16 budget and
    the kernel sees a single FP16 run per row.
    """
    sparse = torch.ones((num_m, num_n), dtype=torch.bool)
    width = max(0, min(fp16_per_row, num_n - first_legal_col))
    for row in range(num_m):
        center = (row * block_m + block_m // 2) // block_n
        lo = min(max(center - width // 2, first_legal_col), num_n - width)
        sparse[row, lo : lo + width] = False
    return sparse


def _retarget_int8_fraction(sparse: torch.Tensor, legal: torch.Tensor, percentage: float, seed: int) -> torch.Tensor:
    """Flip tiles (within ``legal``) so the INT8 fraction over legal tiles hits ``percentage``."""
    result = (sparse & legal).clone()
    total = int(legal.sum().item())
    if total == 0:
        return result
    target = int(round(total * percentage))
    current = int(result.sum().item())
    add_int8 = current < target
    pool = (legal & ~result) if add_int8 else result
    candidates = torch.nonzero(pool, as_tuple=False)
    order = torch.randperm(len(candidates), generator=torch.Generator().manual_seed(seed))
    for idx in order.tolist():
        if current == target:
            break
        row, col = candidates[idx].tolist()
        result[row, col] = add_int8
        current += 1 if add_int8 else -1
    return result


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------
def make_bidirectional_tile_map(
    seq_len: int,
    block_m: int,
    block_n: int,
    pattern_type: str = "band",
    percentage: float | None = 0.5,
    *,
    exact_prefix: int = 0,
    num_head: int = 1,
    pattern_params: dict | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Build a bool ``[num_head, num_m, num_n]`` INT8 routing map for non-causal attention.

    ``percentage`` targets the INT8 fraction over *legal* tiles (those not
    touching the exact prefix).  ``zero`` and ``one`` ignore it.  Per-head maps
    differ only for the seeded random layouts (``row_rand``, ``bigbird``).
    """
    if pattern_type not in BIDIRECTIONAL_PATTERNS:
        raise ValueError(f"pattern_type must be one of {BIDIRECTIONAL_PATTERNS}, got {pattern_type!r}")
    if not 0 <= exact_prefix <= seq_len:
        raise ValueError(f"exact_prefix must lie in [0, {seq_len}], got {exact_prefix}")
    params = dict(pattern_params or {})
    num_m = (seq_len + block_m - 1) // block_m
    num_n = (seq_len + block_n - 1) // block_n
    legal = _legal_tiles(num_m, num_n, block_m, block_n, exact_prefix)
    legal_cols = int(legal[-1].sum().item()) if num_m else 0
    first_legal_col = num_n - legal_cols
    generator = torch.Generator().manual_seed(seed)

    def _rand_rows(fp16_per_row: int) -> torch.Tensor:
        sparse = torch.ones((num_m, num_n), dtype=torch.bool)
        for row in range(num_m):
            cols = first_legal_col + torch.randperm(legal_cols, generator=generator)[:fp16_per_row]
            sparse[row, cols] = False
        return sparse

    maps = []
    for _ in range(num_head):
        if pattern_type == "zero":
            sparse = torch.zeros((num_m, num_n), dtype=torch.bool)
        elif pattern_type == "one":
            sparse = torch.ones((num_m, num_n), dtype=torch.bool)
        elif pattern_type == "band":
            fp16_per_row = params.get("fp16_blocks_per_row")
            if fp16_per_row is None:
                fp16_per_row = int(round(legal_cols * (1.0 - (percentage or 0.0))))
            sparse = _band_int8_map(num_m, num_n, block_m, block_n, fp16_per_row, first_legal_col)
        elif pattern_type == "global":
            fp16_cols = int(round(legal_cols * (1.0 - (percentage or 0.0))))
            key_pos = params.get("key_pos", [])
            cols = sorted({pos // block_n for pos in key_pos if exact_prefix <= pos < seq_len})
            cols += [c for c in range(first_legal_col, num_n) if c not in cols][: max(0, fp16_cols - len(cols))]
            sparse = torch.ones((num_m, num_n), dtype=torch.bool)
            sparse[:, cols] = False
        elif pattern_type == "row_rand":
            fp16_per_row = int(round(legal_cols * (1.0 - (percentage or 0.0))))
            sparse = _rand_rows(fp16_per_row)
        else:  # bigbird: band + global columns + random, then retargeted to the budget
            fp16_per_row = int(round(legal_cols * (1.0 - (percentage or 0.0))))
            band = _band_int8_map(num_m, num_n, block_m, block_n, max(1, fp16_per_row // 2), first_legal_col)
            glob = torch.ones((num_m, num_n), dtype=torch.bool)
            glob[:, first_legal_col : first_legal_col + params.get("num_global_block", 2)] = False
            sparse = band & glob & _rand_rows(max(1, fp16_per_row // 4))
        sparse &= legal
        # band / global / row_rand hit the budget exactly and stay contiguous;
        # only bigbird's union of components needs retargeting.
        if pattern_type == "bigbird" and percentage is not None:
            sparse = _retarget_int8_fraction(sparse, legal, percentage, seed)
        maps.append(sparse)
    return torch.stack(maps, dim=0)


def make_krea2_tile_map(
    tokens: int,
    text_tokens: int,
    block_m: int = 128,
    block_n: int = 64,
    pattern_type: str = "band",
    percentage: float | None = 0.5,
    *,
    num_head: int = 1,
    pattern_params: dict | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Routing map for Krea 2's joint ``[text, image]`` sequence.

    Every tile reading a text key block or producing a text query row stays
    FP16; only image-image tiles are routed, and ``percentage`` counts those.
    """
    return make_bidirectional_tile_map(
        tokens,
        block_m,
        block_n,
        pattern_type,
        percentage,
        exact_prefix=text_tokens,
        num_head=num_head,
        pattern_params=pattern_params,
        seed=seed,
    )
