"""Accuracy tests for bidirectional TileMix (run with pytest or directly).

Every case compares against fp32 PyTorch SDPA.  Random N(0, 1) operands are
the worst case for INT8 routing (attention is nearly uniform, so every key
matters), so the INT8 tolerances below are deliberately loose for random data
while the FP16-only path is held to output-rounding accuracy.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tilemix import (  # noqa: E402
    TileMixBidirRouting,
    make_bidirectional_tile_map,
    make_krea2_tile_map,
    tilemix_bidirectional_attention,
)
from tilemix.kernel import build_run_pairs  # noqa: E402
from tilemix.krea2 import (  # noqa: E402
    Krea2TileMixRouter,
    _DispatchLog,
    _make_krea2_tilemix_forward,
    krea2_tilemix_attention,
)

DEVICE = "cuda"
FP16_TOL = {torch.float16: 3e-3, torch.bfloat16: 6e-3}
INT8_TOL = 1.5e-2

# Lengths straddling the 128/64 tile boundaries plus long odd lengths.
BOUNDARY_LENGTHS = [
    64, 127, 128, 129, 191, 192, 193, 1023, 1024, 1025, 2047, 2048, 2051, 3333,
    4095, 4096, 4097, 4100, 4159, 4160, 4161, 4607, 4608, 4609, 5001,
    8191, 8192, 8193, 12288, 16383, 16384, 16385, 16896,
]


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    return (out.float() - ref.float()).norm().div(ref.float().norm()).item()


def _reference(q, k, v, heads_per_chunk=2):
    """fp32 PyTorch SDPA, evaluated a few heads at a time so 16k-token cases fit in memory."""
    rep = q.shape[1] // k.shape[1]
    kf, vf = k.float().repeat_interleave(rep, 1), v.float().repeat_interleave(rep, 1)
    outs = [
        F.scaled_dot_product_attention(q[:, h : h + heads_per_chunk].float(), kf[:, h : h + heads_per_chunk], vf[:, h : h + heads_per_chunk])
        for h in range(0, q.shape[1], heads_per_chunk)
    ]
    return torch.cat(outs, dim=1)


def _random_qkv(B, HQ, HK, T, D, dtype, seed=0, qk_std=1.0, v_std=1.0):
    """qk_std > 1 sharpens the softmax (score std = qk_std**2); v_std stresses the fp16 PV range."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    q = torch.randn(B, HQ, T, D, device=DEVICE, dtype=dtype, generator=g) * qk_std
    k = torch.randn(B, HK, T, D, device=DEVICE, dtype=dtype, generator=g) * qk_std
    v = torch.randn(B, HK, T, D, device=DEVICE, dtype=dtype, generator=g) * v_std
    return q, k, v


def _random_route(HK, T, frac, block_m=128, block_n=64, seed=0):
    M, N = -(-T // block_m), -(-T // block_n)
    g = torch.Generator().manual_seed(seed)
    return TileMixBidirRouting(torch.rand(HK, M, N, generator=g) < frac, block_m, block_n)


def test_run_pairs_cover_every_block_exactly_once():
    g = torch.Generator().manual_seed(1)
    route = torch.rand(3, 5, 37, generator=g) < 0.5
    runs, n_pairs = build_run_pairs(route)
    for h in range(3):
        for m in range(5):
            seen = []
            for p in range(int(n_pairs[h, m])):
                f0, f1, i0, i1 = runs[h, m, p].tolist()
                assert f0 <= f1 == i0 <= i1
                seen += [(b, False) for b in range(f0, f1)] + [(b, True) for b in range(i0, i1)]
            assert [b for b, _ in seen] == list(range(37))
            assert [flag for _, flag in seen] == route[h, m].tolist()


def test_matches_sdpa_across_lengths_dtypes_and_routing():
    worst = {"fp16": 0.0, "int8": 0.0}
    for T in BOUNDARY_LENGTHS:
        for dtype in (torch.float16, torch.bfloat16):
            q, k, v = _random_qkv(1, 8, 2, T, 128, dtype)
            ref = _reference(q, k, v)
            for frac in (0.0, 0.5, 1.0):
                out = tilemix_bidirectional_attention(q, k, v, _random_route(2, T, frac))
                rel = _rel_l2(out, ref)
                tol = FP16_TOL[dtype] if frac == 0.0 else INT8_TOL
                assert rel < tol, f"T={T} {dtype} int8={frac}: rel_l2={rel:.3e} > {tol}"
                key = "fp16" if frac == 0.0 else "int8"
                worst[key] = max(worst[key], rel)
    print(f"worst rel_l2 over {len(BOUNDARY_LENGTHS)} lengths: fp16-path={worst['fp16']:.2e} int8={worst['int8']:.2e}")


def test_input_scale_sharp_softmax_and_large_values():
    """Sharper attention (large scores) exposes INT8 error; large V exposes fp16 range limits."""
    print()
    for T in (4097, 8192):
        for qk_std, v_std in [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (1.0, 64.0), (3.0, 64.0)]:
            q, k, v = _random_qkv(1, 8, 2, T, 128, torch.bfloat16, qk_std=qk_std, v_std=v_std)
            ref = _reference(q, k, v)
            fp16_rel = _rel_l2(tilemix_bidirectional_attention(q, k, v, _random_route(2, T, 0.0)), ref)
            int8_rel = _rel_l2(tilemix_bidirectional_attention(q, k, v, _random_route(2, T, 1.0)), ref)
            sdpa_rel = _rel_l2(F.scaled_dot_product_attention(q, k, v, enable_gqa=True), ref)
            score_std = qk_std * qk_std
            print(f"T={T} score_std~{score_std:.0f} v_std={v_std:4.0f}: sdpa(bf16)={sdpa_rel:.2e} fp16-path={fp16_rel:.2e} all-int8={int8_rel:.2e}")
            assert torch.isfinite(ref).all()
            assert fp16_rel < 3 * sdpa_rel + 1e-3, (T, qk_std, v_std, fp16_rel, sdpa_rel)
            assert int8_rel < 5e-2, (T, qk_std, v_std, int8_rel)


def test_mixed_token_scales_within_one_sequence():
    """Per-token magnitudes vary 16x inside one sequence plus a few 4x outlier keys with 8x values."""
    print()
    for T in (4097, 8193):
        q, k, v = _random_qkv(1, 8, 2, T, 128, torch.bfloat16, qk_std=1.5)
        g = torch.Generator(device=DEVICE).manual_seed(3)
        q = q * (0.25 + 3.75 * torch.rand(1, 8, T, 1, device=DEVICE, generator=g)).to(q.dtype)
        k = k * (0.25 + 3.75 * torch.rand(1, 2, T, 1, device=DEVICE, generator=g)).to(k.dtype)
        outliers = torch.randperm(T, device=DEVICE, generator=g)[:8]
        k[:, :, outliers] *= 4.0
        v[:, :, outliers] *= 8.0
        ref = _reference(q, k, v)
        sdpa_rel = _rel_l2(F.scaled_dot_product_attention(q, k, v, enable_gqa=True), ref)
        fp16_rel = _rel_l2(tilemix_bidirectional_attention(q, k, v, _random_route(2, T, 0.0)), ref)
        fp32acc_rel = _rel_l2(tilemix_bidirectional_attention(q, k, v, _random_route(2, T, 0.0), qk_fp32_accumulate=True), ref)
        int8_rel = _rel_l2(tilemix_bidirectional_attention(q, k, v, _random_route(2, T, 1.0)), ref)
        print(f"T={T} mixed scales: sdpa(bf16)={sdpa_rel:.2e} fp16-path={fp16_rel:.2e} fp16-path/fp32-acc={fp32acc_rel:.2e} all-int8={int8_rel:.2e}")
        # All-INT8 is the adversarial extreme here (every outlier key tile in INT8);
        # the Krea 2 policy keeps such prefix/outlier tiles FP16 by construction.
        assert fp16_rel < 1e-2 and fp32acc_rel < 3 * sdpa_rel + 1e-3 and int8_rel < 1e-1


def test_batch_gqa_and_head_dims():
    for (B, HQ, HK, T, D, bm, bn) in [
        (2, 8, 2, 1000, 128, 128, 64),
        (3, 4, 4, 777, 64, 128, 64),
        (2, 6, 2, 513, 32, 64, 64),
        (1, 4, 2, 1000, 128, 64, 64),
        (1, 4, 2, 1000, 128, 128, 128),
        (1, 48, 12, 1536, 128, 128, 64),
    ]:
        q, k, v = _random_qkv(B, HQ, HK, T, D, torch.bfloat16)
        ref = _reference(q, k, v)
        out = tilemix_bidirectional_attention(q, k, v, _random_route(HK, T, 0.5, bm, bn))
        rel = _rel_l2(out, ref)
        assert rel < INT8_TOL, f"{(B, HQ, HK, T, D, bm, bn)}: {rel:.3e}"


def test_shared_head_routing_and_no_smoothing():
    q, k, v = _random_qkv(1, 8, 2, 2048, 128, torch.bfloat16)
    ref = _reference(q, k, v)
    route = torch.rand(1, 16, 32) < 0.5  # one map shared by every KV head
    for smooth in (True, False):
        out = tilemix_bidirectional_attention(q, k, v, TileMixBidirRouting(route), smooth_k=smooth)
        assert _rel_l2(out, ref) < INT8_TOL


def test_k_smoothing_removes_channel_bias_error():
    q, k, v = _random_qkv(1, 8, 2, 4096, 128, torch.bfloat16)
    k = k + 6.0 * torch.randn(1, 2, 1, 128, device=DEVICE, dtype=torch.bfloat16)  # DiT-style shared K offset
    ref = _reference(q, k, v)
    routing = TileMixBidirRouting(torch.ones(2, 32, 64, dtype=torch.bool))
    plain = _rel_l2(tilemix_bidirectional_attention(q, k, v, routing, smooth_k=False), ref)
    smooth = _rel_l2(tilemix_bidirectional_attention(q, k, v, routing, smooth_k=True), ref)
    assert smooth < INT8_TOL and smooth < plain / 2, (plain, smooth)
    print(f"all-INT8 with biased K: smooth_k=False {plain:.2e} -> smooth_k=True {smooth:.2e}")


def test_krea2_tile_map_semantics():
    tokens, text = 4608, 512
    for pattern in ("zero", "one", "band", "global", "row_rand", "bigbird"):
        route = make_krea2_tile_map(tokens, text, 128, 64, pattern, 0.5)
        assert route.shape == (1, 36, 72)
        assert not route[0, :4].any(), "text query rows must stay FP16"
        assert not route[0, :, :8].any(), "text key blocks must stay FP16"
        legal = route[0, 4:, 8:]
        expected = {"zero": 0.0, "one": 1.0}.get(pattern, 0.5)
        assert abs(legal.float().mean().item() - expected) < 0.02, (pattern, legal.float().mean().item())
    band = make_krea2_tile_map(tokens, text, 128, 64, "band", 0.5)
    assert TileMixBidirRouting(band).max_pairs <= 2
    odd = make_bidirectional_tile_map(4097, 128, 64, "band", 0.7, num_head=2)
    assert odd.shape == (2, 33, 65) and abs(odd.float().mean().item() - 0.7) < 0.02


def test_krea2_attention_function():
    router = Krea2TileMixRouter("band", 0.5)
    for tokens, text in [(4608, 512), (4112, 512), (2048 + 77, 77)]:
        q, k, v = _random_qkv(1, 48, 12, tokens, 128, torch.bfloat16)
        ref = _reference(q, k, v)
        out = krea2_tilemix_attention(q, k, v, text, router)
        rel = _rel_l2(out, ref)
        text_rel = _rel_l2(out[:, :, :text], ref[:, :, :text])
        assert rel < INT8_TOL and text_rel < FP16_TOL[torch.bfloat16], (tokens, rel, text_rel)


class _PairIdentity(nn.Module):
    def forward(self, q, k):
        return q, k


class _TinyKreaAttention(nn.Module):
    heads, kvheads, headdim = 4, 1, 128

    def __init__(self):
        super().__init__()
        dim = self.heads * self.headdim
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, self.kvheads * self.headdim, bias=False)
        self.wv = nn.Linear(dim, self.kvheads * self.headdim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=True)
        self.qknorm = _PairIdentity()
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x, freqs=None, mask=None, transformer_options={}):
        q = self.wq(x).unflatten(-1, (self.heads, self.headdim)).transpose(1, 2)
        k = self.wk(x).unflatten(-1, (self.kvheads, self.headdim)).transpose(1, 2)
        v = self.wv(x).unflatten(-1, (self.kvheads, self.headdim)).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        return self.wo(out.transpose(1, 2).reshape_as(x) * torch.sigmoid(self.gate(x)))


def test_krea2_node_forward_and_fallback():
    torch.manual_seed(7)
    attn = _TinyKreaAttention().to(DEVICE, torch.bfloat16).eval()
    x = torch.randn(1, 1024 + 64, attn.heads * attn.headdim, device=DEVICE, dtype=torch.bfloat16)
    options = {"img_slice": [64, x.shape[1]], "block_index": 0}
    calls = []

    def fallback(*args, **kwargs):
        calls.append(1)
        return attn(*args, **kwargs)

    def build(min_tokens):
        return _make_krea2_tilemix_forward(
            attn, fallback, router=Krea2TileMixRouter("band", 0.5), min_tokens=min_tokens, strict=True,
            dispatch_log=_DispatchLog(),
        )

    with torch.inference_mode():
        reference = attn(x, transformer_options=options)
        out = build(min_tokens=256)(x, transformer_options=options)
        assert not calls and out.shape == x.shape and torch.isfinite(out).all()
        assert _rel_l2(out, reference) < INT8_TOL
        fallback_out = build(min_tokens=4096)(x, transformer_options=options)
        assert calls == [1] and torch.equal(fallback_out, reference)
        masked = build(min_tokens=256)(x, mask=torch.zeros(1, 1, 1, 1, device=DEVICE), transformer_options=options)
        assert calls == [1, 1] and masked.shape == x.shape


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} tests passed")
