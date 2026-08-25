"""Bidirectional (non-causal) TileMix attention.

Every (query-block, key-block) tile of the dense score matrix is routed to
either an FP16 or an INT8 score path by a static per-row routing map, and
both paths update one online-softmax state, exactly as in the causal kernel.

Routing representation.  The bidirectional case has no masked triangle, so
the routing is known completely on the host.  Each row of the tile map is
compressed into a sequence of ``(fp16_start, fp16_end, int8_start, int8_end)``
run pairs (runs may be empty).  The kernel walks the pairs and runs one
homogeneous, directly-indexed inner loop per run, so Triton can software
pipeline both precision paths and no data-dependent branch or indirect index
sits inside the hot loop.  Online softmax is invariant to key-block order.
Structured layouts (exact text prefix, diagonal band, global columns) need
only a handful of pairs per row; arbitrary maps are still exact, only slower.

Numerics for BF16 models (Krea 2 is bf16):

* bf16 has 8 mantissa bits, fp16 has 11, so casting operands bf16 -> fp16 is
  lossless in precision; only the range differs.  QK^T therefore runs on the
  fp16-input / fp16-accumulate tensor-core path (2x the fp32-accumulate rate
  on consumer Blackwell/Ada), with the accumulate error (2^-11) well below
  the bf16 input noise floor (2^-8).  Q is pre-scaled by sm_scale*log2(e),
  which keeps the fp16 range safe for QK-normalised models.  K and V are
  materialised once as fp16 (cheap: GQA models have few KV heads) so the
  hot loop performs no in-register conversions.
* P.V is computed per tile with fp16 accumulation, but the cross-tile
  accumulator, the row max, and the row sum are kept in fp32.  bf16
  activations can carry magnitudes that overflow an fp16 running sum over a
  long sequence; fp32 removes that failure mode.
* INT8 tiles use per-token symmetric quantisation of Q and K.  K is
  mean-centred per (batch, kv-head) before quantisation ("K smoothing"):
  softmax is invariant to a per-query constant, so q.mean(k) is added back
  inside the kernel and the FP16 path is left untouched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


# --------------------------------------------------------------------------
# Per-token INT8 quantisation (BHSD layout)
# --------------------------------------------------------------------------
@triton.jit
def _quant_per_token_kernel(
    X, X8, S, MEAN,
    stride_xb, stride_xh, stride_xt,
    stride_x8b, stride_x8h, stride_x8t,
    stride_sb, stride_sh,
    stride_mb, stride_mh,
    T,
    SMOOTH: tl.constexpr, BLOCK_T: tl.constexpr, D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, D)
    valid = offs_t < T

    x_ptrs = X + off_b * stride_xb + off_h * stride_xh + offs_t[:, None] * stride_xt + offs_d[None, :]
    x = tl.load(x_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
    if SMOOTH:
        mean = tl.load(MEAN + off_b * stride_mb + off_h * stride_mh + offs_d).to(tl.float32)
        x = x - mean[None, :]

    amax = tl.max(tl.abs(x), 1)
    scale = tl.maximum(amax, 1e-6) / 127.0
    x8 = tl.extra.cuda.libdevice.rint(x / scale[:, None]).to(tl.int8)

    x8_ptrs = X8 + off_b * stride_x8b + off_h * stride_x8h + offs_t[:, None] * stride_x8t + offs_d[None, :]
    tl.store(x8_ptrs, x8, mask=valid[:, None])
    tl.store(S + off_b * stride_sb + off_h * stride_sh + offs_t, scale, mask=valid)


def quantize_per_token(x: torch.Tensor, mean: torch.Tensor | None = None, block_t: int = 64):
    """Symmetric per-token INT8 quantisation of a [B, H, T, D] tensor (inner dim contiguous)."""
    B, H, T, D = x.shape
    x8 = torch.empty(x.shape, device=x.device, dtype=torch.int8)
    scale = torch.empty((B, H, T), device=x.device, dtype=torch.float32)
    smooth = mean is not None
    mean_arg = mean if smooth else x  # dummy pointer, never read when SMOOTH=0
    grid = (triton.cdiv(T, block_t), H, B)
    _quant_per_token_kernel[grid](
        x, x8, scale, mean_arg,
        x.stride(0), x.stride(1), x.stride(2),
        x8.stride(0), x8.stride(1), x8.stride(2),
        scale.stride(0), scale.stride(1),
        mean_arg.stride(0), mean_arg.stride(1),
        T,
        SMOOTH=smooth, BLOCK_T=block_t, D=D,
    )
    return x8, scale


# --------------------------------------------------------------------------
# Routing: bool tile map -> run pairs
# --------------------------------------------------------------------------
def _row_run_pairs(row: list[bool]) -> list[tuple[int, int, int, int]]:
    """Compress one row (True = INT8) into (fp16_start, fp16_end, int8_start, int8_end) pairs."""
    pairs = []
    n = len(row)
    i = 0
    while i < n:
        fp16_start = i
        while i < n and not row[i]:
            i += 1
        int8_start = i
        while i < n and row[i]:
            i += 1
        pairs.append((fp16_start, int8_start, int8_start, i))
    return pairs


def build_run_pairs(route: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn a bool tile map [H, M, N] into ``runs`` [H, M, P, 4] int32 and ``n_pairs`` [H, M]."""
    if route.ndim != 3 or route.dtype != torch.bool:
        raise ValueError(f"route must be a bool [H, M, N] tensor, got {route.dtype} {tuple(route.shape)}")
    H, M, N = route.shape
    rows = route.cpu().tolist()
    per_row = [[_row_run_pairs(rows[h][m]) for m in range(M)] for h in range(H)]
    max_pairs = max(len(p) for hp in per_row for p in hp)
    runs = torch.zeros((H, M, max_pairs, 4), dtype=torch.int32)
    n_pairs = torch.zeros((H, M), dtype=torch.int32)
    for h in range(H):
        for m in range(M):
            pairs = per_row[h][m]
            n_pairs[h, m] = len(pairs)
            runs[h, m, : len(pairs)] = torch.tensor(pairs, dtype=torch.int32)
    return runs.contiguous(), n_pairs.contiguous()


class TileMixBidirRouting:
    """Host-side routing state for one tile map, reusable across calls and layers."""

    def __init__(self, route: torch.Tensor, block_m: int = 128, block_n: int = 64):
        self.route = route.to(torch.bool)
        self.block_m = int(block_m)
        self.block_n = int(block_n)
        self.runs, self.n_pairs = build_run_pairs(self.route)

    @property
    def int8_fraction(self) -> float:
        return self.route.float().mean().item()

    @property
    def max_pairs(self) -> int:
        return int(self.runs.shape[2])

    def to(self, device) -> "TileMixBidirRouting":
        self.route = self.route.to(device)
        self.runs = self.runs.to(device)
        self.n_pairs = self.n_pairs.to(device)
        return self


# --------------------------------------------------------------------------
# Fused attention kernel
# --------------------------------------------------------------------------
@triton.jit
def _online_softmax_update(qk, m_i, l_i, acc):
    """Fold one fp32 score tile into the (m, l, acc) state; return fp16 probabilities."""
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    p = tl.math.exp2(qk - m_new[:, None])
    alpha = tl.math.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    return p.to(tl.float16), m_new, l_i, acc


@triton.jit
def _fp16_tile(q16, m_i, l_i, acc, K, V, k_base, v_base, blk, offs_n, offs_d, stride_kt, stride_vt, T,
               EVEN_N: tl.constexpr, BLOCK_N: tl.constexpr, QK_ACC_FP32: tl.constexpr):
    key_offs = blk * BLOCK_N + offs_n
    k_ptrs = K + k_base + offs_d[:, None] + key_offs[None, :] * stride_kt
    v_ptrs = V + v_base + key_offs[:, None] * stride_vt + offs_d[None, :]
    if EVEN_N:
        k16 = tl.load(k_ptrs)
    else:
        key_valid = key_offs < T
        k16 = tl.load(k_ptrs, mask=key_valid[None, :], other=0.0)
    if QK_ACC_FP32:
        qk = tl.dot(q16, k16, out_dtype=tl.float32)
    else:
        qk = tl.dot(q16, k16, out_dtype=tl.float16).to(tl.float32)
    if not EVEN_N:
        qk = tl.where(key_valid[None, :], qk, float("-inf"))
    p, m_i, l_i, acc = _online_softmax_update(qk, m_i, l_i, acc)
    if EVEN_N:
        v16 = tl.load(v_ptrs)
    else:
        v16 = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
    acc += tl.dot(p, v16, out_dtype=tl.float16).to(tl.float32)
    return m_i, l_i, acc


@triton.jit
def _int8_tile(q8, sq, q_mu, m_i, l_i, acc, K8, SK, V, k8_base, sk_base, v_base, blk, offs_n, offs_d,
               stride_k8t, stride_vt, T, EVEN_N: tl.constexpr, BLOCK_N: tl.constexpr):
    key_offs = blk * BLOCK_N + offs_n
    k8_ptrs = K8 + k8_base + offs_d[:, None] + key_offs[None, :] * stride_k8t
    v_ptrs = V + v_base + key_offs[:, None] * stride_vt + offs_d[None, :]
    if EVEN_N:
        k8 = tl.load(k8_ptrs)
        sk = tl.load(SK + sk_base + key_offs)
    else:
        key_valid = key_offs < T
        k8 = tl.load(k8_ptrs, mask=key_valid[None, :], other=0)
        sk = tl.load(SK + sk_base + key_offs, mask=key_valid, other=0.0)
    qk = tl.dot(q8, k8, out_dtype=tl.int32).to(tl.float32)
    qk = qk * (sq[:, None] * sk[None, :]) + q_mu[:, None]
    if not EVEN_N:
        qk = tl.where(key_valid[None, :], qk, float("-inf"))
    p, m_i, l_i, acc = _online_softmax_update(qk, m_i, l_i, acc)
    if EVEN_N:
        v16 = tl.load(v_ptrs)
    else:
        v16 = tl.load(v_ptrs, mask=key_valid[:, None], other=0.0)
    acc += tl.dot(p, v16, out_dtype=tl.float16).to(tl.float32)
    return m_i, l_i, acc


def _prune_by_shared_memory(configs, named_args, **kwargs):
    """Drop pipeline depths whose K/V staging cannot fit the device's shared memory."""
    args = {**named_args, **kwargs}
    tile_bytes = args["BLOCK_N"] * args["D"] * (2 + 2 + 1)  # fp16 K, fp16 V, int8 K
    limit = _shared_memory_limit(args["Q"].device)
    kept = [cfg for cfg in configs if cfg.num_stages * tile_bytes <= limit]
    return kept or [min(configs, key=lambda cfg: cfg.num_stages)]


def _shared_memory_limit(device) -> int:
    props = torch.cuda.get_device_properties(device)
    return int(getattr(props, "shared_memory_per_block_optin", 96 * 1024))


@triton.autotune(
    configs=[
        triton.Config({}, num_stages=3, num_warps=8),
        triton.Config({}, num_stages=2, num_warps=8),
        triton.Config({}, num_stages=4, num_warps=8),
        triton.Config({}, num_stages=3, num_warps=4),
        triton.Config({}, num_stages=2, num_warps=4),
        triton.Config({}, num_stages=1, num_warps=8),
    ],
    key=["D", "EVEN_N", "SMOOTH_K", "QK_ACC_FP32", "BLOCK_M", "BLOCK_N"],
    prune_configs_by={"early_config_prune": _prune_by_shared_memory},
)
@triton.jit
def _tilemix_bidir_fwd(
    Q, K, V, Q8, K8, SQ, SK, KMEAN, RUNS, NPAIRS, OUT,
    stride_qb, stride_qh, stride_qt,
    stride_kb, stride_kh, stride_kt,
    stride_vb, stride_vh, stride_vt,
    stride_q8b, stride_q8h, stride_q8t,
    stride_k8b, stride_k8h, stride_k8t,
    stride_sqb, stride_sqh,
    stride_skb, stride_skh,
    stride_mb, stride_mh,
    stride_rh, stride_rm, stride_nh,     # RUNS / NPAIRS strides over (head, m-block)
    stride_ob, stride_oh, stride_ot,
    T, qk_scale,
    HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
    SMOOTH_K: tl.constexpr, EVEN_N: tl.constexpr, QK_ACC_FP32: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hq = tl.program_id(1)
    off_b = tl.program_id(2)
    off_hk = off_hq // (HQ // HK)

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    row_valid = offs_m < T

    # ---- query tile: fp16 (pre-scaled) and int8 (+ per-token scale) ----
    q_ptrs = Q + off_b * stride_qb + off_hq * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :]
    q32 = tl.load(q_ptrs, mask=row_valid[:, None], other=0.0).to(tl.float32)
    q16 = (q32 * qk_scale).to(tl.float16)

    q8_ptrs = Q8 + off_b * stride_q8b + off_hq * stride_q8h + offs_m[:, None] * stride_q8t + offs_d[None, :]
    q8 = tl.load(q8_ptrs, mask=row_valid[:, None], other=0)
    sq = tl.load(SQ + off_b * stride_sqb + off_hq * stride_sqh + offs_m, mask=row_valid, other=0.0) * qk_scale
    if SMOOTH_K:
        kmean = tl.load(KMEAN + off_b * stride_mb + off_hk * stride_mh + offs_d).to(tl.float32)
        q_mu = tl.sum(q32 * kmean[None, :], 1) * qk_scale
    else:
        q_mu = tl.zeros([BLOCK_M], dtype=tl.float32)

    k_base = off_b * stride_kb + off_hk * stride_kh
    v_base = off_b * stride_vb + off_hk * stride_vh
    k8_base = off_b * stride_k8b + off_hk * stride_k8h
    sk_base = off_b * stride_skb + off_hk * stride_skh
    runs_ptr = RUNS + off_hk * stride_rh + start_m * stride_rm
    n_pairs = tl.load(NPAIRS + off_hk * stride_nh + start_m)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    for pair in range(0, n_pairs):
        fp16_start = tl.load(runs_ptr + pair * 4 + 0)
        fp16_end = tl.load(runs_ptr + pair * 4 + 1)
        int8_start = tl.load(runs_ptr + pair * 4 + 2)
        int8_end = tl.load(runs_ptr + pair * 4 + 3)
        for blk in range(fp16_start, fp16_end):
            m_i, l_i, acc = _fp16_tile(q16, m_i, l_i, acc, K, V, k_base, v_base, blk, offs_n, offs_d,
                                       stride_kt, stride_vt, T, EVEN_N, BLOCK_N, QK_ACC_FP32)
        for blk in range(int8_start, int8_end):
            m_i, l_i, acc = _int8_tile(q8, sq, q_mu, m_i, l_i, acc, K8, SK, V, k8_base, sk_base, v_base, blk,
                                       offs_n, offs_d, stride_k8t, stride_vt, T, EVEN_N, BLOCK_N)

    out = acc / l_i[:, None]
    o_ptrs = OUT + off_b * stride_ob + off_hq * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :]
    tl.store(o_ptrs, out.to(OUT.type.element_ty), mask=row_valid[:, None])


# --------------------------------------------------------------------------
# Host launcher
# --------------------------------------------------------------------------
_SUPPORTED_D = (32, 64, 128)


def _as_bhsd(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError(f"{name} must be [B, H, T, D], got {tuple(x.shape)}")
    return x if x.stride(-1) == 1 else x.contiguous()


@torch.no_grad()
def tilemix_bidirectional_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    routing: TileMixBidirRouting | torch.Tensor,
    *,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    qk_fp32_accumulate: bool = False,
) -> torch.Tensor:
    """Non-causal mixed-precision attention over BHSD tensors (GQA-aware).

    ``routing`` is a :class:`TileMixBidirRouting` or a bool tile map
    ``[HK or 1, ceil(T/BLOCK_M), ceil(T/BLOCK_N)]`` with True = INT8.
    ``qk_fp32_accumulate`` accumulates FP16-path scores in fp32 (slower
    tensor-core path, tighter error for very sharp attention).
    Returns ``[B, HQ, T, D]`` in the input dtype.
    """
    q, k, v = _as_bhsd(q, "q"), _as_bhsd(k, "k"), _as_bhsd(v, "v")
    B, HQ, T, D = q.shape
    _, HK, TK, _ = k.shape
    if TK != T or v.shape != k.shape:
        raise ValueError("bidirectional self-attention needs equal q/k/v lengths")
    if HQ % HK != 0:
        raise ValueError(f"HQ={HQ} must be a multiple of HK={HK}")
    if D not in _SUPPORTED_D:
        raise ValueError(f"head_dim {D} not in {_SUPPORTED_D}")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("q/k/v must share dtype float16 or bfloat16")
    if not isinstance(routing, TileMixBidirRouting):
        routing = TileMixBidirRouting(routing)
    routing.to(q.device)
    block_m, block_n = routing.block_m, routing.block_n
    M, N = triton.cdiv(T, block_m), triton.cdiv(T, block_n)
    if tuple(routing.route.shape[1:]) != (M, N) or routing.route.shape[0] not in (1, HK):
        raise ValueError(f"routing map {tuple(routing.route.shape)} does not match HK={HK}, M={M}, N={N}")
    if sm_scale is None:
        sm_scale = D ** -0.5

    kmean = k.float().mean(dim=2) if smooth_k else None
    q8, sq = quantize_per_token(q)
    k8, sk = quantize_per_token(k, kmean)
    k16 = k if k.dtype == torch.float16 else k.to(torch.float16)
    v16 = v if v.dtype == torch.float16 else v.to(torch.float16)
    out = torch.empty_like(q)

    runs, n_pairs = routing.runs, routing.n_pairs
    shared_heads = runs.shape[0] != HK
    stride_rh = 0 if shared_heads else runs.stride(0)
    stride_nh = 0 if shared_heads else n_pairs.stride(0)
    kmean_arg = kmean if smooth_k else q  # dummy pointer when SMOOTH_K=0
    _tilemix_bidir_fwd[(M, HQ, B)](
        q, k16, v16, q8, k8, sq, sk, kmean_arg, runs, n_pairs, out,
        q.stride(0), q.stride(1), q.stride(2),
        k16.stride(0), k16.stride(1), k16.stride(2),
        v16.stride(0), v16.stride(1), v16.stride(2),
        q8.stride(0), q8.stride(1), q8.stride(2),
        k8.stride(0), k8.stride(1), k8.stride(2),
        sq.stride(0), sq.stride(1),
        sk.stride(0), sk.stride(1),
        kmean_arg.stride(0), kmean_arg.stride(1),
        stride_rh, runs.stride(1), stride_nh,
        out.stride(0), out.stride(1), out.stride(2),
        T, sm_scale * LOG2E,
        HQ=HQ, HK=HK, D=D,
        SMOOTH_K=smooth_k, EVEN_N=(T % block_n == 0), QK_ACC_FP32=qk_fp32_accumulate,
        BLOCK_M=block_m, BLOCK_N=block_n,
    )
    return out
