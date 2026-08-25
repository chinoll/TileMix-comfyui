"""Benchmark bidirectional TileMix against dense attention baselines.

Sweeps sequence length (including odd lengths and lengths just above/below
tile boundaries), head_dim, head configuration, batch size, and routing
policy.  Every variant is timed with ``triton.testing.do_bench`` and checked
against an fp32 SDPA reference.

Baselines (each used when importable on the machine):
  sdpa        torch SDPA on the GQA-expanded heads -- ComfyUI's default
              ``attention_pytorch`` backend
  krea_stock  ``repeat_interleave`` + SDPA -- exactly what Krea 2's block does
  sage1       SageAttention 1.x (Triton INT8 QK)          [pip: sageattention==1.0.6]
  sage3       SageAttention 3 (Blackwell FP4)             [pip: sageattn3]
  sol         Sol-Attn CuTe sparse backend, tau=1.0       [Sol-Engine; or ComfyUI-sol-attn on PYTHONPATH]

Example:
    python benchmarks/bench_bidirectional.py --seq-lens 4096,4097,4608 --heads 48:12 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from tqdm import tqdm
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tilemix import TileMixBidirRouting, make_krea2_tile_map, tilemix_bidirectional_attention  # noqa: E402

DEFAULT_SEQ_LENS = "1024,2048,2051,3072,3333,4095,4096,4097,4608,4609,6144,8191,8192,8193,12288,16383,16384,16385,16896"


@dataclass
class Row:
    method: str
    seq_len: int
    batch: int
    heads: str
    head_dim: int
    dtype: str
    int8_fraction: float
    ms: float
    speedup_vs_sdpa: float
    rel_l2: float
    max_abs: float


def _parse_list(text: str, cast=int):
    return [cast(x) for x in text.split(",") if x]


def _optional_baselines(wanted: set[str]):
    baselines = {}
    if "sage1" in wanted:
        try:
            from sageattention import sageattn

            baselines["sage1"] = lambda q, k, v: sageattn(q, k, v, tensor_layout="HND", is_causal=False)
        except Exception as error:  # noqa: BLE001
            print(f"[skip] sage1: {error}")
    if "sage3" in wanted:
        try:
            from sageattn3.api import sageattn3_blackwell

            baselines["sage3"] = lambda q, k, v: sageattn3_blackwell(q, k, v, is_causal=False)
        except Exception as error:  # noqa: BLE001
            print(f"[skip] sage3: {error}")
    if "sol" in wanted:
        try:
            try:  # ComfyUI-sol-attn's wrapper carries the TVM-FFI stream-launch compatibility shim
                from sol_kernel.cute import sol_attn
            except ImportError:
                from sol_attn import sol_attn

            def _sol(q, k, v, text_tokens):
                out = sol_attn(
                    q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(),
                    tau=1.0, thresh_type="exact", sink_start=0, sink_tokens=text_tokens,
                )
                return out.transpose(1, 2)

            baselines["sol"] = _sol
        except Exception as error:  # noqa: BLE001
            print(f"[skip] sol: {error}")
    return baselines


def _reference(q, k, v, heads_per_chunk=2):
    """fp32 PyTorch SDPA, evaluated a few heads at a time so 16k-token cases fit in memory."""
    rep = q.shape[1] // k.shape[1]
    kf, vf = k.float().repeat_interleave(rep, 1), v.float().repeat_interleave(rep, 1)
    outs = [
        F.scaled_dot_product_attention(q[:, h : h + heads_per_chunk].float(), kf[:, h : h + heads_per_chunk], vf[:, h : h + heads_per_chunk])
        for h in range(0, q.shape[1], heads_per_chunk)
    ]
    return torch.cat(outs, dim=1)


def _errors(out, ref):
    diff = out.float() - ref.float()
    return diff.norm().div(ref.float().norm()).item(), diff.abs().max().item()


def run(args):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    wanted = set(_parse_list(args.baselines, str))
    optional = _optional_baselines(wanted)
    patterns = []
    for spec in _parse_list(args.patterns, str):
        name, _, pct = spec.partition(":")
        patterns.append((name, float(pct) if pct else None))
    grid = [
        (T, B, heads, D)
        for D in _parse_list(args.head_dims)
        for heads in _parse_list(args.heads, str)
        for B in _parse_list(args.batch_sizes)
        for T in _parse_list(args.seq_lens)
    ]
    rows: list[Row] = []
    for T, B, heads, D in tqdm(grid, desc="configs"):
        HQ, HK = (int(x) for x in heads.split(":"))
        text_tokens = min(args.text_tokens, T // 2)
        torch.manual_seed(0)
        q = torch.randn(B, HQ, T, D, device="cuda", dtype=dtype) * args.qk_std
        k = torch.randn(B, HK, T, D, device="cuda", dtype=dtype) * args.qk_std
        v = torch.randn(B, HK, T, D, device="cuda", dtype=dtype) * args.v_std
        ref = _reference(q, k, v)
        rep = HQ // HK
        k_rep, v_rep = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)

        def _time(fn):
            return do_bench(fn, warmup=args.warmup, rep=args.rep)

        def _record(method, fn, frac):
            out = fn()
            rel, max_abs = _errors(out, ref)
            ms = _time(fn)
            rows.append(Row(method, T, B, heads, D, args.dtype, frac, ms, 0.0, rel, max_abs))
            return ms

        sdpa_ms = _record("sdpa", lambda: F.scaled_dot_product_attention(q, k_rep, v_rep), 0.0)
        if rep > 1:
            _record("krea_stock", lambda: F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)), 0.0)
        for name, fn in optional.items():
            try:
                if name == "sol":
                    _record(name, lambda: fn(q, k_rep, v_rep, text_tokens), float("nan"))
                else:
                    _record(name, lambda: fn(q, k_rep, v_rep), 1.0)
            except Exception as error:  # noqa: BLE001
                print(f"[skip] {name} at T={T} B={B} {heads} D={D}: {type(error).__name__}: {str(error)[:80]}")
        for name, pct in patterns:
            route = make_krea2_tile_map(T, text_tokens, args.block_m, args.block_n, name, pct, num_head=HK)
            routing = TileMixBidirRouting(route, args.block_m, args.block_n)
            label = f"tilemix_{name}" + (f"@{pct:.2f}" if pct is not None else "")
            for acc32 in ((False, True) if args.qk_fp32_variants else (False,)):
                _record(
                    label + ("/qk32" if acc32 else ""),
                    lambda: tilemix_bidirectional_attention(q, k, v, routing, smooth_k=args.smooth_k, qk_fp32_accumulate=acc32),
                    routing.int8_fraction,
                )
        for row in rows:
            if row.seq_len == T and row.batch == B and row.heads == heads and row.head_dim == D:
                row.speedup_vs_sdpa = sdpa_ms / row.ms
        del q, k, v, k_rep, v_rep, ref
        torch.cuda.empty_cache()
    return rows


def print_table(rows: list[Row]):
    header = f"{'method':22s} {'T':>6s} {'B':>2s} {'heads':>6s} {'D':>4s} {'int8':>5s} {'ms':>9s} {'vs sdpa':>8s} {'rel_l2':>9s} {'max_abs':>9s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r.method:22s} {r.seq_len:6d} {r.batch:2d} {r.heads:>6s} {r.head_dim:4d} {r.int8_fraction:5.2f} "
            f"{r.ms:9.3f} {r.speedup_vs_sdpa:7.2f}x {r.rel_l2:9.2e} {r.max_abs:9.2e}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seq-lens", default=DEFAULT_SEQ_LENS)
    parser.add_argument("--head-dims", default="128,64")
    parser.add_argument("--heads", default="48:12,24:24,32:8", help="comma list of HQ:HK")
    parser.add_argument("--batch-sizes", default="1,2")
    parser.add_argument("--dtype", default="bf16", choices=("bf16", "fp16"))
    parser.add_argument("--patterns", default="zero,one,band:0.5,band:0.75", help="comma list of pattern[:int8_fraction]")
    parser.add_argument("--baselines", default="sage1,sage3,sol", help="optional baselines to try")
    parser.add_argument("--text-tokens", type=int, default=512, help="exact prefix length (Krea 2 text tokens)")
    parser.add_argument("--block-m", type=int, default=128)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--no-smooth-k", dest="smooth_k", action="store_false")
    parser.add_argument("--qk-fp32-variants", action="store_true", help="also time the fp32-accumulate FP16 path")
    parser.add_argument("--qk-std", type=float, default=2.0, help="q/k std; score std = qk_std**2 (2.0 -> sharp softmax)")
    parser.add_argument("--v-std", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rep", type=int, default=30)
    parser.add_argument("--json", default=None, help="write results to this JSON file")
    args = parser.parse_args()
    print(f"device: {torch.cuda.get_device_name()}  torch {torch.__version__}")
    rows = run(args)
    print_table(rows)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump([asdict(r) for r in rows], fh, indent=1)
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
