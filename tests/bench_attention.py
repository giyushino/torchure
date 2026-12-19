"""
attention kernel benchmark and parity for the dense causal path (cuda only,
not in ci). forward + backward of one attention call at a training shape,
for every way the models could run it:

    sdpa            F.scaled_dot_product_attention(is_causal, enable_gqa), as qwen3 calls it
    sdpa_nocudnn    the same with the cudnn backend off (flash)
    sdpa_expand     k / v heads repeated to the q head count (no gqa)
    sdpa_contig     q / k / v made contiguous after the head transpose
    flex_causal     compiled FlexAttention under a causal BlockMask
    flex_doc        the same under layers.doc_mask's BlockMask (needs --data)
    flex_nomask     compiled FlexAttention with no mask (bidirectional: a floor, not parity)

    CUDA_VISIBLE_DEVICES=2 uv run tests/bench_attention.py                # time + parity
    CUDA_VISIBLE_DEVICES=2 uv run tests/bench_attention.py --data data/smoke_climbmix

timing is interleaved: every round runs each variant once, the median over
rounds is reported. parity is against fp32 math attention (softmax of a
masked score matrix): tight in fp32 on a small shape, loose in bf16 at the
real one. --data also reports how much of the causal triangle document
masking leaves, by token pairs and by 128 x 128 flex blocks.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

from torchure.models.layers import FLEX_BLOCK, _flex_attention, doc_mask

DEVICE = "cuda"


def causal_mask_mod(b, h, q, kv):
    return q >= kv


def reference(Q, K, V, keep):
    """fp32 math attention; keep: (B or 1, 1, S, S) bool."""
    Q, K, V = Q.float(), K.float(), V.float()
    rep = Q.size(1) // K.size(1)
    K, V = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)
    scores = Q @ K.transpose(-1, -2) / Q.size(-1) ** 0.5
    return scores.masked_fill(~keep, float("-inf")).softmax(dim=-1) @ V


def variants(S, doc_block_mask=None):
    causal = create_block_mask(causal_mask_mod, None, None, S, S, device=DEVICE)

    def sdpa(Q, K, V):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=True, enable_gqa=True)

    def sdpa_nocudnn(Q, K, V):
        with torch.backends.cuda.sdp_kernel(enable_cudnn=False):
            return sdpa(Q, K, V)

    def sdpa_expand(Q, K, V):
        rep = Q.size(1) // K.size(1)
        return F.scaled_dot_product_attention(
            Q, K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1), is_causal=True
        )

    def sdpa_contig(Q, K, V):
        return sdpa(Q.contiguous(), K.contiguous(), V.contiguous())

    def flex_causal(Q, K, V):
        return _flex_attention(Q, K, V, block_mask=causal, enable_gqa=True)

    def flex_nomask(Q, K, V):
        return _flex_attention(Q, K, V, enable_gqa=True)

    out = {"sdpa": sdpa, "sdpa_nocudnn": sdpa_nocudnn, "sdpa_expand": sdpa_expand,
           "sdpa_contig": sdpa_contig, "flex_causal": flex_causal, "flex_nomask": flex_nomask}
    if doc_block_mask is not None:
        out["flex_doc"] = lambda Q, K, V: _flex_attention(
            Q, K, V, block_mask=doc_block_mask, enable_gqa=True
        )
    return out


def make_inputs(B, H, HKV, S, D, dtype, seed=0):
    """q / k / v as the model has them: (B, S, heads, D) transposed, so not contiguous."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def one(heads):
        x = torch.randn(B, S, heads, D, device=DEVICE, generator=gen).to(dtype)
        return x.transpose(1, 2).requires_grad_(True)

    return one(H), one(HKV), one(HKV)


def grads(fn, Q, K, V, cotangent):
    out = fn(Q, K, V)
    return out, torch.autograd.grad(out, (Q, K, V), cotangent)


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def parity(B, H, HKV, S, D, dtype, tol, names=None):
    Q, K, V = make_inputs(B, H, HKV, S, D, dtype)
    cot = torch.randn(B, H, S, D, device=DEVICE).to(dtype)
    keep = torch.ones(S, S, dtype=torch.bool, device=DEVICE).tril()[None, None]
    ref, ref_grads = grads(lambda q, k, v: reference(q, k, v, keep).to(dtype), Q, K, V, cot)
    report = {}
    for name, fn in variants(S).items():
        if name == "flex_nomask" or (names and name not in names):
            continue
        out, got = grads(fn, Q, K, V, cot)
        errs = [rel(out, ref), *(rel(g, r) for g, r in zip(got, ref_grads, strict=True))]
        report[name] = [float(f"{e:.3g}") for e in errs]
        assert max(errs) < tol, f"{name}: rel err (out, dQ, dK, dV) {errs} over {tol}"
    return report


def bench(B, H, HKV, S, D, rounds, doc_block_mask=None, names=None):
    Q, K, V = make_inputs(B, H, HKV, S, D, torch.bfloat16)
    cot = torch.randn(B, H, S, D, device=DEVICE).to(torch.bfloat16)
    fns = {n: f for n, f in variants(S, doc_block_mask).items() if not names or n in names}
    times = {name: {"fwd": [], "bwd": []} for name in fns}
    for i in range(rounds + 2):
        for name, fn in fns.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(Q, K, V)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            torch.autograd.grad(out, (Q, K, V), cot)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if i >= 2:  # compile and allocator warmup
                times[name]["fwd"].append((t1 - t0) * 1e3)
                times[name]["bwd"].append((t2 - t1) * 1e3)
    return {
        name: {"fwd_ms": round(statistics.median(t["fwd"]), 3),
               "bwd_ms": round(statistics.median(t["bwd"]), 3),
               "bwd_min_max": [round(min(t["bwd"]), 3), round(max(t["bwd"]), 3)]}
        for name, t in times.items()
    }


def local_rows(path, B, S, rows=256):
    """the first `rows` packed rows of a local token shard directory."""
    index = json.loads((Path(path) / "index.json").read_text())
    shard = sorted(Path(path).glob("*.bin"))[0]
    dtype = np.dtype(index.get("dtype", "uint32")) if isinstance(index, dict) else np.uint32
    tokens = np.fromfile(shard, dtype=dtype, count=rows * S)
    return torch.from_numpy(tokens.astype(np.int64)).view(-1, S), index


def doc_stats(ids, eos):
    """what share of the causal triangle document masking keeps, by pairs and by flex blocks."""
    B, S = ids.shape
    starts = torch.ones_like(ids, dtype=torch.bool)
    starts[:, 1:] = ids[:, :-1] == eos
    pos = torch.arange(S).expand(B, S) - torch.where(starts, torch.arange(S).expand(B, S), 0).cummax(1).values
    pairs = (pos + 1).sum().item()                      # each token sees pos + 1 keys
    _, masks = doc_mask(ids.to(DEVICE), eos)
    mask = masks[None]
    partial, full = mask.kv_num_blocks.sum().item(), mask.full_kv_num_blocks.sum().item()
    blocks = -(-S // FLEX_BLOCK)
    causal_blocks = B * blocks * (blocks + 1) // 2
    lengths = torch.diff(torch.nonzero(starts.flatten()).flatten()).float()
    return {
        "rows": B, "docs_per_row": round(starts.sum().item() / B, 2),
        "median_doc_len": lengths.median().item(), "mean_doc_len": round(lengths.mean().item(), 1),
        "pair_share_of_causal": round(pairs / (B * S * (S + 1) / 2), 4),
        "block_share_of_causal": round((partial + full) / causal_blocks, 4),
        "full_block_share_of_kept": round(full / (partial + full), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--data", help="local token shard directory, for flex_doc and doc stats")
    parser.add_argument("--eos", type=int, default=151643, help="<|endoftext|> in the qwen3 vocab")
    parser.add_argument("--only", nargs="+", help="variant names to time")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    assert torch.cuda.is_available(), "needs cuda"
    report = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0), "args": {k: str(v) for k, v in vars(args).items()}}

    report["parity_fp32_small"] = parity(2, 4, 2, 256, 32, torch.float32, 1e-4)
    print("parity fp32 (2, 4/2 heads, 256, 32), rel err [out, dQ, dK, dV]:")
    print(json.dumps(report["parity_fp32_small"], indent=1))
    report["parity_bf16_real"] = parity(1, args.heads, args.kv_heads, args.seq, args.head_dim,
                                        torch.bfloat16, 3e-2)
    print("parity bf16 at the real shape, batch 1:")
    print(json.dumps(report["parity_bf16_real"], indent=1))

    block_mask = None
    if args.data:
        ids, _ = local_rows(args.data, args.batch, args.seq)
        report["doc_stats"] = doc_stats(ids, args.eos)
        print("document masking on", args.data, json.dumps(report["doc_stats"], indent=1))
        _, masks = doc_mask(ids[:args.batch].to(DEVICE), args.eos)
        block_mask = masks[None]
        report["doc_stats_bench_batch"] = doc_stats(ids[:args.batch], args.eos)

    report["bench"] = bench(args.batch, args.heads, args.kv_heads, args.seq, args.head_dim,
                            args.rounds, block_mask, args.only)
    base = report["bench"].get("sdpa")
    print(f"\nfwd / bwd ms, median of {args.rounds} interleaved rounds "
          f"(B={args.batch}, H={args.heads}/{args.kv_heads}, S={args.seq}, D={args.head_dim}, bf16)")
    for name, t in report["bench"].items():
        total = t["fwd_ms"] + t["bwd_ms"]
        ratio = f"  {total / (base['fwd_ms'] + base['bwd_ms']):.3f}x sdpa" if base else ""
        print(f"  {name:13s} fwd {t['fwd_ms']:8.2f}  bwd {t['bwd_ms']:8.2f}  total {total:8.2f}{ratio}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
