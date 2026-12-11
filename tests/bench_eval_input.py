"""Paired eval and packed-text staging benchmarks. Not run in CI.

    taskset -c 16-23 uv run tests/bench_eval_input.py --device cpu
    CUDA_VISIBLE_DEVICES=0 uv run tests/bench_eval_input.py --device cuda

Times warmed, alternating old/new implementations; CUDA timings include
synchronization. No downloads, model initialization or compilation in timings.
"""

import argparse
import statistics
import time

import numpy as np
import torch

from torchure.dataloader.prefetcher import CUDAPrefetcher, move_batch
from torchure.loss.fused_linear_ce import _FusedLinearCE, fused_linear_cross_entropy
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.objectives.autoregressive import ARObjective


def measure(name, old, new, cuda, trials, inner=1):
    def sync():
        if cuda:
            torch.cuda.synchronize()

    times = [[], []]
    peaks = [[], []]
    for i in range(trials + 2):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            fn = (old, new)[j]
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for _ in range(inner):
                fn()
            sync()
            if i >= 2:
                times[j].append((time.perf_counter() - start) * 1000 / inner)
                if cuda:
                    peaks[j].append((torch.cuda.max_memory_allocated() - before) / 2**20)
    a, b = map(statistics.median, times)
    print(f"{name}: {a:.4f} -> {b:.4f} ms ({a/b:.2f}x, {100*(1-b/a):.1f}% less time)")
    if trials >= 4:
        speedups = [x / y for x, y in zip(*times, strict=True)]
        q1, _, q3 = statistics.quantiles(speedups, method="inclusive")
        print(f"  paired speedup IQR: {q1:.3f}x - {q3:.3f}x")
    if cuda:
        print(f"  additional peak allocated: {max(peaks[0]):.1f} -> {max(peaks[1]):.1f} MiB")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--trials", type=int, default=9)
    parser.add_argument("--small", action="store_true", help="use the CPU-sized model on CUDA")
    parser.add_argument("--train-step", action="store_true", help="also time prefetched training steps")
    args = parser.parse_args()
    device = args.device
    cuda = device == "cuda"
    if cuda and args.small:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 2**30 / total))
    torch.set_num_threads(8)
    torch.manual_seed(42)
    # CUDA: the actual dense 0.6B shape. CPU: a smaller fp32 Qwen so this
    # remains usable on a workstation. Neither includes training backward.
    depth, d, heads, kv, hd, vocab, seq, chunk = (
        (28, 1024, 16, 8, 128, 151936, 4096, 1024) if cuda and not args.small else
        (6, 256, 4, 2, 64, 32768, 256, 128)
    )
    model = Qwen3(num_layers=depth, emb_dim=d, num_heads=heads, num_kv_heads=kv,
                  head_dim=hd, vocab_size=vocab).to(device).eval()
    model.init_weights()
    ids = torch.randint(vocab, (2, seq), device=device)
    labels = torch.full_like(ids, -100)
    labels[:, :-1] = ids[:, 1:]
    w = model.lm_head.weight

    def old(h):
        # The previous no_grad path ran the training autograd.Function forward.
        return _FusedLinearCE.apply(
            h.flatten(0, 1), w, labels.flatten(), -100, chunk, None, None, None
        )

    def new(h):
        return fused_linear_cross_entropy(h, w, labels, chunk_size=chunk)

    print(f"{device}: B=2 S={seq} D={d} V={vocab} L={depth} chunk={chunk}, {args.trials} pairs")
    with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda, cache_enabled=False):
        def forward():
            return model(ids, return_final_hidden=True)

        h = forward()
        torch.testing.assert_close(old(h), new(h), atol=1e-4, rtol=1e-5)
        measure("eval head", lambda: old(h), lambda: new(h), cuda, args.trials)
        measure("model + eval head", lambda: old(forward()), lambda: new(forward()), cuda, args.trials)

    rows = np.random.default_rng(42).integers(vocab, size=(4, 4096), dtype=np.int32)

    def stage(shared):
        ids = torch.empty(rows.shape, dtype=torch.long, pin_memory=cuda)
        np.stack(rows, out=ids.numpy(), casting="unsafe")
        if shared:
            return move_batch({"input_ids": ids, "labels": ids}, device, True)
        labels = torch.empty_like(ids, pin_memory=cuda)
        labels.copy_(ids)
        return {"input_ids": ids.to(device, non_blocking=True),
                "labels": labels.to(device, non_blocking=True)}

    label = "pack + H2D" if cuda else "host packing only"
    measure(label, lambda: stage(False), lambda: stage(True), cuda, args.trials, inner=100)

    if args.train_step:
        def batches(shared):
            while True:
                batch_ids = torch.empty(host_ids.shape, dtype=torch.long, pin_memory=cuda)
                np.stack(host_ids, out=batch_ids.numpy(), casting="unsafe")
                targets = batch_ids if shared else torch.empty_like(batch_ids, pin_memory=cuda).copy_(batch_ids)
                yield {"input_ids": batch_ids, "labels": targets}

        host_ids = ids.cpu().numpy().astype(np.int32)
        old_stream, new_stream = [CUDAPrefetcher(batches(s), torch.device(device)) for s in (False, True)]
        objective = ARObjective(ce_chunk_size=chunk)
        # Exercise the optimizer kernels but hold weights fixed across A/B pairs.
        optim = torch.optim.AdamW(model.parameters(), lr=0.0, fused=cuda)
        model.train()

        @torch.enable_grad()
        def train(stream):
            batch = next(stream)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cuda):
                loss = objective.compute_loss(model, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()

        measure("prefetched training step", lambda: train(old_stream), lambda: train(new_stream),
                cuda, args.trials, inner=3)


if __name__ == "__main__":
    main()
