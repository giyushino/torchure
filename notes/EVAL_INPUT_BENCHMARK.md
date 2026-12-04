# Eval and packed-text staging A/B

Same weights, inputs and precision for both paths; two warmup pairs,
then alternating timed pairs (medians). The baseline uses the training
fused CE forward under `no_grad`, as eval previously did. The new path
only computes loss, still chunked. The benchmark checks loss parity first.

AMD EPYC 9654, eight pinned cores, CPU fp32, PyTorch 2.14.1, nine pairs:

| Scope | Before | After | Speedup |
|---|---:|---:|---:|
| Fused CE head | 106.41 ms | 47.51 ms | 2.24x |
| Qwen forward + CE | 122.11 ms | 61.64 ms | 1.98x |
| Host text packing (4 x 4096) | 15.1 us | 10.0 us | 1.51x |

Eval uses 6 layers, B=2, S=256, D=256, vocab=32768, chunk=128. Packing
includes stacking int32 rows into an int64 tensor, not reading/tokenizing
data. Packed labels now alias inputs: 128 KiB instead of 256 KiB per H2D
transfer at this shape. Captions still transfer distinct labels.

Shared H100 NVL, bf16 autocast, same small model, 41 pairs, 1 GiB
allocator cap. Other processes were using the GPU, so these are not
dedicated-node or production-shape numbers:

| Scope | Before | After | Paired speedup IQR |
|---|---:|---:|---:|
| Fused CE head | 3.063 ms | 2.465 ms | 1.239x - 1.256x |
| Qwen forward + CE | 6.462 ms | 5.888 ms | 1.094x - 1.101x |
| Host pack + H2D (4 x 4096) | 35.2 us | 21.3 us | 1.633x - 1.664x |
| Prefetched training step (2 x 256) | 11.977 ms | 11.971 ms | 0.994x - 1.028x |

Peak additional GPU memory during forward + CE fell from 73.1 to 24.8 MiB.
The training measurement uses the side-stream prefetcher, forward, backward,
clipping and AdamW; only the staging of packed labels changes. There is
no measurable step-time improvement. A first 21-pair run gave the same
8.9% lower evaluation time, but 2.2% *higher* training time. Don't
translate the isolated copy savings into estimated training tok/s.

```
taskset -c 16-23 uv run tests/bench_eval_input.py --device cpu
CUDA_VISIBLE_DEVICES=0 uv run tests/bench_eval_input.py --device cuda --small --trials 41 --train-step
CUDA_VISIBLE_DEVICES=0 uv run tests/bench_eval_input.py --device cuda
```

Omit `--small` for the 28-layer 0.6B CUDA shape; that run was not measured.
CUDA timings use synchronized wall time, not just CPU kernel launch time.
