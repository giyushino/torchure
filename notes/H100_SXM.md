# H100 SXM scaling: DDP, FSDP and HSDP

Throughput from `git show 00cebb1:README.md`, with [causal MFU](../README.md#performance)
recalculated from the rounded global rates at 989 TFLOP/s per GPU. Each
cell shows tok/s / MFU. Sequence length 4096, no gradient accumulation;
microbatch is per GPU, so changing it or GPU count changes global batch.
HSDP shards within each eight-GPU node and replicates across nodes.

## Qwen3 0.6B (4.854 GFLOP/token)

| layout | micro 4 | micro 8 | micro 12 |
|---|---|---|---|
| DDP, 8 GPUs | 483k / 29.6% | 509k / 31.2% | - |
| FSDP, 8 GPUs | 483k / 29.6% | 513k / 31.5% | 528k / 32.4% |
| DDP, 16 GPUs | 928k / 28.5% | 989k / 30.3% | - |
| FSDP, 16 GPUs | 782k / 24.0% | 990k / 30.4% | 1.06M / 32.5% |
| HSDP, 16 GPUs | 753k / 23.1% | 902k / 27.7% | 974k / 29.9% |

## Qwen3 4B (27.760 GFLOP/token)

| layout | micro 1 | micro 2 | micro 3 | micro 4 |
|---|---|---|---|---|
| DDP, 8 GPUs | 84k / 29.5% | - | - | - |
| FSDP, 8 GPUs | 97k / 34.0% | 112k / 39.3% | 119k / 41.8% | OOM |
| DDP, 16 GPUs | 120k / 21.1% | - | - | - |
| FSDP, 16 GPUs | 105k / 18.4% | 160k / 28.1% | 202k / 35.4% | 217k / 38.1% |
| HSDP, 16 GPUs | 100k / 17.5% | 148k / 26.0% | 179k / 31.4% | OOM |
