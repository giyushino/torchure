# SFT on 2x H100 NVL: Qwen3-0.6B-Base on Dolci, DDP and FSDP

2026-12-27, on `9aa6e9e` plus the two configs below. torch 2.14.1+cu132, GPUs
2 and 3 of the dev box; GPUs 0 and 1 were running someone else's job
throughout. First SFT run and first HF initialization on a GPU on record.

## Setup

`configs/experiments/qwen3_base_sft_dolci_{ddp,fsdp}_2xh100.json`:
`Qwen/Qwen3-0.6B-Base@da87bfb`, `allenai/Dolci-Instruct-SFT` streamed from the
hub, the tokenizer's chat template, whole conversations, `doc_mask`. global
batch 32 (micro 8, 2 accumulated per rank), seq 4096, AdamW lr 5e-5, 400 steps
(52M tokens). held-out loss is 16 microbatches per rank from shards 3 and 13.

200 rank-0 batches: 0.36% padding, 58% of tokens supervised, 6.4
conversations per row. so tok/s is close to real-token tok/s.

## Loss

"0" is a 10-step run at lr <= 1e-12, i.e. the base model.

| step | DDP held-out | FSDP held-out |
|---|---|---|
| 0 | 1.4239 | (same weights) |
| 50 | 1.2269 | 1.2267 |
| 100 | 1.1681 | 1.1680 |
| 200 | 1.1565 | 1.1561 |
| 300 | 1.1250 | 1.1250 |
| 400 | **1.1106** | **1.1107** |

train loss is noisy (0.66 to 1.22 between 10-step windows after step 40);
DDP and FSDP show the same noise, so it is the data. judge by held-out loss.

four greedy prompts, before and after: the base model echoes the prompt; the
step-400 DDP checkpoint answers in the chat format (three of the four ended
their turn, the fourth hit the 200-token limit). it also says the capital of
Australia is Sydney. no downstream benchmark was run (ROADMAP_2027 A6 is still
open).

## Throughput

`tests/bench_train.py`, interleaved, 3 repeats, 40 steps, 20 warmup, eval off,
`data.workers: 4`:

| engine | tok/s (median) | repeats | peak GiB (rank 0) |
|---|---|---|---|
| DDP | 153,853 | 154,073 / 153,853 / 153,701 | 52.4 |
| FSDP | 149,084 | 149,016 / 149,139 / 149,084 | 46.1 |

FSDP/DDP: 0.969 (median of pairs); largest logged loss difference 0.0002.

no MFU: with `doc_mask` the attended pairs depend on the data.

## Chat rendering on loader threads stalls training

the 400-step runs used `data.workers: 0`, the default at the time. about 40% of their
10-step windows were slow, the same steps in both runs. DDP's median window
was 149.6k tok/s, but its mean after step 20 was 134.8k (FSDP: 144.3k and
130.0k).

- per-step trace: isolated steps at 39k and 47k tok/s among steps at 150k+.
- the time is in `forward_backward`; loader wait stays near 0.
- `TORCH_LOGS=recompiles` logged none.
- `data.workers: 4` removes the stall. interleaved A/B, 3 repeats, DDP, steps
  21-40: 123.2k -> 153.7k tok/s, logged losses identical.

the likely mechanism is the gil: jinja rendering and row packing are python,
unlike plain-text tokenizing. that was not profiled; the A/B only shows that
moving the work out of the process fixes it. the +25% is for a window holding
one stall; against the 400-step mean expect about +14%.

12/28: `data.workers: null` now means 4 processes for conversation sources
(`CHAT_WORKERS`, dataloader/mixture.py), so the configs no longer set it.

## Open

- the 400-step runs were not repeated with workers on.
