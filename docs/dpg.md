# Dataset Policy Gradients (DPG)

`torchure/dpg/` implements Dataset Policy Gradients (*Synthetic Data for any
Differentiable Target*, Thrush et al.) in a single PyTorch / `torchrun`
process on top of `torchure`—without Ray, `verl`, XML-RPC, JAX, or a second
Python environment.

## How it works

Each outer GRPO step runs in one process group:

1. **Rollout generation (`grpo.py`):** Each DP rank takes its share of prompts,
   generates `group_size` completions with `torchure`'s KV-cached decoder
   (`inference/kv_cache.py`), and all-gathers the tokenized synthetic sequences.
2. **Inner metagradients (`metagrad.py`, `optim.py`):** Starting from a fixed
   copy of the target model's parameters $\theta_0$ (kept in fp32) and a fresh
   functional AdamW or SGD state, the engine runs $M$ inner optimizer steps on
   the synthetic sequences, evaluates the differentiable target metric
   $J(\theta_M)$ (higher = better), and differentiates backward to get
   per-example data-weight metagradients $r_i = \partial J(\theta_M) / \partial w_i$:
   - Optimizer steps are pure out-of-place tensor ops (`optim.py`, matching
     `optax.adamw` including `eps_root` so zero-gradient embedding rows have
     finite derivatives).
   - Per-example metagradients use forward-mode `torch.func.jvp` along the
     optimizer cotangent $v_t = \partial J / \partial \bar{g}_t$, avoiding
     materialized per-example gradients.
   - When $M = 1$ (e.g. 1,024 synthetic examples in one global inner batch),
     both inner-step state checkpointing and second-order HVPs are skipped.
   - When $M > 1$, inner states $(\theta_t, s_t)$ are saved to pinned CPU RAM
     (or GPU / disk via `inner.store`) and HVPs are accumulated per microbatch
     (reverse-over-forward `grad(jvp)` when activation checkpointing is off;
     `torch.autograd.grad(..., create_graph=True)` when on).
   - Attention runs under `SDPBackend.MATH` and loss uses `F.cross_entropy`
     because Flash/cuDNN SDPA and Triton fused CE do not support JVP or double
     backward.
3. **Policy update (`grpo.py`):** Group-normalized advantages (or batch-normalized
   with `groupless_advantage: true` for the naive baseline) drive a clipped
   GRPO update on the generator wrapped in `torchure`'s DDP.

## Quick start

```bash
# single GPU
uv run torchure dpg --config dpg_configs/dpg_qwen3_sixseven.json

# multi-GPU (explicit DP over both rollouts and inner metagradient microbatches)
uv run torchrun --nproc-per-node 2 -m torchure.cli dpg \
    --config dpg_configs/dpg_llama3_1b_l2_norm.json
```

## Target metrics (`targets.py`)

All targets follow the higher-is-better convention:

| `target.type` | description |
|---|---|
| `val_language_modeling` | negative cross-entropy on a validation parquet/jsonl/txt file (`data_path`) or any `torchure` streaming source (`source`, e.g. `hf://datasets/mlfoundations/dclm-baseline-1.0@...`) |
| `l2_norm` | $-\|\text{lm\_head.weight}\|_2$ (logs `lm_head_norm`) |
| `sixseven` | encode the 6×7 `TARGET_67` binary pattern in `lm_head` delta (logs `pixel_accuracy`) |
| `weight_pattern` | encode any 2D `.npy` pattern (e.g. a QR code) in `lm_head` delta |

## Scope and limits

- **Target model scale:** The inner metagradient engine uses explicit DP across
  microbatches rather than `torchure`'s FSDP2 hooks (which do not support
  double backward). This covers single-GPU-fit fp32 target models (up to
  ~1–3B on 80–96 GB GPUs, including all models in the paper).
- **Rollout throughput:** Uses `torchure`'s static-batch `CachedDecoder`,
  which is fast for short/medium batches (e.g. 1,024 × 128-token rollouts)
  without needing vLLM, though very large variable-length batches will be
  slower than continuous-batching engines.

## Tests

```bash
uv run --no-sync tests/dpg.py
```
