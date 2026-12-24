# torchure

A minimal, high-throughput distributed training stack for language models in plain PyTorch, with optional Triton kernels for a few hot paths.

Instead of wrapping Megatron, DeepSpeed, or `torch.distributed` sharding APIs, **torchure** implements its own device mesh, collectives, and six composable parallelisms (DDP, FSDP2, HSDP, tensor/sequence, context, expert, and pipeline parallel) from scratch. Each engine is small enough to read end-to-end, verified in CI against single-process references, and scales from a single GPU to multi-node clusters via a single JSON config.

Core runtime dependencies: `torch`, `numpy`, `tokenizers`, `huggingface-hub`, `pyarrow`.

## Highlights

| Area | Capabilities |
|---|---|
| **Parallelism** | From-scratch DDP, FSDP2, HSDP, TP + sequence parallel, CP (ring / flex attention), EP, and PP (GPipe, 1F1B) on one composable mesh ([docs/architecture.md](docs/architecture.md)) |
| **Models** | Qwen3 (dense), Llama 3, OLMo 3 (sliding-window), Kimi K3.1 (KDA linear attention + MLA + MoE), Inkling2 Mini (looped MoE); plus experimental masked diffusion, looped Qwen3, VLM, and DiT ([docs/models.md](docs/models.md)) |
| **Performance** | `torch.compile`, bf16, optional Triton kernels (fused linear cross-entropy, QK-norm + RoPE, KDA; `triton_kernels: false` runs the PyTorch versions), activation checkpointing, cached `BlockMask` document/window masking, AdamW, Muon & HyperBall optimizers |
| **Data** | On-the-fly streaming from Hugging Face Hub, HTTP, or local disk (`jsonl`, `parquet`, token shards) with dynamic dataset mixing and deterministic replay ([docs/data.md](docs/data.md)) |
| **Operations** | Async sharded checkpoints with arbitrary mesh resharding on resume, graceful SIGTERM checkpointing, JSONL metrics, manifests, and optional W&B ([docs/operations.md](docs/operations.md)) |
| **Fine-tuning & Inference** | Direct HF weight import/export for Qwen3 & Llama 3, chat SFT, perplexity eval, KV-cached chat REPL, and unified `state_dict` export ([docs/sft.md](docs/sft.md), [docs/inference.md](docs/inference.md)) |

## Quick start

Requires Python 3.12–3.14, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU (CUDA 13.2 / driver ≥ 580 by default; see [docs/install.md](docs/install.md)).

```bash
git clone https://github.com/giyushino/torchure.git && cd torchure
uv sync                                       # CUDA 13.2 (default); add --extra wandb / --extra vision as needed
# uv sync --no-default-groups --group cu126   # for NVIDIA drivers < 580
# uv sync --no-default-groups --group cpu     # CPU-only
```

Train Qwen3 0.6B (streams data directly from Hugging Face — no preprocessing needed):

```bash
# Single GPU
uv run torchure train --config configs/examples/qwen3_dense_climbmix.json

# Multi-GPU (or use scripts/launch.sh to infer rank count from the config's mesh)
uv run torchrun --nproc-per-node 8 -m torchure.train.train \
    --config configs/examples/qwen3_dense_climbmix_ddp.json

# Quick 20-step throughput & memory benchmark (skips checkpointing)
uv run torchure train --config configs/examples/qwen3_dense_climbmix.json --steps 20
```

Evaluation, inference, and export:

```bash
uv run torchure eval --config <config> --step <step>                  # held-out / fresh-batch perplexity
uv run torchure chat --config <config> --step <step>                  # interactive generation (--kv-cache)
uv run torchure export --config <config> --out ./hf_ckpt --format hf  # merge sharded checkpoint to HF dir (or --format torch)
uv run torchure eval-tasks --model ./hf_ckpt --out eval.json          # run lm-eval-harness (hellaswag, piqa, arc_easy; --extra eval)
```

## Performance

All runs use bf16, `seq_len=4096`, and report global steady-state tokens/sec. Causal MFU follows [TorchTitan's convention](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/flops.py) (`6N + 6 * layers * query_heads * head_dim * (seq_len + 1)` FLOPs/token, excluding recomputation and masked pairs; `—` where non-causal, sliding-window, or MoE).

### vs TorchTitan (4× H100 NVL, 835 TFLOP/s peak)

Plain causal Qwen3 ([benchmark notes](notes/TORCHTITAN_COMPARE.md); 0.6B FFN width is 2816 in torchure vs 3072 in TorchTitan, 4B is identical at 27.760 GFLOP/token):

| Model & layout | torchure | TorchTitan |
|---|---:|---:|
| Qwen3 0.6B, DDP, micro 4 | **242.8k** (35.3% MFU) | 213.0k (31.8% MFU) |
| Qwen3 0.6B, FSDP2, micro 8 | **245.5k** (35.7% MFU) | 217.5k (32.5% MFU) |
| Qwen3 4B, FSDP2, micro 4 | **50.2k** (41.7% MFU) | 46.6k (38.7% MFU) |

### Multi-node FSDP2 scaling (2×8 H100 SXM, InfiniBand, 989 TFLOP/s peak)

| Model | 8 GPUs (tok/s / MFU) | 16 GPUs (tok/s / MFU) |
|---|---:|---:|
| Qwen3 0.6B | 528k / 32.4% | 1.06M / 32.5% |
| Qwen3 4B | 119k / 41.8% | 217k / 38.1% |

### Multi-architecture throughput (2× H100 NVL, NVLink, 835 TFLOP/s peak)

Measured with `compile=True` on local ClimbMix shards ([2026-12 optimization campaign](notes/PERF_CAMPAIGN_2026_12.md)):

| Model | Params | Layout | Micro / Global | Ckpt | tok/s (2 GPUs) | MFU | Peak HBM |
|---|---:|---|---|---|---:|---:|---:|
| Qwen3 0.6B Dense | 0.57B | `FSDP2=2` | 8 / 16 | off | 133.0k | 38.6% | 46.5 GiB |
| Llama 3 1B Dense | 1.28B | `FSDP2=2` | 8 / 16 | off | 86.0k | 43.9% | 47.9 GiB |
| Qwen3 4B Dense | 4.02B | `FSDP2=2` | 4 / 8 | off | 25.5k | 42.5% | 91.1 GiB |
| Qwen3 4B Dense | 4.02B | `FSDP2=2` | 4 / 8 | on | 20.0k | 33.2% | 33.5 GiB |
| OLMo 3 7B (151k vocab) | 7.72B | `FSDP2=2` | 2 / 4 | on | 11.6k | — | 66.9 GiB |
| Kimi K3.1 4B (KDA+MLA+MoE) | 3.93B | `FSDP2=2` | 8 / 16 | on | 26.9k | — | 39.3 GiB |
| Inkling2 2B MoE (32 experts) | 1.68B | `FSDP2=2` | 8 / 16 | on | 23.4k | — | 42.5 GiB |
| Looped Qwen3 (`2+4×6+2`) | 0.28B | `DDP=2` | 8 / 16 | off | 138.5k | 40.3% | 47.0 GiB |
| Qwen3 0.6B Diffusion (MDLM) | 0.57B | `DDP=2` | 8 / 16 | off | 112.3k | — | 52.0 GiB |

Additional notes: 8× B300 FSDP2 with `doc_mask=True` reached 245k tok/s on Qwen3 4B; see [notes/H100_SXM.md](notes/H100_SXM.md) and [notes/README.md](notes/README.md) for all benchmark logs.

## Configuration

Every run is driven by a validated JSON config with `"base"` inheritance ([docs/config.md](docs/config.md)). Parallelism is chosen declaratively through `mesh` (`dp_replicate`, `dp_shard`/`dp`, `tp`, `cp`, `ep`, `pp`) and `"parallelism": "ddp" | "fsdp"`.

Starter configs under `configs/examples/`:

| Config | Description |
|---|---|
| `qwen3_dense_climbmix.json` | Qwen3 0.6B on 1 GPU |
| `qwen3_dense_climbmix_ddp.json` | Qwen3 0.6B with DDP |
| `qwen3_dense_climbmix_fsdp_h100.json` | Qwen3 0.6B with FSDP2 (also `_hsdp_`, `_tp_`, `_cp_`, `_pp_`) |
| `llama3_1b_climbmix.json` | Llama 3.2 1B architecture |
| `olmo3_7b_dolma.json` | OLMo 3 7B with sliding-window attention |
| `kimi_k31_4b_climbmix_fsdp_ep.json` | Kimi K3.1 4B with FSDP2 + Expert Parallel |
| `inkling2_mini_2b_climbmix.json` | Inkling2 Mini 2B looped MoE |
| `qwen3_diffusion_climbmix.json` | Masked-diffusion LM (also `looped_qwen3_climbmix.json`, `qwen3_vl_coco.json`, `qwen3_dit_coco.json`) |

## Repository layout

```
torchure/
  core/          device mesh, collectives, sharding math, grad clipping
  parallelism/   ddp, fsdp2, tp (+ overlap), cp, ep, pp
  models/        qwen3, llama3, olmo3, kimi_k31, inkling2, looped, vlm, dit
  dataloader/    streaming sources, mixing, replay, token shards, prefetch
  checkpoint/    sharded async checkpointer and resharding layout
  objectives/    autoregressive, masked diffusion, flow matching
  loss/          cross-entropy and Triton fused linear + CE
  optimizer/     AdamW, Muon, HyperBall, and LR schedules
  train/         entrypoint, trainer, parallelize, run records
  inference/     export, perplexity, chat, diffusion/image sampling
  profiling/     comm/compute overlap profiler and FLOPs/MFU
configs/         example and experiment configs
tests/           standalone verification suites + test runner
docs/            user manual (start at docs/README.md)
notes/           design logs, benchmarks, and roadmaps
```

See [docs/README.md](docs/README.md) for the full manual, [docs/adding-a-model.md](docs/adding-a-model.md) and [docs/adding-a-parallelism.md](docs/adding-a-parallelism.md) for extending the stack, plus [CHANGELOG.md](CHANGELOG.md) and [notes/ROADMAP_2027.md](notes/ROADMAP_2027.md).

## Testing & verification scope

Tests are standalone scripts driven by `tests/run_all.py`:

```bash
uv run --no-sync tests/run_all.py --quick   # fast pre-commit suite (~1–2 min, CPU/gloo)
uv run --no-sync tests/run_all.py           # full CI suite (~15 min, CPU/gloo)
uv run --no-sync scripts/gpu_check.py 0 1   # CUDA/NCCL checks (fused CE, flex CP, 2-GPU smoke)
uvx ruff@0.14.0 check .                     # lint
```

- **CPU CI**: Every parallelism engine and multi-dimensional composition up to `pp × fsdp × cp × tp` (16 ranks) is tested in fp32 over gloo, alongside checkpoint resharding, SIGTERM recovery, dataloaders, SFT, and HF import/export.
- **GPU verification**: DDP, FSDP2, HSDP, TP, EP, CP, and PP have been measured on H100s; combined multi-axis GPU runs with CP/PP and long-horizon pretraining runs with downstream benchmarks remain open. See [docs/gpu-status.md](docs/gpu-status.md) for the exact per-feature matrix.

## License

MIT. See [LICENSE](LICENSE).
