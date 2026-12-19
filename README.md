# torchure

A training stack for transformer language models, written in plain PyTorch.

Most LLM training code builds on large frameworks: Megatron, DeepSpeed,
Accelerate, or PyTorch's own `torch.distributed` sharding APIs. torchure
implements those pieces itself: the device mesh, the collectives, and six
kinds of parallelism (data, fully sharded data, tensor, context, expert and
pipeline). Each one is small enough to read, and each is tested on CPU
against a single-process reference.
The runtime dependencies are `torch`, `numpy`, `tokenizers`, `huggingface-hub`
and `pyarrow`.

It's meant for:

- **learning how distributed training works.** You can follow a gradient
  from the backward pass through the bucketed all-reduce or reduce-scatter,
  without digging through framework layers.
- **training small-to-mid-size models** (0.6B–7B) on anything from one GPU
  to several nodes, with the same code and only a config change.

## Status

Read this before relying on anything below.

- **CPU-verified.** Each engine, and their compositions up to pipeline x
  FSDP x context x tensor parallel on 16 ranks through the real trainer, is
  tested in CI on CPU over gloo in fp32, along with resharding checkpoints,
  SIGTERM handling, the loaders, SFT and HF import/export.
- **GPU-measured.** DDP and FSDP have throughput numbers on 4x H100 NVL and
  on 2x8 H100 SXM, HSDP on the SXM nodes, tensor parallel and expert
  parallel on the 4x H100 box. Context and pipeline parallel have only run
  with two ranks: pipeline parallel on a tiny model for correctness, context
  parallel also in short 0.6B benchmarks. Neither has run combined with
  data parallel, FSDP or tensor parallel on GPUs.
- **Training runs.** The longest run on record with the current trainer,
  a held-out split and a run record is 2,860 steps (750M tokens, 7.5% of
  its schedule) of a 0.6B model on two GPUs. Two full DDP runs of the same
  0.6B model from July 2026 (42,000 steps on 4x H100, 16,000 on 8x A6000)
  predate most of the current code and had no held-out evaluation. No model
  here has a downstream benchmark score.

[docs/gpu-status.md](docs/gpu-status.md) has the full table: every feature,
composition and model against what has actually run, on what hardware, and
the known open issues.

## What's included

| | |
|---|---|
| **Models** | Qwen3 (dense), Llama 3, OLMo 3 (sliding-window attention), Kimi-style mixture of experts with linear attention, and Inkling2 Mini (looped MoE) |
| **Experimental** | A masked-diffusion LM, a looped transformer, a Qwen3 + SigLIP VLM, and a text-to-image diffusion transformer ([docs/models.md](docs/models.md), [notes/EXPERIMENTAL_ARCHS.md](notes/EXPERIMENTAL_ARCHS.md)) |
| **Parallelism** | DDP, FSDP (a from-scratch FSDP2), HSDP, tensor + sequence parallel, context parallel (ring attention), expert parallel and pipeline parallel (GPipe, 1F1B), combined on one device mesh ([docs/architecture.md](docs/architecture.md)) |
| **Data** | Streams datasets straight from the Hugging Face Hub, HTTP or local disk (jsonl, parquet, pre-tokenized shards) and tokenizes on the fly, so there's no preprocessing step. Weighted mixes of several datasets whose weights can change over training. Fixed-token replay of a cached subset ([docs/data.md](docs/data.md)) |
| **Training** | bf16, fused linear + cross-entropy loss, `torch.compile`, activation checkpointing, document masking, WSD/cosine schedules, held-out loss during training, per-launch manifests and JSONL metrics, optional wandb ([docs/run-records.md](docs/run-records.md)) |
| **Checkpoints** | Sharded and async. They resume on a *different* number of GPUs or a different layout (including a different number of pipeline stages), and a job that gets SIGTERM saves before it exits ([docs/operations.md](docs/operations.md)) |
| **Fine-tuning** | Initialize from a torchure checkpoint or Hugging Face Qwen3 weights, train on conversations with chat templates, export to a Hugging Face directory ([docs/sft.md](docs/sft.md)) |
| **Inference** | Export any checkpoint to a single `state_dict`, measure perplexity, or run a simple text-continuation REPL ([docs/inference.md](docs/inference.md)) |

## Quick start

You need Python 3.14, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU.
[docs/install.md](docs/install.md) and
[docs/compatibility.md](docs/compatibility.md) have the details.

```bash
git clone <this repo> && cd torchure
uv sync                      # extras: --extra wandb (logging), --extra vision (the VLM and the image model)
```

> **Driver note:** torch comes from PyTorch's CUDA 13.2 index, which needs
> NVIDIA driver ≥ 580. On an older driver, delete the `[tool.uv.sources]`
> block in `pyproject.toml` and run `uv lock`; a CUDA 12 build works the
> same, about 20% slower on H100.

Train a 0.6B Qwen3 on one GPU. Data streams from the Hub, so there's
nothing to download first:

```bash
uv run -m torchure.train.train --config configs/examples/qwen3_dense_climbmix.json
```

Same model, 8 GPUs, data parallel:

```bash
uv run torchrun --nproc-per-node 8 -m torchure.train.train \
    --config configs/examples/qwen3_dense_climbmix_ddp.json
```

Add `--steps 20` to either command for a quick benchmark: it runs 20 steps,
skips checkpointing, and prints throughput and peak memory.

After training, use a checkpoint:

```bash
# perplexity on fresh batches
uv run -m torchure.inference.eval_ppl --config <config> --step <step>
# interactive text continuation (add --kv-cache for unsharded causal Qwen3 / Llama 3)
uv run -m torchure.inference.chat --config <config> --step <step>
# one plain state_dict file, however the checkpoint was sharded
uv run -m torchure.inference.export --help
```

To load pretrained Qwen3 weights instead (no `transformers` install needed),
run `uv run -m torchure.models.hf_import hf://Qwen/Qwen3-0.6B --load-only`;
[docs/sft.md](docs/sft.md) covers its options and training from those
weights.

## Configs

Each run is described by one JSON file; [docs/config.md](docs/config.md) is
the reference. A few things to know:

- **Configs inherit.** `"base": "other.json"` starts from another config and
  overrides parts of it, so most files in `configs/` only list what differs
  from `qwen3_dense_climbmix.json`. Changing `model.name` replaces the model
  block; supply that architecture's complete constructor options.
- **Configs are validated** against the schema in `torchure/config.py`
  before anything is built. Unknown keys are errors.
- **`mesh` picks the parallel layout.** Its axes are `dp_replicate`,
  `dp_shard` (or just `dp`), `tp` (tensor parallel), `cp` (context parallel:
  each sequence is split across ranks), `ep` (expert parallel, for MoE
  models) and `pp` (pipeline parallel: the layers are split across ranks).
  `"parallelism": "ddp"` or `"fsdp"` says how the data parallel axes hold
  the model.
- **Most combinations are accepted.** DDP or FSDP combine with `tp`, `cp`
  and `pp` in any mix for Qwen3, Llama 3, OLMo 3 and LoopedQwen3, and with
  `ep` plus vocab-only `tp` for Kimi and Inkling2. A config that asks for
  something unsupported fails at startup with the reason. Accepted is not
  the same as run on GPUs: see
  [docs/gpu-status.md](docs/gpu-status.md#refused-by-the-validator).
- **`data` picks the training data.** Use either `source` (one dataset) or
  `mix` (a Python file of weighted sources, like `mixes/example_mix.py`);
  add `replay` to train on a fixed cached subset.

Starting points:

| config | what it runs |
|---|---|
| `qwen3_dense_climbmix.json` | Qwen3 0.6B, single GPU |
| `qwen3_dense_climbmix_ddp.json` | the same, data parallel |
| `qwen3_dense_climbmix_fsdp_h100.json` / `_hsdp_h100.json` / `_tp_h100.json` | FSDP, hybrid sharding, tensor parallel |
| `qwen3_dense_climbmix_cp_h100.json` | FSDP + context parallel at sequence length 16384 (not yet run on GPUs) |
| `qwen3_dense_climbmix_pp_h100.json` | pipeline parallel (2 stages) + DDP (not yet run on GPUs) |
| `qwen3_dense_mix_smoke.json` | a two-dataset mix whose weights change over training |
| `qwen3_dense_reference_2xh100.json` / `looped_qwen3_reference_2xh100.json` | the two-H100 dense and looped reference recipes: pinned tokenizer and data, held-out evaluation, `resume: "auto"` ([notes/NEXT_PHASE.md](notes/NEXT_PHASE.md)) |
| `qwen3_dense_dclm_replay_mixed.json` (50M) / `qwen3_dense_dclm_replay_mixed_25m.json` (nested 25M) | [multi-shard replay](notes/REPLAY.md#mixing-across-shards) for data-efficiency comparisons; `qwen3_dense_dclm_replay.json` is the older 300M-token variant |
| `qwen3_dense_climbmix_ddp_a6000_mixed.json` / `qwen3_dense_climbmix_ddp_a6000_rolling.json` | a streaming pair with and without the [rolling shuffle](notes/DATA_LOADING.md#rolling-shuffle), same training ranges and fixed evaluation |
| `qwen3_sft.json` / `qwen3_sft_dolci.json` | conversation fine-tuning from pretrained Qwen3 ([docs/sft.md](docs/sft.md)) |
| `olmo3_7b_dolma.json` | OLMo 3 7B |
| `llama3_1b_climbmix.json` | Llama 3 at the 3.2 1B shape (tied embeddings), trained from scratch with the Qwen tokenizer |
| `kimi_k31_4b_climbmix_fsdp_ep.json` | 4B mixture-of-experts with FSDP + expert parallel |
| `inkling2_mini_2b_climbmix.json` | Inkling2 Mini with activation checkpointing |
| `qwen3_diffusion_climbmix.json` | experimental: masked-diffusion LM, sampled with `torchure.inference.diffusion_generate` |
| `looped_qwen3_climbmix.json` | experimental: looped transformer |
| `qwen3_vl_coco.json` | experimental: Qwen3 + SigLIP VLM on COCO captions (needs `uv sync --extra vision`) |
| `qwen3_dit_coco.json` | experimental: text-to-image diffusion transformer (flow matching, 64x64 pixels) on COCO captions, sampled with `torchure.inference.image_generate` (needs `uv sync --extra vision`) |

The row-ordering study behind the replay and rolling-shuffle options is
written up in [notes/ORDERING_STUDY.md](notes/ORDERING_STUDY.md).

## Performance

All numbers are bf16, sequence length 4096, global tokens/sec, from short
benchmark runs. MFU is
`100 * tokens/sec * FLOPs/token / (GPUs * dense BF16 peak per GPU)`.
For plain causal attention we use [TorchTitan's counting convention](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/flops.py):
`6N + 6 * layers * query_heads * head_dim * (seq_len + 1)` FLOPs/token.
Count the output head once, not embedding lookups, and count repeated
blocks per application. Exclude recomputation and masked attention pairs.

**vs torchtitan** (PyTorch's reference trainer), 4× H100 NVL, Qwen3 with
plain causal attention (835 TFLOP/s per GPU). Cells show tok/s and MFU.
The 0.6B FFNs differ: torchure uses width 2816 (4.854 GFLOP/token),
TorchTitan 3072 (4.986). Both 4B models use 27.760 GFLOP/token.
See the [benchmark notes](notes/TORCHTITAN_COMPARE.md) for run settings.

| model, layout | torchure | torchtitan |
|---|---|---|
| 0.6B, DDP, micro 4 | 242.8k / 35.3% | 213k / 31.8% |
| 0.6B, FSDP, micro 8 | 245.5k / 35.7% | 217.5k / 32.5% |
| 4B, FSDP, micro 4 | 50.2k / 41.7% | 46.6k / 38.7% |

**[Scaling](notes/H100_SXM.md)** to 2 nodes × 8 H100 SXM (InfiniBand), FSDP, 989 TFLOP/s per GPU:

| model | 8 GPUs: tok/s / MFU | 16 GPUs: tok/s / MFU |
|---|---|---|
| Qwen3 0.6B | 528k / 32.4% | 1.06M / 32.5% |
| Qwen3 4B | 119k / 41.8% | 217k / 38.1% |

Also measured: Qwen3 4B with document masking on 8× B300 (one node, Modal),
245k tok/s under FSDP at micro batch 8 (the launcher isn't in this
checkout). Document masking (`"doc_mask": true`) takes 0.6B FSDP from 246k
to 276k tok/s on short-document data, but changes what the model learns, so
its loss curves aren't comparable with plain causal runs.

The write-ups behind these numbers are indexed in
[`notes/README.md`](notes/README.md).

## Repository layout

```
torchure/
  core/          device mesh, collectives, a minimal DTensor, grad clipping
  parallelism/   ddp, fsdp2, tensor parallel (+ comm overlap), context
                 parallel, expert parallel, pipeline parallel
  models/        qwen3, llama3, olmo3, kimi_k31, inkling2, looped, vlm, dit, shared layers and moe
  dataloader/    streaming sources, mixing, replay, token shards, prefetch
  checkpoint/    checkpointer.py for storage, layout.py for tensor resharding
  objectives/    autoregressive, masked-diffusion and flow-matching objectives
  loss/          cross entropy and fused linear + cross entropy
  optimizer/     optimizer and lr schedule builders
  train/         entrypoint, trainer, parallelize.py for model setup and gradient sync,
                 run records
  profiling/     comm / compute overlap profiler
  inference/     export, perplexity, chat, diffusion sampling (text and image)
  config.py      config loading, inheritance and validation
configs/         run configs
mixes/           data mix scripts
tests/           standalone test scripts
docs/            the manual (start at docs/README.md)
notes/           the dated lab notebook: design notes, benchmarks, roadmaps
```

[docs/README.md](docs/README.md) indexes the manual; to extend the code see
[adding a model](docs/adding-a-model.md) and
[adding a parallelism](docs/adding-a-parallelism.md). Also:
[roadmap](notes/ROADMAP_2027.md), [CHANGELOG.md](CHANGELOG.md),
[AGENTS.md](AGENTS.md).

## Tests

Each test is a standalone script. Most run on CPU with the gloo backend, so
they don't need GPUs:

```bash
uv run tests/fsdp2.py --world-size 4
uv run tests/tensor_parallel.py
uv run tests/context_parallel.py
uv run tests/sharded_checkpoint.py
uv run tests/trainer.py              # the trainer itself, every layout, on CPU
```

On a machine with GPUs, prefix a test with `CUDA_VISIBLE_DEVICES=` to keep
its worker processes off them.

`.github/workflows/ci.yml` has the full list CI runs. `tests/fused_linear_ce.py`
and `tests/flex_cp.py` need CUDA, so they aren't in CI. Lint with
`uvx ruff@0.14.0 check .`. [docs/testing.md](docs/testing.md) describes each
suite and the paired training benchmark (`tests/bench_train.py`).

## License

MIT. See [LICENSE](LICENSE).
