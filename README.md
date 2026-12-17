# torchure

A training stack for transformer language models, written in plain PyTorch.

Most LLM training code builds on large frameworks: Megatron, DeepSpeed,
Accelerate, or PyTorch's own `torch.distributed` sharding APIs. torchure
implements those pieces itself: the device mesh, the collectives, and six
kinds of parallelism (data, fully sharded data, tensor, context, expert and
pipeline). Each one is small enough to read, and each is tested against PyTorch's own version.
The runtime dependencies are `torch`, `numpy`, `tokenizers`, `huggingface-hub`
and `pyarrow`.

It's meant for:

- **learning how distributed training works.** You can follow a gradient
  from the backward pass through the bucketed all-reduce or reduce-scatter,
  without digging through framework layers.
- **training small-to-mid-size models** (0.6B–7B) on anything from one GPU
  to several nodes, with the same code and only a config change.

## What's included

| | |
|---|---|
| **Models** | Qwen3 (dense), Llama 3, OLMo 3 (sliding-window attention), Kimi-style mixture of experts with linear attention, and Inkling2 Mini (looped MoE) |
| **Experimental** | A masked-diffusion LM, a looped transformer, a Qwen3 + SigLIP VLM, and a text-to-image diffusion transformer (see [Configs](#configs) and `notes/EXPERIMENTAL_ARCHS.md`) |
| **Parallelism** | DDP, FSDP (a from-scratch FSDP2), HSDP, tensor + sequence parallel, context parallel (ring attention), expert parallel and pipeline parallel (GPipe, 1F1B), combined on one device mesh ([which combinations](#configs)) |
| **Data** | Streams datasets straight from the Hugging Face Hub, HTTP or local disk (jsonl, parquet, pre-tokenized shards) and tokenizes on the fly, so there's no preprocessing step. Weighted mixes of several datasets whose weights can change over training |
| **Training** | bf16, fused linear + cross-entropy loss, `torch.compile`, activation checkpointing, document masking, WSD/cosine schedules, held-out loss during training, optional wandb logging |
| **Checkpoints** | Sharded and async. They resume on a *different* number of GPUs or a different layout (including a different number of pipeline stages), and a job that gets SIGTERM saves before it exits |
| **Inference** | Export any checkpoint to a single `state_dict`, measure perplexity, or run a simple text-continuation REPL |

## Quick start

You need Python 3.14, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU.

```bash
git clone <this repo> && cd torchure
uv sync                      # extras: --extra wandb (logging), --extra vision (the VLM and the image model)
```

> **Driver note:** torch is installed from PyTorch's CUDA 13.2 index, which
> needs NVIDIA driver ≥ 580. On an older driver, delete the
> `[tool.uv.sources]` block in `pyproject.toml` and run `uv lock` to get
> PyPI's default build. A CUDA 12 build works the same, just about 20%
> slower on H100.

Train a 0.6B Qwen3 on one GPU. Data streams from the Hub, so there's
nothing to download first:

```bash
uv run -m torchure.train.train --config configs/qwen3_dense_climbmix.json
```

Same model, 8 GPUs, data parallel:

```bash
uv run torchrun --nproc-per-node 8 -m torchure.train.train \
    --config configs/qwen3_dense_climbmix_ddp.json
```

Add `--steps 20` to either command for a quick benchmark: it runs 20 steps,
skips checkpointing, and prints throughput and peak memory.

For data-efficiency comparisons, use [multi-shard replay](notes/REPLAY.md#mixing-across-shards):
`configs/qwen3_dense_dclm_replay_mixed.json` (50M) and
`configs/qwen3_dense_dclm_replay_mixed_25m.json` (nested 25M). Both sample
the same 128 DCLM files and globally reshuffle documents each epoch.
The older 300M-token `configs/qwen3_dense_dclm_replay.json` uses block prefixes.

For [streaming](notes/DATA_LOADING.md#rolling-shuffle), the ClimbMix example
`configs/qwen3_dense_climbmix_ddp_a6000_rolling.json` mixes packed rows
across consecutive windows. Compare against the `_mixed.json` variant
with the same training ranges and fixed evaluation.

After training, use a checkpoint:

```bash
# perplexity on fresh batches
uv run -m torchure.inference.eval_ppl --config <config> --step <step>
# interactive text continuation
uv run -m torchure.inference.chat --config <config> --step <step>
# one plain state_dict file, however the checkpoint was sharded
uv run -m torchure.inference.export --help
```

For unsharded causal Qwen3 and Llama3, add `--kv-cache` to the chat command.
It reserves key/value storage for the prompt plus `--max-new-tokens` and
processes one new token at a time after prefill. The default recomputes the
full prefix and works without that reservation.

To load pretrained Qwen3 weights instead, no `transformers` install is needed:

```bash
uv run -m torchure.models.hf_import hf://Qwen/Qwen3-0.6B --load-only
```

For the fastest **first load**, add `--stream` (Python: `from_hf(repo, stream=True)`).
It reads only the needed tensor bytes, including large embeddings in parallel
ranges, while the CPU model is being built. It neither reads nor populates a
weight cache: use it for a one-off or an ephemeral machine, not repeated loads.

`hf://org/model[@revision]` downloads the safetensors shards into the usual
Hugging Face cache by default. If another tool has already downloaded that revision,
the importer reuses it. Set `HF_HUB_OFFLINE=1` for a fully cached model to
skip even the metadata requests. Local directories also load by memory map.
For a one-off run without a disk cache, pass the repo's HTTPS `resolve` URL
(e.g. `https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main`) to stream only
the needed tensor ranges. When generating from a URL, also pass the tokenizer
ID (e.g. `--tokenizer Qwen/Qwen3-0.6B`).

## Configs

Each run is described by one JSON file. A few things to know:

- **Configs inherit.** `"base": "other.json"` starts from another config and
  overrides parts of it, so most files in `configs/` only list what differs
  from `qwen3_dense_climbmix.json`. Changing `model.name` replaces the model
  block; supply that architecture's complete constructor options.
- **Configs are validated.** Every config is checked against the schema in
  `torchure/config.py` before anything is built. Unknown keys are errors, and
  optional keys get their defaults there.
- **`mesh` picks the parallel layout.** Its axes are `dp_replicate`,
  `dp_shard` (or just `dp`), `tp` (tensor parallel), `cp` (context parallel:
  each sequence is split across ranks), `ep` (expert parallel, for MoE
  models) and `pp` (pipeline parallel: the layers are split across ranks).
  `"parallelism": "ddp"` or `"fsdp"` says how the data parallel axes hold
  the model.
- **Long-context training on CUDA:** with `mesh.cp > 1`, add `--flex-cp`
  to the training command to fuse each attention block with FlexAttention.
  The ring and its merge are unchanged. This trades compilation time and
  slightly different BF16 rounding for lower memory use and faster steps.
  The explicit matmul implementation remains the default. See
  [two-H100 training results](notes/H100_TRAINING_LOG.md).
- **Most combinations work.** DDP or FSDP combine with `tp`, `cp` and `pp`
  in any mix (up to `pp` x `dp_shard` x `cp` x `tp`), and with `ep` plus
  vocab-only `tp` for Kimi and Inkling2. Neither MoE model supports `cp`
  or `pp`. Qwen3, Llama 3, OLMo 3 and LoopedQwen3
  support `tp`, `cp` and `pp`; the VLM supports `pp` only, and the image
  diffusion model none of the three. Context and pipeline parallel each
  matched single-GPU training on a small Qwen3 across two H100s
  (see `notes/CHANGES.md`, December 8). Their combined layouts are tested
  on CPU; those GPU checks didn't measure throughput.
  A config that asks for something unsupported fails
  at startup with the reason.
- **`eval` reports held-out loss during training**: `"eval": {"every": 500,
  "source": <a held-out dataset>}`.
- **Complete checkpoints are immutable.** Resume from the latest step to
  continue in place. To branch from an older step, copy that step to a new
  run directory rather than overwriting a later checkpoint. Interrupted
  steps can be retried in place: only the successful attempt's `published/`
  directory is read. Completed checkpoints in the older flat format still load.
- **`data` picks the training data.** Use either `source` (one dataset) or
  `mix` (a Python file of weighted sources, like `mixes/example_mix.py`).

Starting points:

| config | what it runs |
|---|---|
| `qwen3_dense_climbmix.json` | Qwen3 0.6B, single GPU |
| `qwen3_dense_climbmix_ddp.json` | the same, data parallel |
| `qwen3_dense_climbmix_fsdp_h100.json` / `_hsdp_h100.json` / `_tp_h100.json` | FSDP, hybrid sharding, tensor parallel |
| `qwen3_dense_climbmix_cp_h100.json` | FSDP + context parallel at sequence length 16384 (not yet run on GPUs) |
| `qwen3_dense_climbmix_pp_h100.json` | pipeline parallel (2 stages) + DDP (not yet run on GPUs) |
| `qwen3_dense_mix_smoke.json` | a two-dataset mix whose weights change over training |
| `olmo3_7b_dolma.json` | OLMo 3 7B |
| `llama3_1b_climbmix.json` | Llama 3 at the 3.2 1B shape (tied embeddings), trained from scratch with the Qwen tokenizer |
| `kimi_k31_4b_climbmix_fsdp_ep.json` | 4B mixture-of-experts with FSDP + expert parallel |
| `inkling2_mini_2b_climbmix.json` | Inkling2 Mini with activation checkpointing |
| `qwen3_diffusion_climbmix.json` | experimental: masked-diffusion LM, sampled with `torchure.inference.diffusion_generate` |
| `looped_qwen3_climbmix.json` | experimental: looped transformer |
| `qwen3_vl_coco.json` | experimental: Qwen3 + SigLIP VLM on COCO captions (needs `uv sync --extra vision`) |
| `qwen3_dit_coco.json` | experimental: text-to-image diffusion transformer (flow matching, 64x64 pixels) on COCO captions, sampled with `torchure.inference.image_generate` (needs `uv sync --extra vision`) |

## Training experiments

For the ongoing reference-training experiments, see
[`notes/NEXT_PHASE.md`](notes/NEXT_PHASE.md). The two-H100 starting configs
are `qwen3_dense_reference_2xh100.json` and
`looped_qwen3_reference_2xh100.json`: the same pinned tokenizer, data,
batch size and 28 layer applications per token. The looped model shares
its middle layers. These are experimental recipes; a quality comparison
requires completed runs.

### Run records and evaluation

Each training launch writes `attempts/<id>/manifest.json` and `metrics.jsonl`
under its run directory, independently of wandb. The manifest records the
resolved config, code identity, tokenizer hash, source manifests, parent
checkpoint and execution options. JSONL metrics include elapsed wall time
from initialization, so end-to-end cost can be distinguished from the
training throughput printed between logging points. `train/tokens` counts
sequence positions, including padding in padded datasets.

`train/loss`, `train/grad_norm`, `train/lr` (the rate used for the update)
and `train/tokens` are recorded for every optimizer step. `log_every` (10 by
default) controls buffered metric transfers, JSONL writes and console summaries,
not sampling. Set it to 50 to buffer 50 steps. Evaluation, checkpoint and final
steps also flush. Throughput, source losses and console means cover the window.
An abrupt exit can lose unflushed steps.

For independent W&B sync, leave `wandb.enabled` false, set `wandb.project` and
`wandb.entity` as usual, and run this separately with the wandb extra installed:

```bash
python -m torchure.train.sync_wandb path/to/run/attempts/ATTEMPT_ID --follow
```

Omit `--follow` to backfill a stopped attempt. The uploader uses one W&B ID
per attempt, including after trainer restarts. This is an alternative to
`wandb.enabled: true`, which logs directly and resumes the checkpoint's W&B run.

Use `--stop-after` for a bounded pilot that saves a checkpoint and retains
the full configured learning-rate schedule:

```bash
CUDA_VISIBLE_DEVICES=2,3 uv run torchrun --standalone --nproc-per-node 2 \
    -m torchure.train.train --config configs/qwen3_dense_reference_2xh100.json \
    --stop-after 400
```

The reference config uses `resume: "auto"`; the next launch continues
from its latest complete checkpoint. This differs from `--steps`, which
is a benchmark without checkpoints. `cp.flex: true` records the fused
context-parallel kernel choice in the config; `--flex-cp` remains an alias.

`eval.sources` maps names to held-out sources, for example
`{"web": "data/validation/web.jsonl", "code": "data/validation/code.jsonl"}`.
Each gets its own `eval/<name>/loss`. Use `eval.batches` per data rank or
`eval.tokens` for a fixed global text budget. Add `data.replay.validation_tokens`
to evaluate a disjoint split alongside external datasets ([example](notes/REPLAY.md#validation)).
Existing `eval.source` configs still work. For standalone perplexity on a
named source, add `--source web` to `torchure.inference.eval_ppl`.

Hub datasets accept `hf://datasets/org/name@revision[/path]` and moving
revisions are resolved before opening files. Tokenizers accept
`org/name@revision`. Loader checkpoints validate tokenizer contents,
retained-source identity, block partitioning and shuffle-window geometry.
Legacy checkpoints load with a warning because they lack this metadata.
Local identity uses file size and modification time; arbitrary HTTP
sources need immutable URLs/manifests. This does not hash every corpus byte.

### Pretrained initialization and SFT

`init_from` loads weights into a new experiment with a fresh optimizer,
schedule and data stream:

```json
{"init_from": {"hf": "hf://Qwen/Qwen3-0.6B@revision"}}
```

Or use `{"init_from": {"checkpoint": "/path/to/previous/run", "step": 400}}`.
Omit `step` to use the latest complete checkpoint. Weights load into the
current mesh; an existing resumable checkpoint takes precedence when
`resume: "auto"` is set. HF initialization currently supports Qwen3.
Its model dimensions must match the imported weights; for Qwen3-0.6B,
set `ffn_dim: 3072`. Changing scheduler class on resume requires
`checkpointing.resume_scheduler: false`.

`configs/qwen3_sft.json` expects your own `data/sft/train.jsonl` and
`data/sft/validation.jsonl`. A source with `"messages_field": "messages"`
reads ChatML conversations from JSONL or Parquet:

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

Assistant content and end-of-turn markers are supervised; other turns,
headers, conversation separators and padding have ignored labels.
Conversations are packed, separated by `data.eos_token`; the SFT config
enables document masking. This formatter supports text system/user/assistant
messages and requires ChatML special tokens in the tokenizer.

Conversation sources take four more options (`torchure/dataloader/chat.py`):

| Key | Default | Effect |
|---|---|---|
| `chat_template` | unset: built-in plain ChatML | `"tokenizer"` renders with the Jinja template shipped in `data.tokenizer`'s repo; a path uses that `.jinja` file. Needed for tool use. Requires `uv sync --extra sft`. |
| `format` | `"openai"` | Message schema of the dataset. `"openai"` is role/content with optional `tool_calls` and a `tool` role. `"dolci"` maps `allenai/Dolci-Instruct-SFT` (`functions`, `function_calls`, `environment`) onto it. |
| `whole_conversations` | `false` | Never cut a conversation across rows: a block's conversations are best-fit into rows, the remainder is padding, and one longer than `seq_len` is dropped. |
| `skip_invalid` | `false` | Drop conversations that cannot be adapted or rendered, with one warning per reason, instead of raising. |

With a template, the text is exactly what `transformers`' `apply_chat_template`
produces, every assistant turn including its tool calls is supervised, and HF
export writes the same template. Qwen3's template adds an empty `<think>` block
to the final assistant turn; it is supervised with the rest of that turn.
`configs/qwen3_sft_dolci.json` streams Dolci from the Hub this way, holding out
files 00003 and 00013 for evaluation. Conversation sources use the streaming
loader; `data.replay` and token-budgeted evaluation remain plain text only.

Export causal Qwen3 checkpoints as a portable HF directory:

```bash
uv sync --extra export
uv run --extra export -m torchure.inference.export --config configs/qwen3_sft.json \
    --step 1000 --format hf --out exported/qwen3_sft
```

The output includes safetensors weights, model config, tokenizer and a
ChatML template. The destination must be new. The existing plain-state-dict
export remains available. For downstream tasks, install the optional
evaluation extra and run the adapter:

```bash
uv sync --extra eval
uv run --extra eval -m torchure.inference.eval_tasks --model exported/qwen3_sft \
    --tasks hellaswag,piqa,arc_easy --out results.json
```

The evaluator is independent of the training dependencies. Its task suite
is not run by the CPU CI workflow. `--limit 4 --device cpu --batch-size 1`
runs a small integration check; limited results are not benchmark scores.

## Performance

All numbers are bf16, sequence length 4096, global tokens/sec. MFU is
`100 * tokens/sec * FLOPs/token / (GPUs * dense BF16 peak per GPU)`.
For plain causal attention we use [TorchTitan's counting convention](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/flops.py):
`6N + 6 * layers * query_heads * head_dim * (seq_len + 1)` FLOPs/token.
Count the output head once, not embedding lookups, and count repeated
blocks per application. Exclude recomputation and masked attention pairs.
These estimates replace older figures that credited the full attention square.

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

**8× B300** (one node, Modal), Qwen3 4B with document masking, 40-step
runs with tok/s averaged over steps 21–40:

| layout | micro batch | tok/s | peak mem / GPU |
|---|---|---|---|
| FSDP | 8 | 245k | 141 GiB |
| FSDP | 12 | 250k | 206 GiB |
| DDP | 8 | 238k | 188 GiB |

That is about 31k tok/s per GPU, 2.3× an H100 NVL on the same model
(54.1k on 4 GPUs with document masking). This is a throughput ratio, not
an MFU comparison. The masked runs lack the attended-pair counts needed
for MFU. The Modal launcher and sweep used for these
numbers aren't included in this checkout.

**Document masking** (`"doc_mask": true`) stops tokens from attending across
packed documents. On short-document data it's also faster: 0.6B FSDP goes
from 246k to 276k tok/s. It changes what the model learns, though, so loss
curves aren't comparable with plain causal runs.

The old README (`notes/OLD_README.md`) has the full tables, and `notes/` has
the write-ups: the torchtitan comparison, DDP/FSDP/TP sweeps on several GPU
types, the MoE work, and the data loader design.

## Repository layout

```
torchure/
  core/          device mesh, collectives, a minimal DTensor, grad clipping
  parallelism/   ddp, fsdp2, tensor parallel (+ comm overlap), context
                 parallel, expert parallel, pipeline parallel
  models/        qwen3, llama3, olmo3, kimi_k31, inkling2, looped, vlm, dit, shared layers and moe
  dataloader/    streaming sources, mixing, token shards, prefetch
  checkpoint/    checkpointer.py for storage, layout.py for tensor resharding
  objectives/    autoregressive, masked-diffusion and flow-matching objectives
  loss/          cross entropy and fused linear + cross entropy
  optimizer/     optimizer and lr schedule builders
  train/         entrypoint, trainer, parallelize.py for model setup and gradient sync
  profiling/     comm / compute overlap profiler
  inference/     export, perplexity, chat, diffusion sampling (text and image)
  config.py      config loading, inheritance and validation
configs/         run configs
mixes/           data mix scripts
tests/           standalone test scripts
notes/           design notes, benchmarks, roadmap
```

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
needs CUDA, so it isn't in CI. Lint with `uvx ruff@0.14.0 check .`.

For a network-free two-rank smoke check, select two idle GPUs, or hide
CUDA for CPU/gloo. For a paired benchmark, select enough GPUs for both
meshes and use configs with matching logging intervals:

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run tests/bench_train.py --smoke --out smoke.json
uv run tests/bench_train.py --config A.json --compare B.json \
    --steps 40 --warmup 20 --repeats 5 --out runs.json
```

The smoke check compares context layouts and pipeline schedules separately.
The benchmark alternates run order, starts fresh in temporary directories
and records logged loss differences, steady throughput and rank-zero peak
memory. Use a new output path each time. See `notes/DESIGN_LOG.md` for
the measurements and their limits.

## License

MIT. See [LICENSE](LICENSE).
