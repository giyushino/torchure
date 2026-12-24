# Changelog

What changed for someone using torchure, newest first. For measurements
and the reasoning behind performance changes see `notes/CHANGES.md` (an
optimization log) and `notes/DESIGN_LOG.md`; for what an older checkpoint
or loader state still loads, see `docs/compatibility.md`.

Nothing has been tagged yet. The package version has been `0.1.0` since
the first commit, so the sections below are dated periods of `main`, not
releases.

How to read the evidence marks:

- **GPU** : run on GPUs, with numbers in `notes/` or the README.
- **GPU (small)** : run on GPUs only at toy size or for a few steps.
- **CPU** : covered by the CPU test suites in CI (gloo, fp32) and not
  otherwise run. bf16, NCCL and real model sizes are unverified for these.

## Unreleased

### Decoding through the training module (CPU)

- `model(ids, state=...)`: every causal model can decode from saved state,
  through the protocol in `models/decode_state.py`. `decode_plan()` says what
  each layer visit keeps (KV, conv tails, recurrent state), `ReferenceState` is
  a slow, simple implementation, and faster ones live outside torchure (`ummm`).
  Covers Qwen3, Llama 3, OLMo 3 windows, looped Qwen3 (every loop pass has its
  own state), Kimi K3.1 (KDA, compact MLA) and Inkling2 mini.
  `state=None`, the default, is the unchanged training path.
  `CachedDecoder` and `chat.py` are as before.
- `FSDP.full_params(dtype=None)`: the full weights, one unit at a time, without
  writing a checkpoint. Collective, between steps.

### Llama 3.1 RoPE and HF import (CPU)

- Llama 3.1 / 3.2 scaled RoPE: `rope_scaling` on `llama3`, read by the HF
  importer and written by the exporter. Repos with `rope_type: llama3` used to
  be refused. `init_from.hf` now raises if the config's `rope_scaling` is not
  the repo's.
- Unsupported HF configs raise `UnsupportedModel` (a `ValueError` that is also an
  `AssertionError`, which is what they raised before), from `config.json` alone.
  Qwen3 configs with `use_sliding_window` are now refused instead of being read
  as full attention.

### Packaging and command line (CPU)

- A `torchure` command. `torchure train`, `eval`, `eval-tasks`, `chat`,
  `generate-diffusion`, `generate-image`, `export`, `import`, `tokenize`,
  `sync-wandb` and `profile-overlap` run the same code as the
  `python -m torchure...` modules, with the same flags. `torchure config`
  is reserved for the config tool. The `-m` forms keep working.
  Under torchrun: `torchrun ... -m torchure.cli train --config ...`.
- The torch build is a `uv` dependency group instead of a block to delete
  from `pyproject.toml`. `uv sync` installs the same CUDA 13.2 build as
  before; `uv sync --no-default-groups` installs PyPI's torch and
  `uv sync --no-default-groups --group cpu` the CPU build. See
  `docs/install.md`.
- Dependency ranges replace exact pins: `torch>=2.13,<2.17`,
  `numpy>=2.3,<2.6`, `tokenizers>=0.23,<1`, `pyarrow>=24`. The lockfile
  still installs torch 2.14.1 and numpy 2.4.6.
- `tokenizers` is capped below 1.0. It was unpinned, and 1.0 removes
  `Tokenizer.token_to_id`, which the loaders call: an install made with
  pip instead of the lockfile was broken.
- Python requirement relaxed to `>=3.12,<3.15` (with `backports.zstd` on
  `<3.14` and stdlib `compression.zstd` on 3.14). 3.14 stays the development
  version; CI runs the `test` job on both 3.14 and 3.12.

### Kernels

- `triton_kernels` (default `true`): `false` runs the PyTorch code behind
  every hand-written Triton kernel, for debugging and A/B.
- The residual-add + RMSNorm kernel is gone from Qwen3 and Llama 3: about 1%
  throughput for a hand-written backward (`notes/PERF_CAMPAIGN_2026_12.md`).

### Documentation

- `docs/install.md`, `docs/compatibility.md`, this file.

## 2026-12 (to `a18e5e7`, 2026-12-17)

### Parallelism

- Context parallel (ring attention), including sliding windows and
  document masks, composable with FSDP and tensor parallel. **GPU (small)**:
  correctness on 2 GPUs at toy size; larger compositions **CPU**.
- Pipeline parallel with GPipe and 1F1B schedules, composable with data
  parallel, for Qwen3, Llama 3, OLMo 3, the looped model and the VLM.
  **GPU (small)** on 2 GPUs; with other axes **CPU**.
- All six axes on one mesh through the real trainer, up to 16 ranks
  (pp x fsdp x cp x tp, ep x tp). **CPU**.
- `--flex-cp`: compiled FlexAttention for context-parallel ring blocks on
  CUDA. **GPU (small)**; its test needs two GPUs and is not in CI.

### Checkpoints

- Saves are atomic: ranks write into an attempt directory that is renamed
  to `<step>/published/` once every rank has finished. A torn save is never
  read, and a retry cannot be overwritten by a late older attempt. Older
  flat step directories still load. **CPU**.
- A checkpoint loads onto a different number of pipeline stages. Optimizer
  state is matched by parameter name when the order differs. **CPU**.
- Resume reads only the shard bytes a rank owns instead of every shard.
  **CPU**.
- `--stop-after N`: train N more steps, checkpoint and exit, keeping the
  full LR schedule.

### Data

- Replay mode (`data.replay`): a fixed token budget cached once and
  re-read each epoch, with nested subsets, a held-out split, optional
  document-level reshuffling, and a position that resumes exactly on a
  different number of GPUs. See `notes/REPLAY.md`.
- Rolling shuffle for streaming (`shuffle_buffer_rows`): rows mix across
  consecutive block windows. See `notes/DATA_LOADING.md`.
- Loader state is versioned (version 1) and checked on resume: a changed
  tokenizer, source or block geometry is refused instead of silently
  replaying different data. Version 0 states load with a warning.
- Conversation sources for fine-tuning (`messages_field`, ChatML or the
  tokenizer's own jinja template with extra `sft`, loss on assistant turns
  only). **CPU**.
- Per-source loss in logs for mixes; cached evaluation sets with their own
  token budgets, evaluated during training.
- HTTP range responses that do not match the request are rejected instead
  of corrupting token or weight reads.

### Models and objectives

- Inkling2 Mini (looped mixture of experts) and its configs. **GPU
  (small)**: 20-step runs.
- Text-to-image diffusion transformer with a flow-matching objective and
  an image sampler (`torchure generate-image`). **GPU (small)**.
- Pretrained Qwen3 weights load from the Hub, a URL or a local directory
  without `transformers` (`torchure import`), optionally streaming only the
  needed byte ranges. `init_from` starts a run from them.
- Export to a Hugging Face directory (`torchure export --format hf`, extra
  `export`; causal Qwen3 only) and an lm-evaluation-harness entry point
  (`torchure eval-tasks`, extra `eval`).
- KV cache for chat on causal Qwen3 and Llama 3 (`--kv-cache`).
- Dense models share one decoder implementation; MFU figures were
  corrected (attention FLOPs had been double counted).

### Training

- Each launch writes a run record: `manifest.json` (config, code version,
  software, devices, data fingerprints) and JSONL metrics. W&B can be fed
  from those afterwards with `torchure sync-wandb`, so logging never
  blocks a step.
- Config errors are caught before anything is allocated: optimizer names
  and kwargs, step and batch counts, sequence-parallel dimensions.
- The WSD schedule no longer breaks at zero decay on the final step.

## 2026-11

### Parallelism

- FSDP (a from-scratch FSDP2) and HSDP on a device mesh, with DTensor-style
  placements. **GPU**: 4x H100 NVL and 2x8 H100 SXM
  (`notes/FSDP2_H100.md`, `notes/H100_SXM.md`).
- Tensor parallel with sequence parallel, alone and under FSDP. **GPU**
  (`notes/TP_H100.md`). Known problem: FSDP 2 x TP 2 with `sp_dim: seq`
  hung at 4B and has not been revisited.
- Expert parallel for the mixture-of-experts model. **GPU (small)**: short
  H100 runs in `notes/KIMI_MOE_H100.md`.
- Gradient bugs fixed in DDP and FSDP (parameters with missing grads).

### Checkpoints

- Sharded checkpoints, one file per shard, that load onto any other layout
  or rank count; async saves; a job that receives SIGTERM checkpoints
  before exiting. **GPU** for FSDP / DDP on one node; a shared filesystem
  across nodes is untested.
- `torchure export`: one plain `state_dict` from any checkpoint.

### Data

- A new loader with no `datasets` / `torchdata` dependency: streams jsonl,
  jsonl.zst / .gz, parquet and pre-tokenized shards from the Hub, HTTP or
  disk and tokenizes while training. **GPU** (`notes/DATA_LOADING.md`).
- Weighted mixes of several sources with schedules that change over
  training (`mixes/`, `notes/DATA_MIXING.md`).
- Document masking (`doc_mask`): no attention across packed documents.
  **GPU**.
- Image-caption sources for the VLM (extra `vision`).

### Models and objectives

- OLMo 3 (sliding-window attention) and a Kimi-style mixture of experts
  with linear attention. MoE: **GPU (small)**.
- Experimental: masked-diffusion LM with a sampler
  (`torchure generate-diffusion`), a looped transformer, a Qwen3 + SigLIP
  VLM. **GPU (small)**: DDP only; FSDP and TP for these are **CPU**.
- Models build on the meta device and are materialized after sharding.

### Training and tooling

- torch moved to 2.14 on the CUDA 13.2 index: about +22% tok/s on H100
  over CUDA 12 (`notes/TORCHTITAN_COMPARE.md`). Needs NVIDIA driver 580 or
  newer.
- Config files are validated against a schema, with `base` inheritance; an
  unknown key is an error that names the closest known key.
- Perplexity evaluation (`torchure eval`) and a text-continuation REPL
  (`torchure chat`).
- Weight decay, data shuffling by block, bf16 residual stream.
- MIT license.

## 2026-06 to 2026-10

- Qwen3 and Llama 3 models, autoregressive objective, bf16 autocast,
  blockwise `torch.compile`, fused linear + cross-entropy loss. **GPU**.
- Mesh and collectives (broadcast, all-gather, reduce-scatter, all-to-all)
  written on `torch.distributed` point-to-point and group calls, each
  tested against PyTorch's own.
- DDP with bucketed gradient all-reduce, gradient clipping and
  accumulation. **GPU**: H100, A6000, A40 (`notes/DDP.md`,
  `notes/H100_DDP.md`, `notes/A6000_DDP.md`).
- WSD and cosine LR schedules, AdamW (fused), seeding.
- Checkpoint and resume, including the dataloader position.
- W&B logging, the comm / compute overlap profiler, ruff and CI.
