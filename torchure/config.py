"""
train config: one json file, checked and completed before anything is built.

    config = load_config("configs/examples/qwen3_dense_climbmix.json")

- `"base": "other.json"` (path relative to the file) starts from another
  config and overrides it key by key, so a variant states only what differs.
  A variant's `mesh` replaces the whole base mesh. Changing `model.name`
  replaces the model block, so constructor options from another family do
  not leak into the new architecture. a config or base that is not where
  the path says is looked up by file name one directory down or across
  (`_locate`), so configs/x.json still finds configs/examples/x.json.
- every key is checked against SCHEMA. a key the schema doesn't know is an
  error naming the closest known key, instead of a silently ignored typo.
- optional keys get their defaults here, in one place. the trainer indexes
  the result directly.
- `validate(config, world_size)` holds the rules that need the launch's
  rank count; the trainer calls it before building anything.

the result is a plain dict (it is saved in checkpoints and sent to wandb).

    python -m torchure.config resolve <config.json> [--world-size N]
    python -m torchure.config validate <config.json>...
    python -m torchure.config reference > docs/config.md

`resolve` prints the merged config and what the trainer derives from it
(`derive`), `reference` the markdown reference of every key. the reference
is built from SCHEMA, the DOCS tables below it and the registries'
constructor signatures; tests/config.py fails when docs/config.md is stale
or a key used under configs/ is not in it.
"""

import argparse
import difflib
import inspect
import json
import math
import os
import sys

REQUIRED = object()   # the key must be given
FREE = object()       # a dict passed through as is (kwargs for something else)

SCHEMA = {
    "run_name": REQUIRED,
    "seed": 67,
    "model": {"name": REQUIRED, "config": FREE},
    # Low-rank adaptation: wrap target nn.Linear layers, freeze base weights.
    "lora": {
        "enabled": False,
        "r": 16,
        "alpha": 32.0,
        "dropout": 0.0,
        # leaf linear names to wrap; null = default attention + mlp projections
        "targets": None,
        # dtype for frozen base weights ("bfloat16" | "float16" | "float32" | null = as built)
        "base_dtype": None,
        # false: checkpoints save only trainable LoRA weights (default when init_from is set);
        # true: save full weights (default when init_from is unset)
        "save_base": None,
    },
    # Fresh optimizer, schedule and data. A later resume="auto" takes precedence.
    "init_from": {"checkpoint": None, "step": None, "hf": None},
    # axis sizes; see core/mesh.py build_mesh
    "mesh": FREE,
    # "ddp" | "fsdp": how the dp axes hold the model
    "parallelism": "ddp",
    # reduce_dtype: the dtype grads are all-reduced in ("float32" = as is)
    "ddp": {"bucket_mb": 25, "reduce_dtype": "float32"},
    # reshard_after_forward false keeps the gathered weights from forward to
    # backward: half the all_gathers for one gathered copy of the model in
    # memory (parallelism/fsdp2.py)
    "fsdp": {
        "param_dtype": "bfloat16",
        "reduce_dtype": "float32",
        "prefetch": 1,
        "reshard_after_forward": True,
    },
    "tp": {
        "vocab_parallel": True,
        "sequence_parallel": True,
        "sp_dim": "seq",
        "overlap": "none",
    },
    # layout: "zigzag" | "contiguous"; null = zigzag for causal attention,
    # contiguous for bidirectional (parallelism/context_parallel.py)
    "cp": {"layout": None, "flex": False},
    # schedule: "1f1b" | "gpipe" (parallelism/pipeline_parallel.py). the
    # microbatches are the step's: global_batch_size / (micro_batch_size x dp)
    "pp": {"schedule": "1f1b"},
    "compile": True,
    "compile_mode": "default",
    # false: the pytorch reference path of every hand-written kernel (kernels.py)
    "triton_kernels": True,
    "activation_checkpointing": False,
    # attend within documents only (flex attention, positions restart per
    # doc); documents are split at data.eos_token. supported by every
    # dense decoder (qwen3_dense, llama3, olmo3, looped)
    "doc_mask": False,
    "log_every": 10,
    "optimizer": {
        "name": REQUIRED,
        "config": FREE,
        "max_norm": None,
        "scheduler": FREE,
    },
    "objective": {"name": REQUIRED, "config": FREE},
    "data": {
        # exactly one of: `source`, one dataset (a location string, or
        # {"path", "files", "text_field", "image_field", "window_blocks"}, or a
        # conversation source: "messages_field" with "format", "chat_template",
        # "whole_conversations", "skip_invalid"; dataloader/chat.py),
        # or `mix`, a mix script over several (dataloader/{sources,mixture}.py,
        # notes/DATA_LOADING.md)
        "source": None,
        "mix": None,
        "replay": None,
        "tokenizer": REQUIRED,
        "eos_token": REQUIRED,
        "pad_token": REQUIRED,
        "seed": 42,
        "global_batch_size": REQUIRED,
        "micro_batch_size": REQUIRED,
        "seq_len": REQUIRED,
        # bytes per range request (token shards, jsonl), blocks per shuffle
        # window, windows downloading ahead of the current one, and the
        # threads that download / tokenize / decode
        "block_mb": 16,
        "window_blocks": 4,
        # Optional per-source, per-rank shuffle across streaming windows.
        "shuffle_buffer_rows": 0,
        "prefetch_windows": 2,
        "fetch_threads": 8,
        # > 0: that many processes fetch / tokenize / decode instead of the
        # threads, keeping the gil free for the training loop. worth it for
        # images (notes/DATA_LOADING.md) and conversations (notes/SFT_H100.md),
        # not for plain text, so null picks mixture.IMAGE_WORKERS,
        # mixture.CHAT_WORKERS and 0
        "workers": None,
    },
    "checkpointing": {
        "save_steps": REQUIRED,
        # null | "auto" | <step>
        "resume": None,
        "resume_scheduler": True,
        "resume_dataloader": True,
        "async_save": True,
        # complete checkpoints to keep; null keeps all
        "keep_last_n": None,
        # root dir for runs; null = <repo>/checkpoints
        "dir": None,
        # steps between stop checks (SIGTERM / non-finite); null = by wall time, below
        "stop_check_every": None,
        # seconds of wall time between stop checks; null = log points only
        "stop_check_seconds": 10.0,
    },
    # held-out loss during training: every `every` steps (null = off), the
    # objective's loss on `batches` microbatches per data rank from `source`
    # (same forms as data.source), the same batches every time. for the
    # masked diffusion objective that is its nll bound, with fixed noise
    "eval": {"every": None, "batches": 8, "source": None, "sources": FREE,
             "tokens": None, "seed": 1337},
    "wandb": {"enabled": False, "project": "torchure", "entity": None},
    # peak_tflops: dense bf16 peak of ONE device in TFLOP/s, for mfu (null = none logged)
    # profile_sync: cuda synchronize at every phase boundary (exact times, slower)
    "perf": {"peak_tflops": None, "profile_sync": False},
    # a log window whose loss exceeds spike_factor x the running mean (ema over
    # windows, after spike_warmup windows) is flagged; spike_factor null = off
    "monitor": {"spike_factor": 1.5, "spike_ema": 0.9, "spike_warmup": 5},
}


# what every SCHEMA key is: dotted path -> (type, meaning). the defaults stay
# in SCHEMA; `reference()` joins the two and refuses to run when they differ.
DOCS = {
    "run_name": ("string", "Names the checkpoint directory (`<checkpointing.dir>/<run_name>`) and the wandb run."),
    "seed": ("int", "Seed for weight init (offset per shard cell) and the objective's noise."),
    "model.name": ("string", "Architecture, a key of `MODEL_REGISTRY` (see [model.config](#modelconfig))."),
    "model.config": ("object", "Constructor options of that architecture, checked against its signature."),
    "lora.enabled": ("bool", "Wrap target linear layers with LoRA adapters (`models/lora.py`) and freeze all other weights."),
    "lora.r": ("int", "Adapter rank."),
    "lora.alpha": ("number", "LoRA scaling numerator (`delta` is scaled by `alpha / r`)."),
    "lora.dropout": ("number", "Dropout probability on the LoRA branch input, in `[0, 1)`."),
    "lora.targets": ("list of string or null", "Leaf `nn.Linear` attribute names to wrap; null = `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`."),
    "lora.base_dtype": ("string or null", "Dtype to store frozen base weights in (`bfloat16`, `float16`, `float32`, null = as built)."),
    "lora.save_base": ("bool or null", "Whether checkpoints include frozen base weights; null = false when `init_from` is set (adapter-only checkpoints) and true otherwise."),
    "init_from.checkpoint": ("string or null", "Run directory to load weights from, with a fresh optimizer, schedule and data stream. "
                             "A later `checkpointing.resume: \"auto\"` checkpoint takes precedence."),
    "init_from.step": ("int or null", "Step of `init_from.checkpoint` to load; null = its latest complete checkpoint."),
    "init_from.hf": ("string or null", "Pretrained weights: `hf://org/model[@revision]`, a local directory or an HTTPS `resolve` URL. "
                     "Not together with `init_from.checkpoint`; only for models with an HF importer."),
    "mesh": ("object", "Axis sizes of the device mesh; their product is the number of ranks to launch (see [mesh](#mesh))."),
    "parallelism": ("`\"ddp\"` or `\"fsdp\"`", "How the data parallel axes hold the model: replicated, or sharded over `dp_shard`."),
    "ddp.bucket_mb": ("number", "Gradients are all-reduced in buckets of about this many MiB."),
    "ddp.reduce_dtype": ("string", "Dtype gradients are all-reduced in: `float32` (as is), `bfloat16`, `float16`."),
    "fsdp.param_dtype": ("string or null", "Dtype the gathered weights are sent in (`bfloat16`, `float16`, `float32`, null = as stored)."),
    "fsdp.reduce_dtype": ("string or null", "Dtype gradients are reduce-scattered in."),
    "fsdp.prefetch": ("int", "How many units ahead FSDP starts gathering."),
    "fsdp.reshard_after_forward": ("bool", "False keeps the gathered weights from forward to backward: half the all-gathers "
                                   "for one gathered copy of the model in memory."),
    "tp.vocab_parallel": ("bool", "Shard the embedding and LM head by vocabulary rows."),
    "tp.sequence_parallel": ("bool", "Shard activations between TP regions along `tp.sp_dim` (models that support it)."),
    "tp.sp_dim": ("`\"seq\"` or `\"batch\"`", "The dimension sequence parallel shards. `batch` avoids copies but needs "
                  "`data.micro_batch_size` divisible by `mesh.tp`."),
    "tp.overlap": ("`\"none\"`, `\"backward\"` or `\"collective_matmul\"`", "Hide the sequence-parallel collectives behind matmuls "
                   "(`parallelism/tp_overlap.py`)."),
    "cp.layout": ("`\"zigzag\"`, `\"contiguous\"` or null", "How a sequence is cut across CP ranks; null = zigzag for causal "
                  "attention, contiguous for bidirectional."),
    "cp.flex": ("bool", "Fuse each ring block with compiled FlexAttention (CUDA); same as `--flex-cp`. Needs `mesh.cp > 1`."),
    "pp.schedule": ("`\"1f1b\"` or `\"gpipe\"`", "Pipeline schedule. The microbatches are the step's accumulation steps."),
    "compile": ("bool", "`torch.compile` each block's forward."),
    "compile_mode": ("string", "The `mode` passed to `torch.compile`."),
    "triton_kernels": ("bool", "Use the hand-written Triton kernels (fused loss, QK-norm + RoPE, KDA) on CUDA; false runs "
                       "the PyTorch code they replace, for debugging and A/B."),
    "activation_checkpointing": ("bool", "Recompute each block's activations in backward instead of storing them."),
    "doc_mask": ("bool", "Attend within documents only (positions restart per document); documents are split at "
                 "`data.eos_token`. Needs a model with document-mask support and causal attention."),
    "log_every": ("int", "Steps between metric flushes and console summaries (every step is still recorded)."),
    "optimizer.name": ("string", "A key of `OPTIMIZER_REGISTRY` (see [optimizer.config](#optimizerconfig))."),
    "optimizer.config": ("object", "Constructor options of the optimizer; `params` is supplied by the trainer."),
    "optimizer.max_norm": ("number or null", "Clip the global gradient norm to this; null measures without clipping."),
    "optimizer.scheduler": ("object", "`type`, `total_steps` and that scheduler's options (see [optimizer.scheduler](#optimizerscheduler))."),
    "objective.name": ("string", "A key of `OBJECTIVE_REGISTRY` (see [objective.config](#objectiveconfig))."),
    "objective.config": ("object", "Constructor options of the objective; `ignore_index` is filled in as -100."),
    "data.source": ("string, object or null", "One dataset: a location, or an object with `path` (see [sources](#source-objects)). "
                    "Exactly one of `data.source` and `data.mix`."),
    "data.mix": ("string or null", "A mix script: a Python file with `SOURCES` and `weights(step, total_steps)` "
                 "(`notes/DATA_MIXING.md`). Resolved against the working directory, then the config's directory, then the repo root."),
    "data.replay": ("object or null", "Train on a fixed token subset of `data.source`, cached and replayed in epochs "
                    "(see [data.replay](#datareplay))."),
    "data.tokenizer": ("string", "A `tokenizer.json` path or a Hub id `org/name[@revision]`."),
    "data.eos_token": ("string", "Token appended to every document; also the document boundary for `doc_mask`."),
    "data.pad_token": ("string", "Token that fills padded rows; its labels are ignored."),
    "data.seed": ("int", "Seed of the data order."),
    "data.global_batch_size": ("int", "Sequences per optimizer step, over all ranks."),
    "data.micro_batch_size": ("int", "Sequences per forward/backward on one data rank."),
    "data.seq_len": ("int", "Tokens per sequence."),
    "data.block_mb": ("number", "MiB per range request (token shards, jsonl)."),
    "data.window_blocks": ("int", "Blocks per shuffle window."),
    "data.shuffle_buffer_rows": ("int", "Per-source, per-rank row buffer that shuffles across streaming windows; 0 = off. Not with `data.replay`."),
    "data.prefetch_windows": ("int", "Windows downloading ahead of the current one."),
    "data.fetch_threads": ("int", "Threads that download, tokenize and decode."),
    "data.workers": ("int or null", "> 0: that many processes fetch / tokenize / decode instead of the threads. "
                     "null = 0 for text sources, 8 for image sources, 4 for conversation sources."),
    "checkpointing.save_steps": ("int", "Steps between checkpoints."),
    "checkpointing.resume": ("null, `\"auto\"` or int", "null starts fresh, `auto` resumes the latest complete checkpoint if any, an int that step."),
    "checkpointing.resume_scheduler": ("bool", "Restore the LR scheduler state; false for an intentional schedule change."),
    "checkpointing.resume_dataloader": ("bool", "Restore the data position; false to restart the data stream."),
    "checkpointing.async_save": ("bool", "Write checkpoints on a background thread."),
    "checkpointing.keep_last_n": ("int or null", "Complete checkpoints to keep; null keeps all."),
    "checkpointing.dir": ("string or null", "Root directory for runs; null = `<repo>/checkpoints`."),
    "checkpointing.stop_check_every": ("int or null", "Steps between stop checks (SIGTERM, non-finite loss); null = by wall time, see `stop_check_seconds`."),
    "checkpointing.stop_check_seconds": ("number or null", "Seconds of wall time between stop checks when `stop_check_every` is null; null = log points only."),
    "perf.peak_tflops": ("number or null", "Dense bf16 peak of one device in TFLOP/s, for the logged MFU; null = no MFU."),
    "perf.profile_sync": ("bool", "CUDA synchronize at every phase boundary: exact phase times, slower."),
    "monitor.spike_factor": ("number or null", "Flag a log window whose loss exceeds this factor times the running mean; null = off. Logs only."),
    "monitor.spike_ema": ("number", "Decay of the running mean of window losses."),
    "monitor.spike_warmup": ("int", "Log windows before spike flagging starts."),
    "eval.every": ("int or null", "Steps between held-out evaluations; null = off."),
    "eval.batches": ("int", "Microbatches per data rank per evaluation, when no token budget is set."),
    "eval.source": ("string, object or null", "One held-out source, reported as `eval/loss` (same forms as `data.source`)."),
    "eval.sources": ("object", "Name -> held-out source, each reported as `eval/<name>/loss`. An entry may add "
                     "`tokens`, `seed` and `block_mb` (see [sources](#source-objects)). Not together with `eval.source`."),
    "eval.tokens": ("int or null", "Fixed global token budget per evaluation source (text or conversations; no images), instead of `eval.batches`."),
    "eval.seed": ("int", "Seed that picks the token-budget evaluation subset."),
    "wandb.enabled": ("bool", "Log to wandb from rank 0."),
    "wandb.project": ("string", "wandb project."),
    "wandb.entity": ("string or null", "wandb entity."),
}

# mesh axes: the keys are core/mesh.py AXIS_ORDER plus the `dp` shorthand
MESH_DOCS = {
    "pp": "Pipeline parallel: the layers are cut into this many stages.",
    "dp_replicate": "Data parallel replicas of the whole model (or, under FSDP, of each shard: HSDP).",
    "dp_shard": "Data parallel ranks; under `parallelism: \"fsdp\"` the model is sharded over them.",
    "dp": "Shorthand for `dp_shard`; not together with `dp_replicate` / `dp_shard`.",
    "cp": "Context parallel: each sequence is split across this many ranks (ring attention).",
    "tp": "Tensor parallel: weights are split across this many ranks.",
    "ep": "Expert parallel: the MoE expert banks are split across this many ranks, each reading its own data.",
}

# a source object's keys: dataloader/sources.py SPEC_KEYS, defaults from SourceSpec
SOURCE_DOCS = {
    "path": "Location: a local file or directory, an `http(s)` URL to one file, `hf://datasets/org/name[@revision][/path]`, "
            "or a token-shard directory.",
    "files": "Glob over file paths relative to `path`, e.g. `data/train-*.parquet`.",
    "text_field": "Column / JSON field holding the text.",
    "image_field": "Column holding the image of an image-caption row (parquet; needs a model with a vision tower).",
    "messages_field": "Field holding a conversation (a list of `{role, content}`); assistant turns are supervised.",
    "window_blocks": "Blocks per shuffle window for this source; null = the source's default.",
    "format": "Message schema of a conversation source: `openai` (default) or `dolci`.",
    "chat_template": "`\"tokenizer\"` renders with the tokenizer repo's Jinja template, a path with that `.jinja` file; "
                     "unset = built-in ChatML.",
    "whole_conversations": "Never cut a conversation across rows; one longer than `seq_len` is dropped.",
    "skip_invalid": "Drop conversations that cannot be adapted or rendered instead of raising.",
}

# keys an eval.sources entry may add to a source object: (type, default, meaning)
EVAL_SOURCE_DOCS = {
    "tokens": ("int", "`eval.tokens`", "Token budget of this source."),
    "seed": ("int", "`eval.seed`", "Seed that picks this source's subset."),
    "block_mb": ("number", "`data.block_mb`", "MiB per range request when reading this source."),
}

# data.replay keys: (type, default, meaning). the validator rejects any other
REPLAY_DOCS = {
    "tokens": ("int", "required", "Size of the training subset in tokens; at least `data.seq_len`."),
    "subset_seed": ("int", "`data.seed`", "Seed that picks the subset."),
    "shuffle_seed": ("int", "`data.seed`", "Seed of the per-epoch order."),
    "shuffle_documents": ("bool", "false", "Reshuffle whole documents each epoch instead of packed rows."),
    "sample_blocks": ("int", "unset", "Draw the subset from this many blocks spread over the files, instead of a prefix."),
    "validation_tokens": ("int", "unset", "Also hold out a disjoint split of this many tokens, evaluated as `heldout`."),
    "validation_blocks": ("int", "unset", "As `sample_blocks`, for the held-out split; needs `validation_tokens`."),
    "split_seed": ("int", "2026", "Seed of the train / held-out document split; needs `validation_tokens`."),
    "cache_dir": ("string", "`~/.cache/torchure/replay`", "Where the tokenized subset is cached."),
}

# meanings of constructor options, by name (or `<block>.<name>` where one
# name means two things). the tables in the reference come from the
# constructors' signatures; this only adds the last column, and a name
# missing here is still listed (pointing at the class).
KWARG_DOCS = {
    "num_layers": "Transformer blocks.",
    "num_heads": "Attention heads.",
    "num_kv_heads": "Key/value heads (grouped-query attention).",
    "emb_dim": "Width of the residual stream.",
    "head_dim": "Width of one attention head.",
    "vocab_size": "Rows of the embedding and the LM head.",
    "ffn_dim": "Hidden width of the MLP; null (where allowed) = 8/3 x `emb_dim` rounded up to a multiple of 256.",
    "norm_eps": "Epsilon of the norms.",
    "causal": "Causal attention; false = bidirectional (for the masked-diffusion objective).",
    "sliding_window": "Attention window in tokens for the windowed layers.",
    "rope_base": "Base of the rotary position frequencies.",
    "rope_scaling": "Llama 3.1's scaled RoPE: `factor`, `low_freq_factor`, `high_freq_factor`, `original_max`; null = plain RoPE.",
    "tie_embeddings": "Share the token embedding with the LM head.",
    "prelude_layers": "Layers before the looped core.",
    "core_layers": "Layers in the looped core (shared across loops).",
    "num_loops": "Times the core is applied.",
    "coda_layers": "Layers after the looped core.",
    "image_token_id": "Id of the placeholder token that image features (or patches) replace.",
    "vision": "Options of the SigLIP vision tower.",
    "pixel_shuffle": "Merge r x r neighbouring patches into one image token.",
    "image_size": "Side of the square image in pixels.",
    "patch_size": "Side of a patch in pixels.",
    "time_dim": "Width of the timestep embedding (even).",
    "num_experts": "Experts per MoE layer; divisible by `mesh.ep`.",
    "experts_per_token": "Experts each token is routed to.",
    "router_bias_rate": "How far load balancing moves a router bias per optimizer step.",
    "checkpoint_kda": "Checkpoint only the KDA scans instead of whole blocks; use with `activation_checkpointing` off.",
    "block_size": "Layers per attention-residual block; the last of each is full attention.",
    "loop_start": "Layers [`loop_start`, `loop_end`) run `num_passes` times.",
    "loop_end": "See `loop_start`.",
    "num_passes": "Times the looped layers run.",
    "ignore_index": "Label id left out of the loss.",
    "fused_linear_ce": "Compute the head and the cross entropy in one chunked kernel, without materializing the logits.",
    "ce_chunk_size": "Tokens per chunk of the fused loss.",
    "mask_token_id": "Id of the mask token noised positions are replaced with.",
    "eps": "Lowest noise level: t ~ U(eps, 1).",
    "optimizer.eps": "Added to the denominator for numerical stability.",
    "cond_drop": "Probability a row's caption is replaced by `null_token_id` (classifier-free guidance).",
    "null_token_id": "Id that stands for the dropped caption.",
    "type": "A key of `SCHEDULER_REGISTRY`.",
    "total_steps": "Optimizer steps in the run; also the length of training.",
    "warmup_ratio": "Fraction of `total_steps` spent in linear warmup (at least one step).",
    "decay_ratio": "Fraction of `total_steps` at the end spent in linear decay to 0.",
    "min_lr_ratio": "The cosine decays to this fraction of the base LR.",
    "last_epoch": "Scheduler step to start from; leave unset (resume restores it).",
    "lr": "Base learning rate.",
    "weight_decay": "Applied to the weights of linear / embedding modules only (`optimizer/builder.py`).",
    "base": "Base update direction for `hyperball`: `\"muon\"` (MuonH) or `\"adam\"` (AdamH).",
    "momentum": "Momentum coefficient for matrix updates (or SGD).",
    "nesterov": "Use Nesterov momentum.",
    "ns_steps": "Newton-Schulz orthogonalization iterations.",
    "betas": "Adam moment coefficients.",
    "fused": "Use the fused CUDA implementation.",
    "shards": "Row-sharding layout supplied by `optimizer/builder.py` under FSDP.",
}

# constructor options that are themselves constructor options of another class
NESTED_KWARGS = {"qwen3_vl": {"vision": "torchure.models.vlm.siglip:SiglipVisionTower"}}

# where the builder's default differs from the constructor's
KWARG_DEFAULTS = {("optimizer", "weight_decay"): 0.0}


class ConfigError(ValueError):
    pass


# blocks an override replaces whole: merging two meshes key by key would
# keep axes the variant meant to drop
_WHOLE = ("mesh",)


def _merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`, dict by dict; anything else replaces."""
    out = dict(base)
    for key, value in override.items():
        different_model = key == "model" and isinstance(value, dict) and isinstance(out.get(key), dict) and (
            "name" in value and value["name"] != out.get(key, {}).get("name")
        )
        if (isinstance(value, dict) and isinstance(out.get(key), dict)
                and key not in _WHOLE and not different_model):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _locate(path: str) -> str:
    """
    `path`, or when nothing is there, the one file of that name in a
    directory below or beside where it should be. configs/ is split into
    examples/ and experiments/: this keeps `configs/x.json` on a command
    line, and a bare `"base": "x.json"` in a config kept elsewhere under
    configs/, pointing at the file wherever it now lives.
    """
    path = os.path.abspath(path)
    if os.path.isfile(path):
        return path
    parent, name = os.path.split(path)
    for root in (parent, os.path.dirname(parent)):
        dirs = sorted(os.listdir(root)) if os.path.isdir(root) else []
        found = [os.path.join(root, d, name) for d in dirs if os.path.isfile(os.path.join(root, d, name))]
        if len(found) > 1:
            raise ConfigError(f"no config at {path}, and more than one {name!r} nearby: {found}")
        if found:
            return found[0]
    return path  # open() reports it


def _chain(path: str, seen: tuple[str, ...] = ()) -> list[str]:
    """the files a config is made of, itself first, then its `base` chain."""
    path = _locate(path)
    if path in seen:
        raise ConfigError(f"config `base` cycle: {' -> '.join((*seen, path))}")
    with open(path) as f:
        base = json.load(f).get("base")
    if base is None:
        return [path]
    return [path, *_chain(os.path.join(os.path.dirname(path), base), (*seen, path))]


def _read(path: str) -> dict:
    """the json at `path` with its `base` chain resolved."""
    config: dict = {}
    for file in reversed(_chain(path)):
        with open(file) as f:
            override = json.load(f)
        override.pop("base", None)
        config = _merge(config, override)
    return config


def _find_mix(mix: str, config_path: str) -> str:
    """a relative data.mix: from the working directory, the config's, or the repo root."""
    if os.path.isabs(mix) or os.path.isfile(mix):
        return mix
    from torchure.utils import get_project_dir
    for root in (os.path.dirname(_locate(config_path)), get_project_dir()):
        if os.path.isfile(os.path.join(root, mix)):
            return os.path.join(root, mix)
    return mix


def _check(config: dict, schema: dict, where: str) -> dict:
    """`config` with defaults filled, or a ConfigError naming the problem."""
    if not isinstance(config, dict):
        raise ConfigError(f"{where or 'config'} must be an object, got {type(config).__name__}")
    for key in config:
        if key not in schema:
            close = difflib.get_close_matches(key, list(schema), n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise ConfigError(
                f"unknown config key {where + key!r}{hint} (known: {sorted(schema)})"
            )
    out = {}
    for key, spec in schema.items():
        if isinstance(spec, dict):
            out[key] = _check(config.get(key, {}), spec, f"{where}{key}.")
        elif key not in config:
            if spec is REQUIRED:
                raise ConfigError(f"missing required config key {where + key!r}")
            out[key] = {} if spec is FREE else spec
        else:
            if spec is FREE and not isinstance(config[key], dict):
                raise ConfigError(f"{where + key!r} must be an object")
            out[key] = config[key]
    return out


def _check_kwargs(fn, kwargs: dict, what: str) -> None:
    """every key of `kwargs` must be a parameter of `fn`."""
    params = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return
    names = [n for n in params if n != "self"]
    for key in kwargs:
        if key not in names:
            close = difflib.get_close_matches(key, names, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise ConfigError(f"{what} has no option {key!r}{hint} (options: {names})")
    missing = [
        n for n in names
        if params[n].default is inspect.Parameter.empty and n not in kwargs
    ]
    if missing:
        raise ConfigError(f"{what} is missing required option(s) {missing}")


def load_config(path: str) -> dict:
    config = _check(_read(path), SCHEMA, "")
    if isinstance(config["data"]["mix"], str):
        config["data"]["mix"] = _find_mix(config["data"]["mix"], path)

    # the free-form blocks are kwargs; check them against what takes them
    from torchure.models.builder import MODEL_REGISTRY
    from torchure.objectives.builder import OBJECTIVE_REGISTRY
    from torchure.optimizer.builder import OPTIMIZER_REGISTRY, SCHEDULER_REGISTRY

    name = config["model"]["name"]
    if name not in MODEL_REGISTRY:
        raise ConfigError(f"model {name!r} is not implemented; registry: {list(MODEL_REGISTRY)}")
    _check_kwargs(MODEL_REGISTRY[name].__init__, config["model"]["config"], f"model {name!r}")

    name = config["objective"]["name"]
    if name not in OBJECTIVE_REGISTRY:
        raise ConfigError(f"unknown objective {name!r}; registry: {list(OBJECTIVE_REGISTRY)}")
    _check_kwargs(
        OBJECTIVE_REGISTRY[name].__init__, config["objective"]["config"], f"objective {name!r}"
    )
    config["objective"]["config"].setdefault("ignore_index", -100)

    optimizer = config["optimizer"]
    name = optimizer["name"]
    if name not in OPTIMIZER_REGISTRY:
        raise ConfigError(f"unknown optimizer {name!r}; registry: {list(OPTIMIZER_REGISTRY)}")
    if "params" in optimizer["config"]:
        raise ConfigError("optimizer.config.params is supplied by the trainer")
    _check_kwargs(
        OPTIMIZER_REGISTRY[name].__init__, {"params": None, **optimizer["config"]},
        f"optimizer {name!r}",
    )
    scheduler = optimizer["scheduler"]
    if scheduler.get("type") not in SCHEDULER_REGISTRY:
        raise ConfigError(
            f"optimizer.scheduler.type {scheduler.get('type')!r}: "
            f"expected one of {list(SCHEDULER_REGISTRY)}"
        )
    if "total_steps" not in scheduler:
        raise ConfigError("optimizer.scheduler.total_steps is required")
    _check_kwargs(
        SCHEDULER_REGISTRY[scheduler["type"]].__init__,
        {k: v for k, v in scheduler.items() if k != "type"} | {"optimizer": None},
        f"scheduler {scheduler['type']!r}",
    )

    _check_values(config)
    return config


def _check_values(config: dict) -> None:
    def expect(ok: bool, message: str) -> None:
        if not ok:
            raise ConfigError(message)

    def positive(key: str, value) -> None:
        # json booleans are ints in python, but not valid step counts
        expect(type(value) is int and value > 0, f"{key} must be a positive integer, got {value!r}")

    positive("log_every", config["log_every"])
    positive("optimizer.scheduler.total_steps", config["optimizer"]["scheduler"]["total_steps"])
    expect(config["parallelism"] in ("ddp", "fsdp"),
           f"parallelism {config['parallelism']!r}: expected 'ddp' or 'fsdp'")
    expect(config["tp"]["sp_dim"] in ("seq", "batch"),
           f"tp.sp_dim {config['tp']['sp_dim']!r}: expected 'seq' or 'batch'")
    expect(config["cp"]["layout"] in (None, "zigzag", "contiguous"),
           f"cp.layout {config['cp']['layout']!r}: expected null, 'zigzag' or 'contiguous'")
    expect(type(config["triton_kernels"]) is bool, "triton_kernels must be a boolean")
    expect(type(config["cp"]["flex"]) is bool, "cp.flex must be a boolean")
    expect(not config["cp"]["flex"] or config["mesh"].get("cp", 1) > 1,
           "cp.flex requires mesh.cp > 1")
    expect(config["pp"]["schedule"] in ("1f1b", "gpipe"),
           f"pp.schedule {config['pp']['schedule']!r}: expected '1f1b' or 'gpipe'")
    if config["optimizer"]["name"] == "hyperball":
        base = config["optimizer"]["config"].get("base", "muon")
        expect(base in ("muon", "adam"),
               f"optimizer.config.base {base!r}: expected 'muon' or 'adam'")
    ckpt = config["checkpointing"]
    init = config["init_from"]
    lora = config["lora"]
    expect(type(lora["enabled"]) is bool, "lora.enabled must be a boolean")
    positive("lora.r", lora["r"])
    number = lambda v: type(v) in (int, float)  # noqa: E731
    expect(number(lora["alpha"]) and lora["alpha"] > 0, "lora.alpha must be a positive number")
    expect(number(lora["dropout"]) and 0 <= lora["dropout"] < 1, "lora.dropout must be in [0, 1)")
    expect(
        lora["targets"] is None or (
            isinstance(lora["targets"], list) and bool(lora["targets"])
            and all(isinstance(t, str) and bool(t) for t in lora["targets"])
        ),
        "lora.targets must be null or a nonempty list of module names",
    )
    expect(
        lora["base_dtype"] in (None, "float32", "bfloat16", "float16"),
        f"lora.base_dtype {lora['base_dtype']!r}: expected null, 'float32', 'bfloat16' or 'float16'",
    )
    expect(lora["save_base"] is None or type(lora["save_base"]) is bool,
           "lora.save_base must be null or a boolean")
    expect(not (init["checkpoint"] and init["hf"]), "init_from needs checkpoint or hf, not both")
    for key in ("checkpoint", "hf"):
        expect(init[key] is None or isinstance(init[key], str) and bool(init[key]),
               f"init_from.{key} must be a nonempty location string")
    expect(init["step"] is None or (
        init["checkpoint"] and type(init["step"]) is int and init["step"] >= 0
    ), "init_from.step requires init_from.checkpoint and a nonnegative integer")
    if lora["enabled"] and lora["save_base"] is False:
        expect(
            bool(init["hf"] or init["checkpoint"]),
            "lora.save_base=false requires init_from.hf or init_from.checkpoint so resume can reload base weights",
        )
    if init["hf"]:
        from torchure.models.hf_import import IMPORTERS
        expect(config["model"]["name"] in IMPORTERS,
               f"HF initialization is unsupported for {config['model']['name']!r}")
    positive("checkpointing.save_steps", ckpt["save_steps"])
    expect(ckpt["resume"] in (None, "auto") or
           (type(ckpt["resume"]) is int and ckpt["resume"] >= 0),
           f"checkpointing.resume {ckpt['resume']!r}: expected null, 'auto' or a step")
    for key in ("keep_last_n", "stop_check_every"):
        if ckpt[key] is not None:
            positive(f"checkpointing.{key}", ckpt[key])
    expect(ckpt["stop_check_seconds"] is None or number(ckpt["stop_check_seconds"]) and ckpt["stop_check_seconds"] > 0,
           "checkpointing.stop_check_seconds must be null or a positive number")
    perf, monitor = config["perf"], config["monitor"]
    expect(perf["peak_tflops"] is None or number(perf["peak_tflops"]) and perf["peak_tflops"] > 0,
           "perf.peak_tflops must be null or a positive number")
    expect(isinstance(perf["profile_sync"], bool), "perf.profile_sync must be a boolean")
    expect(monitor["spike_factor"] is None or number(monitor["spike_factor"]) and monitor["spike_factor"] > 1,
           "monitor.spike_factor must be null or greater than 1")
    expect(number(monitor["spike_ema"]) and 0 < monitor["spike_ema"] < 1, "monitor.spike_ema must be in (0, 1)")
    expect(type(monitor["spike_warmup"]) is int and monitor["spike_warmup"] >= 0,
           "monitor.spike_warmup must be a nonnegative integer")
    ev = config["eval"]
    if ev["every"] is not None:
        positive("eval.every", ev["every"])
    positive("eval.batches", ev["batches"])
    data = config["data"]
    positive("data.seq_len", data["seq_len"])
    if ev["tokens"] is not None:
        positive("eval.tokens", ev["tokens"])
        expect(ev["tokens"] >= data["seq_len"], "eval.tokens needs at least one sequence")
    expect(type(ev["seed"]) is int and ev["seed"] >= 0, "eval.seed must be a nonnegative int")
    expect(not (ev["source"] is not None and ev["sources"]),
           "choose eval.source or eval.sources, not both")
    external = ev["sources"] if ev["source"] is None else {"default": ev["source"]}
    for name, source in external.items():
        expect(isinstance(name, str) and name and
               all(c.isalnum() or c in "_-" for c in name),
               f"eval.sources name {name!r}: use letters, numbers, underscores or hyphens")
        expect(isinstance(source, str) or isinstance(source, dict) and "path" in source,
               f"eval.sources.{name} needs a source location or object with `path`")
        spec = source if isinstance(source, dict) else {}
        if ev["tokens"] is not None or spec.keys() & {"tokens", "seed", "block_mb"}:
            budget = spec.get("tokens", ev["tokens"])
            positive(f"eval.sources.{name}.tokens", budget)
            expect(budget >= data["seq_len"], f"eval.sources.{name} needs at least one sequence")
            seed = spec.get("seed", ev["seed"])
            expect(type(seed) is int and seed >= 0, f"eval.sources.{name}.seed needs a nonnegative int")
            if "block_mb" in spec:
                expect(type(spec["block_mb"]) in (int, float) and spec["block_mb"] > 0,
                       f"eval.sources.{name}.block_mb must be positive")
            expect(not (spec.get("image_field") or spec.get("whole_conversations")),
                   "token-budget evaluation doesn't support image sources or whole_conversations")
    for key in ("global_batch_size", "micro_batch_size", "window_blocks", "fetch_threads"):
        positive(f"data.{key}", data[key])
    expect((data["source"] is None) != (data["mix"] is None),
           "data needs exactly one of `source` (one dataset) or `mix` (a mix script)")
    expect(data["source"] is None or isinstance(data["source"], (str, dict)),
           "data.source must be a location string or an object with `path`")
    replay = data["replay"]
    buffer_rows = data["shuffle_buffer_rows"]
    expect(type(buffer_rows) is int and buffer_rows >= 0,
           "data.shuffle_buffer_rows must be a nonnegative integer")
    expect(not (replay is not None and buffer_rows),
           "data.shuffle_buffer_rows is for streaming, not data.replay")
    if replay is not None:
        expect(isinstance(replay, dict), "data.replay must be an object")
        unknown = replay.keys() - REPLAY_DOCS.keys()
        expect(not unknown, f"unknown data.replay keys: {sorted(unknown)}")
        source = data["source"]
        expect(source is not None and not (isinstance(source, dict) and
               (source.get("image_field") or source.get("whole_conversations"))),
               "data.replay requires one text or conversation source (no images, no whole_conversations)")
        positive("data.replay.tokens", replay.get("tokens"))
        expect(isinstance(replay.get("shuffle_documents", False), bool),
               "data.replay.shuffle_documents must be a boolean")
        for key in ("sample_blocks", "validation_blocks"):
            if key in replay:
                positive(f"data.replay.{key}", replay[key])
        if "validation_blocks" in replay:
            expect("validation_tokens" in replay, "validation_blocks requires validation_tokens")
        if "validation_tokens" in replay:
            positive("data.replay.validation_tokens", replay["validation_tokens"])
            expect(replay["validation_tokens"] >= data["seq_len"],
                   "data.replay.validation_tokens needs at least one sequence")
            expect("heldout" not in external, "heldout is reserved for the replay validation split")
        if "split_seed" in replay:
            expect("validation_tokens" in replay, "split_seed requires validation_tokens")
            expect(type(replay["split_seed"]) is int and replay["split_seed"] >= 0,
                   "data.replay.split_seed must be a nonnegative int")
        expect(replay["tokens"] >= data["seq_len"], "data.replay needs at least one sequence")
        for key in ("subset_seed", "shuffle_seed"):
            seed = replay.get(key, data["seed"])
            expect(type(seed) is int and seed >= 0, f"data.replay.{key} must be a nonnegative int")
        cache = replay.get("cache_dir", "~/.cache/torchure/replay")
        expect(isinstance(cache, str) and bool(cache), "data.replay.cache_dir needs a path")
        expect(type(data["block_mb"]) in (int, float) and data["block_mb"] > 0,
               "data.block_mb must be positive")
    expect(ev["every"] is None or external or (replay or {}).get("validation_tokens"),
           "eval.every needs eval.source, eval.sources or data.replay.validation_tokens")
    expect(data["mix"] is None or os.path.isfile(data["mix"]),
           f"data.mix {data['mix']!r}: no such file")
    expect(data["global_batch_size"] % data["micro_batch_size"] == 0,
           f"data.global_batch_size {data['global_batch_size']} must be a multiple of "
           f"data.micro_batch_size {data['micro_batch_size']}")
    for axis, size in config["mesh"].items():
        positive(f"mesh.{axis}", size)


# compositions the validator refuses on purpose, with the reason: name ->
# (what, message). nothing here is planned work; the reference prints them.
REFUSED = {
    "cp+ep": (
        "`mesh.cp > 1` with `mesh.ep > 1`",
        "context parallel with expert parallel (mesh.cp > 1 and mesh.ep > 1) is unsupported: "
        "neither MoE model can run ring attention (kimi_k31's KDA is a recurrence along the "
        "sequence; inkling2_mini needs a relative position bias the ring kernel lacks and its "
        "short convolutions read the tokens before a chunk), "
        "and the mesh builds its grad-sync axes for cp or for ep, never both",
    ),
    "pp+ep": (
        "`mesh.pp > 1` with `mesh.ep > 1`",
        "pipeline parallel with expert parallel (mesh.pp > 1 and mesh.ep > 1) is unsupported: "
        "the MoE models have no pipeline plan (a kimi_k31 / inkling2_mini block reads every "
        "earlier block group's output, and a stage boundary carries one tensor per microbatch)",
    ),
    "pp+objective": (
        "`mesh.pp > 1` with an objective other than `AR`",
        "pipeline parallel (mesh.pp > 1) is unsupported with objective {name!r}, only with 'AR': "
        "the objective runs on the last stage alone, so the noise masked_diffusion puts on the "
        "inputs would never reach the embedding on stage 0 (earlier stages run the model on the "
        "clean input_ids), and flow_matching's model has no pipeline plan",
    ),
    "lora+tp": (
        "`lora.enabled: true` with `mesh.tp > 1`",
        "LoRA with tensor parallel (mesh.tp > 1) is unsupported: tensor parallel shards plain "
        "nn.Linear weights directly and does not shard low-rank adapter matrices",
    ),
}


def validate(config: dict, world_size: int) -> None:
    """
    the rules that depend on how many ranks were launched. everything here
    would otherwise surface as a hang or a shape error at step 0.
    """
    from torchure.core.mesh import AXIS_ORDER
    from torchure.models.builder import MODEL_REGISTRY

    def expect(ok: bool, message: str) -> None:
        if not ok:
            raise ConfigError(message)

    mesh = dict(config["mesh"])
    expect(not ("dp" in mesh and ("dp_replicate" in mesh or "dp_shard" in mesh)),
           f"mesh {mesh}: `dp` is shorthand for `dp_shard`; don't mix it with the explicit axes")
    if "dp" in mesh:
        mesh["dp_shard"] = mesh.pop("dp")
    name = config["model"]["name"]
    model = MODEL_REGISTRY[name]
    for axis, size in mesh.items():
        expect(axis in AXIS_ORDER, f"unknown mesh axis {axis!r}; expected one of {AXIS_ORDER}")
        if size > 1 and axis not in ("dp_shard", "dp_replicate"):
            expect(axis in model.parallel_axes, f"model {name!r} does not support mesh.{axis}")
    if config["doc_mask"]:
        expect(model.supports_doc_mask, f"model {name!r} does not support doc_mask")
        if not config["model"]["config"].get("causal", True):
            expect(config["objective"]["name"] == "masked_diffusion",
                   "doc_mask with causal: false needs the masked_diffusion objective")
            expect(mesh.get("cp", 1) == 1,
                   "doc_mask with causal: false does not support context parallel")
    ranks = math.prod(mesh.values())
    expect(ranks == world_size,
           f"mesh {config['mesh']} needs {ranks} ranks, but {world_size} were launched")

    tp, ep = mesh.get("tp", 1), mesh.get("ep", 1)
    cp, pp = mesh.get("cp", 1), mesh.get("pp", 1)
    expect(not (config["lora"]["enabled"] and tp > 1), REFUSED["lora+tp"][1])
    expect(config["parallelism"] != "fsdp" or mesh.get("dp_shard", 1) > 1,
           "parallelism 'fsdp' needs mesh.dp_shard > 1; use 'ddp' for pure replication")
    expect(cp == 1 or ep == 1, REFUSED["cp+ep"][1])
    model_cfg = config["model"]["config"]
    if cp > 1:
        layout = config["cp"]["layout"] or ("zigzag" if model_cfg.get("causal", True) else "contiguous")
        chunks = 2 * cp if layout == "zigzag" else cp
        seq_len = config["data"]["seq_len"]
        expect(seq_len % chunks == 0,
               f"cp.layout {layout!r} at mesh.cp {cp} needs data.seq_len {seq_len} "
               f"divisible by {chunks}")
    if pp > 1:
        expect(ep == 1, REFUSED["pp+ep"][1])
        objective = config["objective"]["name"]
        expect(objective == "AR", REFUSED["pp+objective"][1].format(name=objective))
        layers = model_cfg.get("num_layers")
        expect(layers is None or layers >= pp,
               f"mesh.pp {pp} needs at least {pp} model layers, got {layers}")

    data = config["data"]
    data_ranks = mesh.get("dp_replicate", 1) * mesh.get("dp_shard", 1) * ep
    per_backward = data["micro_batch_size"] * data_ranks
    expect(data["global_batch_size"] % per_backward == 0,
           f"data.global_batch_size {data['global_batch_size']} must be divisible by "
           f"micro_batch_size {data['micro_batch_size']} x {data_ranks} data ranks = {per_backward}")
    if tp > 1 and model.sequence_parallel(config["tp"]):
        if config["tp"]["sp_dim"] == "seq":
            local_seq = data["seq_len"] // cp
            expect(local_seq % tp == 0,
                   f"sequence parallel needs data.seq_len / cp = {local_seq} divisible by tp {tp}")
        else:
            expect(data["micro_batch_size"] % tp == 0,
                   f"tp.sp_dim 'batch' needs data.micro_batch_size divisible by tp {tp}")
    if ep > 1:
        experts = config["model"]["config"].get("num_experts")
        expect(experts is None or experts % ep == 0,
               f"model num_experts {experts} must be divisible by mesh.ep {ep}")


def mesh_sizes(config: dict) -> dict[str, int]:
    """every axis of core/mesh.py AXIS_ORDER with its size (1 when absent); `dp` read as `dp_shard`."""
    from torchure.core.mesh import AXIS_ORDER

    spec = dict(config["mesh"])
    if "dp" in spec and "dp_shard" not in spec:
        spec["dp_shard"] = spec.pop("dp")
    return {axis: spec.get(axis, 1) for axis in AXIS_ORDER}


def required_world_size(config: dict) -> int:
    """the number of ranks the config's mesh needs."""
    return math.prod(config["mesh"].values())


def derive(config: dict) -> dict:
    """
    what the trainer computes from a loaded (and validated) config before
    step 0, as plain numbers: the derived mesh axes (core/mesh.py
    build_mesh), the step's accumulation and token counts (train/trainer.py)
    and the sizes each parallelism leaves on a rank.
    """
    from torchure.dataloader.replay import eval_sources
    from torchure.models.builder import MODEL_REGISTRY
    from torchure.utils import checkpoint_dir

    sizes = mesh_sizes(config)
    cp, tp, ep, pp = sizes["cp"], sizes["tp"], sizes["ep"], sizes["pp"]
    replicas = sizes["dp_replicate"] * sizes["dp_shard"]
    # build_mesh: the ranks that read their own data. ep ranks do, cp and tp
    # and pp ranks share a batch
    data_ranks = replicas * ep
    axes = {"dp": data_ranks}
    if cp > 1:
        axes |= {"dp_cp": replicas * cp, "dp_replicate_cp": sizes["dp_replicate"] * cp}
    elif ep > 1:
        axes |= {"dp_expert": replicas, "dp_replicate_ep": sizes["dp_replicate"] * ep}

    data = config["data"]
    seq_len, micro, batch = data["seq_len"], data["micro_batch_size"], data["global_batch_size"]
    accumulation = batch // (micro * data_ranks)
    scheduler = config["optimizer"]["scheduler"]
    total_steps = scheduler["total_steps"]
    tokens_per_step = seq_len * batch
    out = {
        "world_size": math.prod(sizes.values()),
        # what build_mesh keeps: size-1 axes are dropped, except the dp ones
        "mesh_axes": {a: n for a, n in sizes.items() if n > 1 or a in ("dp_replicate", "dp_shard")},
        "derived_axes": axes,
        "data_ranks": data_ranks,
        "grad_sync_axis": "dp_cp" if cp > 1 else "dp",
        "sequences_per_backward": micro * data_ranks,
        "grad_accumulation_steps": accumulation,
        "tokens_per_microbatch": micro * seq_len,
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "total_training_tokens": tokens_per_step * total_steps,
    }
    if "warmup_ratio" in scheduler:
        out["warmup_steps"] = max(1, round(total_steps * scheduler["warmup_ratio"]))
    if scheduler.get("decay_ratio"):
        out["decay_starts_at_step"] = math.ceil(round(total_steps * (1 - scheduler["decay_ratio"]), 6))

    local_batch, local_seq = micro, seq_len
    if cp > 1:
        causal = config["model"]["config"].get("causal", True)
        out["cp_layout"] = config["cp"]["layout"] or ("zigzag" if causal else "contiguous")
        local_seq //= cp
    if tp > 1 and MODEL_REGISTRY[config["model"]["name"]].sequence_parallel(config["tp"]):
        # between tp regions; inside one a rank holds the cp-local sequence
        if config["tp"]["sp_dim"] == "batch":
            local_batch //= tp
        else:
            local_seq //= tp
    if cp > 1 or tp > 1:
        out["rank_local_batch_x_seq"] = [local_batch, local_seq]
    if pp > 1:
        # a stage idles (p - 1) of every (m + p - 1) slots
        out["pp_microbatches"] = accumulation
        out["pp_bubble_fraction"] = round((pp - 1) / (accumulation + pp - 1), 4)

    ckpt = config["checkpointing"]
    out["checkpoint_dir"] = checkpoint_dir(config)
    out["checkpoints_in_run"] = total_steps // ckpt["save_steps"]
    out["stop_check_every"] = ckpt["stop_check_every"] or (
        f"by wall time, every {ckpt['stop_check_seconds']} s" if ckpt["stop_check_seconds"] else config["log_every"])
    replay = data["replay"]
    if replay:
        out["replay_epochs"] = round(tokens_per_step * total_steps / replay["tokens"], 3)
    ev = config["eval"]
    if ev["every"]:
        tokens = {}
        for name, source in eval_sources(config).items():
            budget = source.get("tokens", ev["tokens"]) if isinstance(source, dict) else ev["tokens"]
            if source is None:  # the replay split
                budget = min(budget or replay["validation_tokens"], replay["validation_tokens"])
            tokens[name] = budget if budget is not None else ev["batches"] * micro * data_ranks * seq_len
        out["eval_tokens_per_source"] = tokens
        out["evaluations_in_run"] = total_steps // ev["every"]
    return out


def _leaves(schema: dict, where: str = ""):
    """(dotted path, default) of every SCHEMA key that is not a block."""
    for key, spec in schema.items():
        if isinstance(spec, dict):
            yield from _leaves(spec, f"{where}{key}.")
        else:
            yield where + key, spec


def _show(value) -> str:
    """a default as the json a config would hold."""
    if value is REQUIRED:
        return "required"
    if value is FREE:
        return "`{}`"
    if value is inspect.Parameter.empty:
        return "required"
    return f"`{json.dumps(list(value) if isinstance(value, tuple) else value)}`"


def _hint(hint) -> str:
    """a type annotation as the reference shows it."""
    if hint in ("", None):
        return ""
    hint = hint.__name__ if isinstance(hint, type) else str(hint)
    return f"`{ {'tuple': 'list'}.get(hint, hint) }`"


def _kwargs(cls, block: str, skip: tuple[str, ...] = ()) -> dict[str, tuple[str, str]]:
    """a registry class's constructor options: name -> (type, default)."""
    out = {}
    for name, param in inspect.signature(cls.__init__).parameters.items():
        if name == "self" or name in skip or param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
            continue
        default = KWARG_DEFAULTS.get((block, name), param.default)
        hint = param.annotation
        if hint is param.empty or cls.__module__.startswith("torch."):
            # torch's own hints change between releases; the names don't
            hint = type(default) if default is not None and default is not param.empty else ""
        out[name] = (_hint(hint), _show(default))
    return out


def _nested(model: str, option: str):
    """the class whose constructor options `model.config.<option>` holds, or None."""
    target = NESTED_KWARGS.get(model, {}).get(option)
    if target is None:
        return None
    import importlib
    module, name = target.split(":")
    return getattr(importlib.import_module(module), name)


def undocumented(config: dict) -> list[str]:
    """
    the key paths of `config` (a load_config result, or a raw file's dict
    with model / objective / optimizer names present) that the reference has
    no row for. [] is what tests/config.py asserts of every file in configs/.
    """
    from torchure.dataloader.sources import SPEC_KEYS
    from torchure.models.builder import MODEL_REGISTRY
    from torchure.objectives.builder import OBJECTIVE_REGISTRY
    from torchure.optimizer.builder import OPTIMIZER_REGISTRY, SCHEDULER_REGISTRY

    missing = []

    def check(block: dict, known, where: str) -> None:
        missing.extend(f"{where}{key}" for key in block if key not in known)

    def source(value, where: str, extra=()) -> None:
        if isinstance(value, dict):
            check(value, {*SPEC_KEYS, *extra} & {*SOURCE_DOCS, *extra}, where)

    def walk(block: dict, schema: dict, where: str) -> None:
        for key, value in block.items():
            path = where + key
            if isinstance(schema.get(key), dict) and isinstance(value, dict):
                walk(value, schema[key], path + ".")
            elif path not in DOCS:
                missing.append(path)

    walk({k: v for k, v in config.items() if k != "base"}, SCHEMA, "")
    check(config.get("mesh", {}), MESH_DOCS, "mesh.")
    data, ev = config.get("data", {}), config.get("eval", {})
    source(data.get("source"), "data.source.")
    check(data.get("replay") or {}, REPLAY_DOCS, "data.replay.")
    source(ev.get("source"), "eval.source.")
    for name, value in (ev.get("sources") or {}).items():
        source(value, f"eval.sources.{name}.", EVAL_SOURCE_DOCS)
    model = config.get("model", {})
    if model.get("name") in MODEL_REGISTRY:
        options = model.get("config", {})
        check(options, _kwargs(MODEL_REGISTRY[model["name"]], "model"), "model.config.")
        for option, value in options.items():
            cls = _nested(model["name"], option)
            if cls is not None and isinstance(value, dict):
                check(value, _kwargs(cls, "model"), f"model.config.{option}.")
    objective = config.get("objective", {})
    if objective.get("name") in OBJECTIVE_REGISTRY:
        check(objective.get("config", {}), _kwargs(OBJECTIVE_REGISTRY[objective["name"]], "objective"),
              "objective.config.")
    optimizer = config.get("optimizer", {})
    if optimizer.get("name") in OPTIMIZER_REGISTRY:
        check(optimizer.get("config", {}), _kwargs(OPTIMIZER_REGISTRY[optimizer["name"]], "optimizer"),
              "optimizer.config.")
    scheduler = optimizer.get("scheduler", {})
    if scheduler.get("type") in SCHEDULER_REGISTRY:
        check(scheduler, {"type", *_kwargs(SCHEDULER_REGISTRY[scheduler["type"]], "scheduler")},
              "optimizer.scheduler.")
    return missing


_INTRO = """\
# Config reference

<!-- generated by `python -m torchure.config reference`; do not edit by hand.
     tests/config.py fails when this file differs from the generator's output. -->

A run is one JSON file, checked and completed by `torchure/config.py` before
anything is built. This page lists every key. To see what a particular file
resolves to, and what the trainer derives from it:

```bash
python -m torchure.config resolve configs/examples/qwen3_dense_climbmix_ddp.json
python -m torchure.config validate configs/examples/*.json configs/experiments/*.json
python -m torchure.config reference > docs/config.md     # regenerate this page
```

## Files and inheritance

- `configs/examples/` holds the configs a new user should start from;
  `configs/experiments/` the hardware-specific and one-off ones.
- `"base": "other.json"` starts from another config and overrides it key by
  key, so a variant states only what differs. The path is relative to the
  file that names it (not to the working directory); an absolute path works
  too. Two exceptions to key-by-key merging: a variant's `mesh` replaces the
  base's whole mesh, and changing `model.name` replaces the whole model block.
- A config (or a base) that is not at the path given is looked up by file
  name in the subdirectories of that directory, then in its sibling
  directories. So `configs/qwen3_dense_climbmix.json` still loads
  `configs/examples/qwen3_dense_climbmix.json`, and a config kept directly
  under `configs/` can name a base in either subdirectory by bare file name.
  Two files of that name is an error.
- `data.mix` is a path to a Python file. A relative one is looked up from the
  working directory, then the config's directory, then the repo root.
- Unknown keys are errors that name the closest known key. Optional keys get
  the defaults below.
"""

_RULES = """\
## Composition and divisibility rules

`validate` (run by `resolve`, by `validate` and by the trainer before it
builds anything) enforces these.

Mesh:

- The product of the `mesh` sizes equals the number of ranks launched.
- Axes are {axes}.
  `dp` is shorthand for `dp_shard` and cannot be combined with
  `dp_replicate` / `dp_shard`. Every size is a positive integer.
- An axis other than the data parallel ones may exceed 1 only if the model
  supports it (table below).
- `parallelism: "fsdp"` needs `dp_shard > 1`; pure replication is `"ddp"`.

Batch and sequence:

- `data.global_batch_size` is a multiple of `data.micro_batch_size`, and of
  `micro_batch_size x data ranks`, where data ranks = `dp_replicate x
  dp_shard x ep`. The quotient is the number of gradient accumulation steps
  (under `pp`, the pipeline's microbatches).
- `mesh.cp > 1`: `data.seq_len` is divisible by `2 x cp` for the `zigzag`
  layout (the default for causal attention) and by `cp` for `contiguous`.
- `mesh.tp > 1` with sequence parallel (`tp.sequence_parallel` on a model
  that supports it): `tp.sp_dim: "seq"` needs `seq_len / cp` divisible by
  `tp`; `"batch"` needs `data.micro_batch_size` divisible by `tp`.
- `mesh.ep > 1`: the model's `num_experts` is divisible by `ep`.
- `mesh.pp > 1`: the model has at least `pp` layers (`num_layers`).

Other combinations:

- `doc_mask` needs a model with document-mask support and causal attention.
- `cp.flex` needs `mesh.cp > 1`.
- Exactly one of `data.source` and `data.mix`; `data.mix` must exist.
- `data.replay` needs one plain-text `data.source` (no images or
  conversations) and excludes `data.shuffle_buffer_rows`.
- `eval.every` needs `eval.source`, `eval.sources` or
  `data.replay.validation_tokens`; `eval.source` and `eval.sources` exclude
  each other; token-budget evaluation is plain text only; the name `heldout`
  is reserved for the replay split.
- `init_from.checkpoint` and `init_from.hf` exclude each other;
  `init_from.step` needs `init_from.checkpoint`; `init_from.hf` needs a model
  with an HF importer ({importers}).
"""

_REFUSED = """\
### Compositions that are refused

These are not planned work: the validator rejects them, with the message
shown, because the code underneath cannot run them.
"""

_DERIVED = """\
## Derived values

`python -m torchure.config resolve <config.json> [--world-size N] [--json]`
prints the merged config with defaults filled in, then what the trainer
derives from it. Without `--world-size` the config is validated against the
world size its own mesh needs.

| value | how it is derived |
|---|---|
| `world_size` | product of the mesh sizes: the ranks to launch |
| `mesh_axes` | the axes the mesh is built with (size-1 axes dropped, except the data parallel ones) |
| `derived_axes` | `dp` = `dp_replicate x dp_shard` (`x ep` under expert parallel): the ranks that read their own data. With `cp`: `dp_cp`, `dp_replicate_cp`. With `ep`: `dp_expert`, `dp_replicate_ep` |
| `grad_sync_axis` | the axis gradients and losses are averaged over: `dp_cp` under context parallel, else `dp` |
| `sequences_per_backward` | `micro_batch_size x data_ranks` |
| `grad_accumulation_steps` | `global_batch_size / sequences_per_backward` |
| `tokens_per_microbatch` | `micro_batch_size x seq_len` |
| `tokens_per_step` | `global_batch_size x seq_len` (sequence positions, padding included) |
| `total_training_tokens` | `tokens_per_step x optimizer.scheduler.total_steps` |
| `warmup_steps`, `decay_starts_at_step` | `max(1, round(total_steps x warmup_ratio))`; first step of the `wsd` decay |
| `cp_layout`, `rank_local_batch_x_seq` | the resolved ring layout; the (batch, sequence) one rank holds after `cp` and sequence parallel |
| `pp_microbatches`, `pp_bubble_fraction` | the accumulation steps; `(pp - 1) / (microbatches + pp - 1)` |
| `checkpoint_dir`, `checkpoints_in_run`, `stop_check_every` | `<checkpointing.dir>/<run_name>`; `total_steps / save_steps`; the SIGTERM check interval |
| `replay_epochs` | `total_training_tokens / data.replay.tokens` |
| `eval_tokens_per_source`, `evaluations_in_run` | the token budget, or `eval.batches x micro_batch_size x data_ranks x seq_len`; `total_steps / eval.every` |
"""


def reference() -> str:
    """the markdown reference of every config key (docs/config.md)."""
    from dataclasses import MISSING, fields

    from torchure.core.mesh import AXIS_ORDER
    from torchure.dataloader.sources import SPEC_KEYS, SourceSpec
    from torchure.models.builder import MODEL_REGISTRY
    from torchure.models.hf_import import IMPORTERS
    from torchure.objectives.builder import OBJECTIVE_REGISTRY
    from torchure.optimizer.builder import OPTIMIZER_REGISTRY, SCHEDULER_REGISTRY

    leaves = dict(_leaves(SCHEMA))
    assert leaves.keys() == DOCS.keys(), (
        f"DOCS and SCHEMA differ: {sorted(leaves.keys() ^ DOCS.keys())}"
    )
    assert set(MESH_DOCS) == {*AXIS_ORDER, "dp"}, "MESH_DOCS and core/mesh.py AXIS_ORDER differ"
    assert set(SOURCE_DOCS) == set(SPEC_KEYS), "SOURCE_DOCS and dataloader/sources.py SPEC_KEYS differ"

    out = [_INTRO]

    def table(rows, head=("key", "type", "default", "meaning")) -> None:
        out.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join(
            "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |\n" for row in rows
        ))

    def options(cls, block: str, skip=(), extra=()) -> None:
        where = f"`{cls.__module__}.{cls.__qualname__}`"
        table([*extra, *(
            (f"`{name}`", kind, default,
             KWARG_DOCS.get(f"{block}.{name}") or KWARG_DOCS.get(name, f"See {where}."))
            for name, (kind, default) in _kwargs(cls, block, skip).items()
        )])

    out.append("## Keys\n\nKeys are written as dotted paths: `data.seq_len` is `{\"data\": {\"seq_len\": ...}}`.\n")
    for block, spec in [("", SCHEMA), *((k, v) for k, v in SCHEMA.items() if isinstance(v, dict))]:
        prefix = f"{block}." if block else ""
        rows = [
            (f"`{prefix}{key}`", DOCS[prefix + key][0], _show(default), DOCS[prefix + key][1])
            for key, default in spec.items() if not isinstance(default, dict)
        ]
        out.append(f"### {block or 'Top level'}\n")
        table(rows)

    out.append("## mesh\n\nAn object of axis sizes, e.g. `{\"dp_shard\": 4, \"tp\": 2}`. An axis left out has size 1. "
               "Rank order is " + ", ".join(f"`{a}`" for a in AXIS_ORDER) + " (the last varies fastest).\n")
    table([(f"`mesh.{axis}`", "int", "`1`", MESH_DOCS[axis]) for axis in (*AXIS_ORDER, "dp")])

    out.append("## Source objects\n\n`data.source`, `eval.source` and each value of `eval.sources` is a location string "
               "or an object with these keys (`dataloader/sources.py`). A mix script's `SOURCES` values take the same forms.\n")
    table([
        (f"`{f.name}`", _hint(f.type), "required" if f.default is MISSING else _show(f.default), SOURCE_DOCS[f.name])
        for f in fields(SourceSpec)
    ])
    out.append("A value of `eval.sources` may also set:\n")
    table([(f"`{key}`", *row) for key, row in EVAL_SOURCE_DOCS.items()])

    out.append("## data.replay\n")
    table([(f"`data.replay.{key}`", *row) for key, row in REPLAY_DOCS.items()])

    out.append("## model.config\n\nThe options are the constructor arguments of the class `model.name` selects; "
               "a name the constructor does not take is an error, as is leaving out a required one.\n")
    for name, cls in MODEL_REGISTRY.items():
        out.append(f"### model.name: `{name}`\n")
        options(cls, "model")
        for option in NESTED_KWARGS.get(name, {}):
            out.append(f"`model.config.{option}`:\n")
            options(_nested(name, option), "model")

    out.append("## objective.config\n")
    for name, cls in OBJECTIVE_REGISTRY.items():
        out.append(f"### objective.name: `{name}`\n")
        options(cls, "objective")

    out.append("## optimizer.config\n\nWithout `params`, which the trainer supplies.\n")
    for name, cls in OPTIMIZER_REGISTRY.items():
        out.append(f"### optimizer.name: `{name}`\n")
        options(cls, "optimizer", skip=("params",))

    out.append("## optimizer.scheduler\n")
    for name, cls in SCHEDULER_REGISTRY.items():
        out.append(f"### optimizer.scheduler.type: `{name}`\n")
        options(cls, "scheduler", skip=("optimizer",),
                extra=[("`type`", "`str`", "required", KWARG_DOCS["type"])])

    out.append(_RULES.format(
        axes=", ".join(f"`{a}`" for a in AXIS_ORDER),
        importers=", ".join(f"`{name}`" for name in IMPORTERS),
    ))
    out.append("### What each model supports\n\nFrom each model class's `parallel_axes` and `supports_doc_mask`. "
               "`dp_replicate`, `dp_shard` and both `parallelism` modes work with every model. "
               "`sp` is sequence parallel under `tp`; without it `tp` shards the vocabulary only.\n")
    axes = ("tp", "sp", "cp", "ep", "pp")
    table([
        (f"`{name}`", *("yes" if a in cls.parallel_axes else "no" for a in axes),
         "yes" if cls.supports_doc_mask else "no")
        for name, cls in MODEL_REGISTRY.items()
    ], head=("model", *(f"`{a}`" for a in axes), "`doc_mask`"))
    out.append(_REFUSED)
    table([(what, message.format(name="<name>")) for what, message in REFUSED.values()],
          head=("composition", "message"))
    out.append(_DERIVED)
    return "\n".join(out)


def _resolve(args) -> int:
    config = load_config(args.config)
    validate(config, required_world_size(config) if args.world_size is None else args.world_size)
    derived = derive(config)
    files = _chain(args.config)
    if args.json:
        print(json.dumps({"files": files, "config": config, "derived": derived}, indent=2))
        return 0
    print(json.dumps(config, indent=2))
    print("\n# files (the config, then its base chain)")
    for file in files:
        inside = file.startswith(os.getcwd() + os.sep)
        print(f"#   {os.path.relpath(file) if inside else file}")
    print("# derived")
    width = max(map(len, derived))
    for key, value in derived.items():
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items())
        print(f"#   {key:<{width}}  {value}")
    return 0


def _validate(args) -> int:
    failed = 0
    for path in args.configs:
        try:
            config = load_config(path)
            world_size = required_world_size(config) if args.world_size is None else args.world_size
            validate(config, world_size)
        except (ConfigError, OSError, json.JSONDecodeError) as e:
            failed += 1
            print(f"FAIL  {path}: {e}", file=sys.stderr)
        else:
            print(f"ok    {path} (world size {world_size})")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m torchure.config", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    resolve = commands.add_parser("resolve", help="print the merged config and the values the trainer derives")
    resolve.add_argument("config")
    resolve.add_argument("--world-size", type=int, help="ranks to validate against (default: what the mesh needs)")
    resolve.add_argument("--json", action="store_true", help="one json document instead of config + comment lines")
    check = commands.add_parser("validate", help="load and validate configs; exit 1 naming what is wrong")
    check.add_argument("configs", nargs="+", metavar="config")
    check.add_argument("--world-size", type=int, help="ranks to validate against (default: what each mesh needs)")
    commands.add_parser("reference", help="print the markdown reference of every key (docs/config.md)")
    args = parser.parse_args(argv)
    if args.command == "reference":
        print(reference(), end="")
        return 0
    try:
        return _resolve(args) if args.command == "resolve" else _validate(args)
    except (ConfigError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
