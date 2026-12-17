"""
train config: one json file, checked and completed before anything is built.

    config = load_config("configs/qwen3_dense_climbmix.json")

- `"base": "other.json"` (path relative to the file) starts from another
  config and overrides it key by key, so a variant states only what differs.
  A variant's `mesh` replaces the whole base mesh. Changing `model.name`
  replaces the model block, so constructor options from another family do
  not leak into the new architecture.
- every key is checked against SCHEMA. a key the schema doesn't know is an
  error naming the closest known key, instead of a silently ignored typo.
- optional keys get their defaults here, in one place. the trainer indexes
  the result directly.
- `validate(config, world_size)` holds the rules that need the launch's
  rank count; the trainer calls it before building anything.

the result is a plain dict (it is saved in checkpoints and sent to wandb).
"""

import difflib
import inspect
import json
import math
import os

REQUIRED = object()   # the key must be given
FREE = object()       # a dict passed through as is (kwargs for something else)

SCHEMA = {
    "run_name": REQUIRED,
    "seed": 67,
    "model": {"name": REQUIRED, "config": FREE},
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
    "activation_checkpointing": False,
    # attend within documents only (flex attention, positions restart per
    # doc); documents are split at data.eos_token. supported by qwen3_dense
    # and olmo3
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
        # images, not for text (notes/DATA_LOADING.md), so null picks 0 for
        # text sources and mixture.IMAGE_WORKERS for image sources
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
        # steps between checks for a SIGTERM; null = log_every
        "stop_check_every": None,
    },
    # held-out loss during training: every `every` steps (null = off), the
    # objective's loss on `batches` microbatches per data rank from `source`
    # (same forms as data.source), the same batches every time. for the
    # masked diffusion objective that is its nll bound, with fixed noise
    "eval": {"every": None, "batches": 8, "source": None, "sources": FREE,
             "tokens": None, "seed": 1337},
    "wandb": {"enabled": False, "project": "torchure", "entity": None},
}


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


def _read(path: str, seen: tuple[str, ...] = ()) -> dict:
    """the json at `path` with its `base` chain resolved."""
    path = os.path.abspath(path)
    if path in seen:
        raise ConfigError(f"config `base` cycle: {' -> '.join((*seen, path))}")
    with open(path) as f:
        config = json.load(f)
    base = config.pop("base", None)
    if base is None:
        return config
    base_path = os.path.join(os.path.dirname(path), base)
    return _merge(_read(base_path, (*seen, path)), config)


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
    expect(type(config["cp"]["flex"]) is bool, "cp.flex must be a boolean")
    expect(not config["cp"]["flex"] or config["mesh"].get("cp", 1) > 1,
           "cp.flex requires mesh.cp > 1")
    expect(config["pp"]["schedule"] in ("1f1b", "gpipe"),
           f"pp.schedule {config['pp']['schedule']!r}: expected '1f1b' or 'gpipe'")
    ckpt = config["checkpointing"]
    init = config["init_from"]
    expect(not (init["checkpoint"] and init["hf"]), "init_from needs checkpoint or hf, not both")
    for key in ("checkpoint", "hf"):
        expect(init[key] is None or isinstance(init[key], str) and bool(init[key]),
               f"init_from.{key} must be a nonempty location string")
    expect(init["step"] is None or (
        init["checkpoint"] and type(init["step"]) is int and init["step"] >= 0
    ), "init_from.step requires init_from.checkpoint and a nonnegative integer")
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
            expect(not (spec.get("messages_field") or spec.get("image_field")),
                   "token-budget evaluation requires plain text")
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
        unknown = replay.keys() - {"tokens", "subset_seed", "shuffle_seed", "cache_dir",
                                   "validation_tokens", "split_seed", "sample_blocks",
                                   "validation_blocks", "shuffle_documents"}
        expect(not unknown, f"unknown data.replay keys: {sorted(unknown)}")
        source = data["source"]
        expect(source is not None and not (isinstance(source, dict) and
               (source.get("image_field") or source.get("messages_field"))),
               "data.replay requires one plain text source")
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
        expect(config["model"]["config"].get("causal", True), "doc_mask needs causal attention")
    ranks = math.prod(mesh.values())
    expect(ranks == world_size,
           f"mesh {config['mesh']} needs {ranks} ranks, but {world_size} were launched")

    tp, ep = mesh.get("tp", 1), mesh.get("ep", 1)
    cp, pp = mesh.get("cp", 1), mesh.get("pp", 1)
    expect(config["parallelism"] != "fsdp" or mesh.get("dp_shard", 1) > 1,
           "parallelism 'fsdp' needs mesh.dp_shard > 1; use 'ddp' for pure replication")
    expect(cp == 1 or ep == 1, "context parallel together with expert parallel is not supported yet")
    model_cfg = config["model"]["config"]
    if cp > 1:
        layout = config["cp"]["layout"] or ("zigzag" if model_cfg.get("causal", True) else "contiguous")
        chunks = 2 * cp if layout == "zigzag" else cp
        seq_len = config["data"]["seq_len"]
        expect(seq_len % chunks == 0,
               f"cp.layout {layout!r} at mesh.cp {cp} needs data.seq_len {seq_len} "
               f"divisible by {chunks}")
    if pp > 1:
        # no moe model has a pipeline plan
        expect(ep == 1, "pipeline parallel together with expert parallel is not supported yet")
        expect(config["objective"]["name"] == "AR",
               "pipeline parallel supports the AR objective only (the first and last stage "
               "would each need the same noised inputs)")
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
