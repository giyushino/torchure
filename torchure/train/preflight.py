"""
`--dry-run`: check a launch before paying for it.

    uv run torchrun --nproc-per-node 8 -m torchure.train.train --config c.json --dry-run

on every rank, with the real process group and mesh:
  - the config is loaded and validated against the launched rank count
  - the model is built on the meta device (shapes only, no weights
    allocated) and cut the way the run would cut it: pipeline stages, tensor
    and expert parallel shapes, the context parallel plan
    (ParallelContext.plan). fsdp's shards are counted, not allocated
  - the data source / mix is opened and one batch is read from it, and the
    eval sources are opened and read, exactly as the trainer would
  - one small collective crosses every mesh axis, which carries each rank's
    numbers to rank 0 and shows the ranks can talk
then rank 0 prints the report and every rank exits 0. no step is trained and
no checkpoint, run record or wandb run is created. (a token-budget eval or
replay source builds its token cache, as the run itself would; the run then
reuses it.)

what it can't see: activation memory, compile, the kernels themselves.
"""

import torch

from torchure.core.collective import all_reduce
from torchure.dataloader.replay import eval_sources
from torchure.profiling.flops import count_params, flops_per_token, meta_model



def flop_count(flops: float) -> str:
    for unit, scale in (("E", 1e18), ("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6)):
        if flops >= scale:
            return f"{flops / scale:.3f} {unit}FLOP"
    return f"{flops:.0f} FLOP"


def size(nbytes: float) -> str:
    return f"{nbytes / 2**30:.3f} GiB" if nbytes >= 2**29 else f"{nbytes / 2**20:.3f} MiB"


def optimizer_state_per_param(config: dict) -> tuple[float | None, str]:
    """
    (per-param state tensors the optimizer keeps, each the param's size and
    dtype; what they are), or (None, why unknown).
    """
    name = config["optimizer"]["name"]
    options = config["optimizer"]["config"]
    if name == "adamw":
        return (3.0, "adam m, v, max v") if options.get("amsgrad") else (2.0, "adam m, v")
    if name == "sgd":
        return (1.0, "momentum") if options.get("momentum") else (0.0, "no state")
    if name == "muon":
        return (1.0, "momentum on matrices (~1x; adam m, v on non-matrices)")
    if name == "hyperball":
        if options.get("base", "muon") == "adam":
            return (2.0, "adam m, v + scalar radius")
        return (1.0, "momentum on matrices (~1x; adam m, v on non-matrices)")
    return None, f"unknown for optimizer {name!r}"


def gather(trainer, values: list[float]) -> list[list[float]]:
    """every rank's `values` (nonnegative), by rank. a collective."""
    width = len(values)
    table = torch.zeros(trainer.world_size, width, dtype=torch.float64)
    table[trainer.rank] = torch.tensor(values, dtype=torch.float64)
    table = table.to(trainer.device)
    # each rank filled only its own row, so the max over the mesh is the table
    for axis in ("pp", "dp", "cp", "tp"):
        if trainer.mesh.sizes.get(axis, 1) > 1:
            all_reduce(table, trainer.mesh, axis, "max")
    return table.tolist()


def preflight(trainer) -> None:
    """run by Trainer.__init__ in place of everything after the mesh."""
    config, parallel = trainer.config, trainer.parallel
    data, optim = config["data"], config["optimizer"]

    # this rank's shapes, on meta
    trainer.model = model = parallel.plan()
    local = parallel.local_numel(model)
    local_trainable = sum(
        parallel.local_numel_of(p) for p in model.parameters() if p.requires_grad
    )
    # stored params (may include bf16 frozen weights under LoRA); grads and
    # optimizer state only exist for trainable parameters
    param_bytes = sum(
        parallel.local_numel_of(p) * p.element_size() for p in model.parameters()
    )
    trainable_bytes = sum(
        parallel.local_numel_of(p) * p.element_size()
        for p in model.parameters() if p.requires_grad
    )
    state_tensors, state_note = optimizer_state_per_param(config)

    # the data and eval sources, opened by the trainer's own code
    trainer.eos_id = trainer.tokenizer.token_to_id(data["eos_token"])
    trainer.num_train_steps = optim["scheduler"]["total_steps"]
    trainer.global_batch_size = data["global_batch_size"]
    trainer.micro_batch_size = data["micro_batch_size"]
    trainer.dataloader = trainer._build_dataloader()
    try:
        assert trainer.dataloader.eos_id == trainer.eos_id, (
            f"data sources end docs with token {trainer.dataloader.eos_id}, but "
            f"data.eos_token is {trainer.eos_id}"
        )
        batch = next(iter(trainer.dataloader))
        rows = {key: tuple(value.shape) for key, value in batch.items()}
        expected = (trainer.micro_batch_size, data["seq_len"])
        assert rows["input_ids"] == expected, (
            f"the loader's first batch has input_ids {rows['input_ids']}, expected {expected}"
        )
        trainer.eval_manifests = {}
        eval_rows = {}
        if config["eval"]["every"]:
            for name, source in eval_sources(config).items():
                batches = trainer._load_eval_batches(source, name)
                eval_rows[name] = sum(len(b["input_ids"]) for b in batches)
        names = trainer.dataloader.names
    finally:
        trainer.dataloader.close()

    seqs_per_backward = trainer.micro_batch_size * trainer.dp_size
    assert trainer.global_batch_size % seqs_per_backward == 0, (
        f"global_batch_size {trainer.global_batch_size} must be divisible by "
        f"micro_batch_size {trainer.micro_batch_size} x dp {trainer.dp_size} "
        f"= {seqs_per_backward}"
    )
    accumulation = trainer.global_batch_size // seqs_per_backward

    table = gather(trainer, [local, param_bytes, local_trainable, trainable_bytes])
    if trainer.rank != 0:
        return

    whole = meta_model(config)
    from torchure.models.lora import apply_lora_config
    apply_lora_config(whole, config)
    flops, flops_note = flops_per_token(config, whole)
    tokens_per_step = trainer.global_batch_size * data["seq_len"]
    steps = trainer.num_train_steps
    peak = (config.get("perf") or {}).get("peak_tflops")
    line = "dry run: {:<22} {}".format
    print(line("config", f"{config['run_name']} ({config['model']['name']}, {config['objective']['name']})"))
    print(line("mesh", f"{config['mesh'] or {'dp': 1}} = {trainer.world_size} ranks, "
               f"{config['parallelism']}, {trainer.dp_size} data ranks"))
    total_params = count_params(whole)
    trainable_params = sum(p.numel() for p in whole.parameters() if p.requires_grad)
    if trainable_params < total_params:
        pct = 100.0 * trainable_params / max(total_params, 1)
        print(line("parameters", f"{total_params:,} ({trainable_params:,} trainable, {pct:.2f}%)"))
    else:
        print(line("parameters", f"{total_params:,}"))
    print(line("accumulation steps", f"{accumulation} microbatches of {trainer.micro_batch_size} "
               f"x {data['seq_len']} per rank per optimizer step"))
    print(line("tokens per step", f"{tokens_per_step:,}"))
    print(line("total tokens", f"{tokens_per_step * steps:,} over {steps:,} steps"))
    if flops is None:
        print(line("flops per token", f"not counted: {flops_note}"))
    else:
        print(line("flops per token", f"{flop_count(flops)} = {flops_note}"))
        print(line("flops per step", f"{flop_count(flops * tokens_per_step)}; "
                   f"whole run {flop_count(flops * tokens_per_step * steps)}"))
        if peak:
            ceiling = trainer.world_size * peak * 1e12 / flops
            print(line("throughput", f"{ceiling:,.0f} tok/s at 100% MFU "
                       f"({trainer.world_size} x {peak:g} TFLOP/s); at 40%: "
                       f"{0.4 * ceiling:,.0f} tok/s, "
                       f"{tokens_per_step * steps / (0.4 * ceiling) / 3600:.1f} h for the run"))
        else:
            print(line("throughput", "set perf.peak_tflops (TFLOP/s of one device) for an estimate"))
    print(line("data", f"{len(names)} source(s) {list(names)} opened; first batch {rows}"))
    if eval_rows:
        print(line("eval", ", ".join(f"{name}: {n} rows per rank" for name, n in eval_rows.items())
                   + f", every {config['eval']['every']} steps"))
    else:
        print(line("eval", "off (eval.every is null)"))
    print(line("memory per rank", "params + grads + optimizer state "
               f"({state_note}); activations, gathered fsdp units and buffers are extra"))
    for rank, (numel, nbytes, _t_numel, t_bytes) in enumerate(table):
        if state_tensors is None:
            state, total = "?", f">= {size(nbytes + t_bytes)}"
        else:
            state, total = size(state_tensors * t_bytes), size(nbytes + (1 + state_tensors) * t_bytes)
        print(f"dry run:   rank {rank}: {int(numel):,} params stored = {size(nbytes)} "
              f"+ grads {size(t_bytes)} + optimizer {state} = {total}")
    print("dry run: ok. nothing was trained or written")
