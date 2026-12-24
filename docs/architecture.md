# Architecture

How torchure is put together: the mesh, the collectives, the six parallelism
engines and where each one hooks into a model, the order the trainer applies
them in, checkpoints, the loader and the objectives. It is written against
the code at `a18e5e7`; `path:line` references are to that commit. For the
long-form walkthrough this was distilled from, see
[notes/DEEP_DIVE.md](../notes/DEEP_DIVE.md), which predates context and
pipeline parallel and `train/parallelize.py`.

Everything here is CPU-tested in CI. What has and has not run on GPUs is a
separate question: see [gpu-status.md](gpu-status.md).

## The 30-second picture

```
train/train.py        parse args, init the process group (nccl on cuda, gloo on cpu)
  train/trainer.py    Trainer.__init__: config -> mesh -> model -> optimizer -> data -> resume
    config.py           one JSON file, `base` inheritance, schema + launch-time validation
    core/mesh.py        the world's ranks as a named n-d grid
    train/parallelize.py   ParallelContext: builds the model and applies PP, TP, CP, EP, FSDP/DDP
    objectives/         what "loss" means (AR, masked diffusion, flow matching)
    dataloader/         MixtureLoader (streaming) or ReplayLoader (fixed cached subset)
    checkpoint/         Checkpointer (files, publication) + layout.py (resharding math)
  Trainer.train()     step loop: microbatches -> finish_backward -> clip -> optimizer -> log/eval/save
```

Single-GPU and multi-GPU runs are the same code path with a different world
size (`torchure/train/train.py:65-107`). Without CUDA the whole trainer runs
on CPU in fp32 over gloo; that path exists for tests, not for training
(`torchure/train/trainer.py:72-76`).

Design rules that hold everywhere:

- **Engines know nothing about models.** A model hands each engine a *plan*
  (lists of its own modules); the engine installs hooks on those modules or
  swaps them. No engine reads a model's attribute names.
- **Only `core/collective.py` calls `torch.distributed` comm ops.** Callers
  pass `(tensor, mesh, axis_name)`, never a `ProcessGroup`.
- **Every rank issues the same collectives in the same order.** Anything
  that could differ per rank (a missing gradient, a SIGTERM) is turned into
  a fixed-order collective.
- **A parameter stays one plain `nn.Parameter`.** The optimizer never sees a
  wrapper type; sharding changes what `.data` points at or how big it is.

## Mesh and rank layout

`core/mesh.py` arranges the world's ranks as a grid with named axes. The
axis order is fixed (`torchure/core/mesh.py:21`):

```
AXIS_ORDER = ("pp", "dp_replicate", "dp_shard", "cp", "tp", "ep")
```

Ranks are laid out row-major, so the **last axis varies fastest** and its
peers are adjacent ranks. With `{"dp_shard": 2, "tp": 2}` on four GPUs, the
tp groups are ranks `[0,1]` and `[2,3]`, the dp groups `[0,2]` and `[1,3]`.
That is why tp groups land inside an NVLink pair on a box whose pairs are
0-1 and 2-3.

Along each axis a rank belongs to exactly one process group: the ranks that
share its coordinates on every other axis. `Mesh._build_groups` creates every
group on every rank in the same order, because `dist.new_group` is itself a
collective (`torchure/core/mesh.py:57`).

`build_mesh` (`torchure/core/mesh.py:116`) turns a config's `mesh` block into
the mesh a run uses:

- `dp: N` is shorthand for `dp_shard: N`; mixing it with the explicit axes
  is an error.
- Size-1 axes are dropped, except the two dp axes.
- **Derived (flattened) axes** are registered with `Mesh.flatten`
  (`torchure/core/mesh.py:69`):

| derived axis | members | used for |
|---|---|---|
| `dp` | `dp_replicate x dp_shard` (and `x ep` under expert parallel) | every rank that reads its own data: loader split, loss averaging, dense grad sync |
| `dp_cp` (cp > 1) | `dp_replicate x dp_shard x cp` | grad sync and loss averaging: cp ranks are data-parallel over tokens |
| `dp_replicate_cp` (cp > 1) | `dp_replicate x cp` | ranks holding a copy of the same FSDP shard |
| `dp_expert` (ep > 1) | `dp_replicate x dp_shard` | ranks holding a replica of the same experts |
| `dp_replicate_ep` (ep > 1) | `dp_replicate x ep` | ranks holding a copy of a dense FSDP shard |

`cp` and `ep` cannot both be > 1 (`torchure/core/mesh.py:160`).

The trainer picks its **sync axis** from this: `dp_cp` when cp > 1, else
`dp` (`torchure/train/parallelize.py:42`).

## Collectives contract

`core/collective.py` wraps `torch.distributed`. The contract
(`torchure/core/collective.py:1-35`):

| collective | per-rank size | notes |
|---|---|---|
| `all_reduce` | same, in place | returns its input |
| `broadcast` | same, in place | `src` is a coordinate in the group, not a global rank |
| `all_gather` | x group | ordered by coordinate; optional caller-owned output buffer (dim 0 only) |
| `reduce_scatter` | / group | needs an even split; `all_gather(reduce_scatter(x)) == all_reduce(x)` |
| `all_to_all` | same, new tensor | even, or uneven with `input_splits` / `output_splits` (expert dispatch, sharded Muon / HyperBall); `async_op` on uneven |
| `ring_send_recv` | same, new tensor | send to coord+shift, receive from coord-shift, as one batched op |
| `send_recv` | same, in place | directed p2p; a send and a recv to the same neighbour must be one call |

Rules a caller relies on:

- `async_op=True` returns `(tensor, work)`; the tensor is garbage until
  `work.wait()`.
- `op` is a string. `"avg"` is native on NCCL and emulated on gloo by
  dividing first then summing (`torchure/core/collective.py:100-102`,
  `torchure/core/collective.py:189-191`).
- No autograd. Engines that need gradients through a collective wrap it in a
  `torch.autograd.Function` of their own (TP's `_Gather` / `_Scatter`, CP's
  `_RingShift`, EP's `_Exchange`).
- On gloo, p2p ops take host memory only, so a CUDA tensor goes through a
  CPU copy (`torchure/core/collective.py:274`). The entrypoint names the
  backend explicitly because these paths are chosen by backend name
  (`torchure/train/train.py:86-90`).

`core/placement.py` provides local sharding math (`Shard` for even dim
splits and `padded_chunk` for zero-padded uneven splits) without wrapping
parameters in a tensor subclass: params stay plain `nn.Parameter` tensors.

## How each engine hooks into the model

A model exposes `blocks` plus plan methods; see
[adding-a-model.md](adding-a-model.md) for the contract. The engines:

### DDP (`parallelism/data_parallel.py`)

Every rank on the sync axis holds a full replica. At construction DDP
broadcasts params and buffers from coordinate 0, groups params into buckets
(default 25 MB, reverse parameter order) and registers one
`register_post_accumulate_grad_hook` per param
(`torchure/parallelism/data_parallel.py:86-97`). During backward a bucket is
all-reduced (`avg`, async) as soon as every param in it has a grad, strictly
in bucket order. `sync()` launches whatever is left (zeros for params that
got no grad, so ranks stay paired) and waits
(`torchure/parallelism/data_parallel.py:193-207`).

`requires_sync` is the no-sync switch for gradient accumulation: the trainer
sets it False for all but the last microbatch. `dim_of(param)` overrides the
axis per param, which is how expert weights average over `dp_expert` instead
of `dp`.

### FSDP2 and HSDP (`parallelism/fsdp2.py`)

Every param is sharded along tensor dim 0 over `dp_shard`. The caller passes
the **units** to gather and free together; the trainer passes
`model.blocks` minus any `nn.Identity`
(`torchure/train/parallelize.py:128-143`). Params outside every unit form
the **root unit** (embedding, final norm, head), which stays gathered from
forward until its backward because the fused loss reads `lm_head.weight`
outside `model.forward`.

A param keeps one `nn.Parameter`; `.data` is swapped between the fp32 shard
and a gathered buffer. Per unit (`torchure/parallelism/fsdp2.py:10-17`):

```
forward-pre    all_gather; prefetch the next unit
forward-post   reshard (storage resized to 0)
backward-pre   re-gather; prefetch the previous unit
post-backward  reduce_scatter grads -> sharded fp32, reshard
```

- Grads are reduce-scattered every microbatch, so `requires_sync` is ignored.
- A dim 0 that does not divide is zero-padded per rank.
- HSDP: with a replicate axis, the reduce-scatter on `dp_shard` is followed
  by an all-reduce over the replicas. Which axis that is depends on what
  else is on the mesh: `dp_replicate`, `dp_replicate_ep` or
  `dp_replicate_cp` (`torchure/train/parallelize.py:125-127`).
- `parallelism: "fsdp"` needs `dp_shard > 1`; pure replication is DDP's job
  (`torchure/train/parallelize.py:117-120`).
- `FSDP.prepare_backward()` exists for pipeline parallel, where a backward
  does not directly follow its own forward
  (`torchure/parallelism/fsdp2.py:625`). `FSDP.reshard()` is for a forward
  with no backward (eval) (`torchure/parallelism/fsdp2.py:643`).

### Tensor parallel and sequence parallel (`parallelism/tensor_parallel.py`)

A model's `tp_plan` hands out roles (`torchure/parallelism/tensor_parallel.py:196-213`):

| role | what TP does |
|---|---|
| `column` | linear sharded on its output features (weight dim 0) |
| `row` | linear sharded on its input features (weight dim 1); no bias allowed |
| `regions` | a module whose input and output are replicated and whose insides are sharded; gets a forward-pre and a forward hook |
| `shared` | modules inside a region with replicated params that see only this rank's features (per-head norms); their grads are all-reduced in `TP.sync()` |
| `embeddings`, `heads` | modules at the two ends of the residual stream |
| `vocab` | the subset of those to shard by vocab rows |
| `seq_local` | replicated modules between regions (block norms); synced like `shared` under sequence parallel |

What crosses the wire, per region
(`torchure/parallelism/tensor_parallel.py:37-46`):

```
                         forward              backward
region entry             identity             all_reduce
  under sp               all_gather(seq)      reduce_scatter(seq)
region exit              all_reduce           identity
  under sp               reduce_scatter(seq)  all_gather(seq)
```

Sequence parallel shards the activations *between* regions along `tp.sp_dim`
(`"seq"` or `"batch"`). `tp.overlap` (`"backward"`, `"collective_matmul"`)
replaces a region's hooks with the fused ops in `parallelism/tp_overlap.py`;
it requires sequence parallel. All of these collectives are
`torch.compiler.disable`d, so a compiled block splits into graphs around
them.

TP peers get the same batch and compute the same grads for replicated
params; nothing re-syncs them during training. `TP.resync` overwrites the
peers' copies with coordinate 0's before every checkpoint and returns the
drift (`torchure/parallelism/tensor_parallel.py:405`,
`torchure/train/trainer.py:402-409`).

### Context parallel (`parallelism/context_parallel.py`)

Each cp rank holds 1/cp of the tokens of every row. Token-wise ops run
locally; attention becomes **ring attention**. The model's `cp_plan` names
its `attention` modules, the `positions` modules (RoPE), whether attention
is `causal`, and optionally per-module sliding `windows`. CP then
(`torchure/parallelism/context_parallel.py:225-231`):

- replaces each attention module's `scaled_self_attention` method with
  `_ring_attention`;
- registers a forward-pre hook on each positions module that rewrites the
  position ids to the *global* positions of this rank's tokens.

Keys and values travel the ring (cp - 1 hops); partial outputs are merged
exactly through their logsumexps. Causal attention uses the `zigzag` layout
(rank i holds chunks i and 2cp-1-i) so every rank does equal work;
bidirectional uses `contiguous`.

CP holds no weights and has nothing to sync. Its ranks are data-parallel
over tokens: grads sync over `dp_cp`, and `CP.loss_scale` weights each
rank's mean loss so the average over that axis is the mean over all tokens
(`torchure/parallelism/context_parallel.py:269`). Document masking under CP
is done by the ring (`CP.set_documents`), not by the model. `cp.flex: true`
(or `--flex-cp`) swaps the block kernel for compiled FlexAttention on CUDA;
the ring and merge are unchanged (`torchure/train/trainer.py:86-89`).

### Expert parallel (`parallelism/expert_parallel.py`)

Each ep rank holds `num_experts / ep` experts of every bank and **its own
batch**. The model's `ep_plan` returns its `ExpertBank` modules; EP shards
each bank's `gate` / `up` / `down` weights on dim 0 and sets `bank.remote`
to its dispatch function (`torchure/parallelism/expert_parallel.py:77-83`).
Inside an MoE layer: counts per expert are all-gathered, rows grouped by
expert go out by uneven `all_to_all`, local experts run, outputs come back
by a second `all_to_all`. Backward retraces the route.

Dense params are averaged over `dp` (which includes ep). Expert grads arrive
as a sum over the ep group; `EP.sync()` divides by ep
(`torchure/parallelism/expert_parallel.py:181`) and DDP/FSDP average them
only over `dp_expert`.

### Pipeline parallel (`parallelism/pipeline_parallel.py`)

Rank s of the pp axis is stage s. The model's `pp_plan` names the `blocks`
ModuleList, the attributes only the `first` and `last` stage run, the
`hidden_dim` on the wire, and optional per-block `costs`. PP replaces
everything a stage does not own with an `Absent` module (an `nn.Identity`
that returns its first input) in place, so names and indices are unchanged
and a stage's `state_dict` is a subset of the full model's
(`torchure/parallelism/pipeline_parallel.py:194-204`).

A step is cut into the step's microbatches; `PP.step`
(`torchure/parallelism/pipeline_parallel.py:261`) runs them under `gpipe` or
`1f1b`. Neighbours exchange activations and grads through `send_recv`. A
weight tied between the first and last stage is kept on both; `PP.sync()`
swaps and adds the two half-gradients, and `PP.counts` keeps the second copy
out of the global grad norm.

## The fixed application order

`ParallelContext.build_model` (`torchure/train/parallelize.py:54-94`) has two
paths.

**Plain DDP** (no FSDP, TP, EP or PP; CP allowed): build on the device,
`init_weights()`, hook CP, replicate with DDP.

**Anything sharded**: build on the `meta` device (shapes only), then, each
step working on what the previous ones left on this rank:

```
PP    keep this stage's layers            (swap the rest for Absent)
TP    cut features                        (rewrite shapes, install hooks)
CP    hook attention and positions        (no weights)
EP    cut expert banks                    (rewrite shapes)
FSDP  shard what is left along dp_shard   (allocate this rank's shards)
      -- or materialize in full, then DDP replicates
init  model.init_weights() on the shards, seeded per (pp, dp_shard, tp, ep) cell
      then finish_init on FSDP, TP, EP, PP to copy what must be replicated
compile  torch.compile each block's forward, and the final norm
```

No rank ever holds the full weights on the sharded path. That is why
`init_weights` must be elementwise (see
[adding-a-model.md](adding-a-model.md)). Compilation is per block and comes
last so that hooks stay outside compiled code
(`torchure/train/parallelize.py:247-264`).

After the last backward of a step the gradient reductions also run in a
fixed order, `ParallelContext.finish_backward`
(`torchure/train/parallelize.py:291-301`):

```
dp.sync()   DDP all-reduces / FSDP reduce-scatters finish
pp.sync()   tied first/last-stage weight
tp.sync()   shared and seq-local params
ep.sync()   expert grads / ep
```

The later ones must follow `dp.sync()` because DDP may still be reducing the
same grad tensors in the background.

## One optimizer step

`Trainer.train_step` (`torchure/train/trainer.py:719-754`):

1. `microbatches_per_step = global_batch_size / (micro_batch_size x dp)`.
   For each microbatch: `objective.compute_loss(model, batch)` under bf16
   autocast (CUDA only), scaled by `1 / microbatches_per_step`, then
   `backward()`. DDP syncs only on the last one. Under PP the schedule
   interleaves forwards and backwards instead.
2. `parallel.finish_backward()`.
3. If the loader produces separate labels (SFT, captions: rows with ignored
   positions), losses and grads are rescaled by the true global target count
   (`torchure/train/trainer.py:654-669`, `torchure/train/trainer.py:743-747`).
4. `parallel.clip_grad_norm`: a global norm where each grad is summed over
   exactly the axes it is sharded over (`torchure/core/grad_helper.py:10`).
5. `optimizer.step()`, `zero_grad()`, `scheduler.step()`, MoE router-bias
   balancing.

The step loop (`torchure/train/trainer.py:801-887`) keeps losses on the
device and only syncs with the host at log points (`log_every`), evals,
saves and SIGTERM checks. `train/loss`, `train/grad_norm` and `train/lr` are
still recorded for every step.

**SIGTERM.** The handler sets a flag; every `stop_check_every` steps the
ranks all-reduce (`max`) that flag axis by axis, so all of them stop on the
same step, checkpoint and exit (`torchure/train/trainer.py:444-469`).

## Checkpoint layout and resharding

On disk (`torchure/checkpoint/checkpointer.py:1-49`):

```
<checkpointing.dir or repo/checkpoints>/<run_name>/
  attempts/<id>/manifest.json, metrics.jsonl     run records (see run-records.md)
  <step>/
    .attempt-<uuid>/        a save in progress
    published/              a complete save (atomic rename of the attempt dir)
      model.pt | model_shard{k}.pt + model_shards.json
      optimizer.pt | optimizer_shard{k}.pt + optimizer_shards.json
      scheduler.pt, trainer.pt
      rng_dp{r}.pt, dataloader_dp{r}.pt, prefetcher_dp{r}.pt
      pp{s}_model... pp{s}_optimizer...          under pipeline parallel
```

- **Who writes.** One rank per distinct shard writes model and optimizer
  state: coordinate 0 on every axis the state is replicated over
  (`torchure/train/trainer.py:368-385`). RNG, loader and prefetcher state is
  one file per dp coordinate. Rank 0 writes the scheduler and `trainer.pt`
  (step, config, wandb id, attempt id, replay cursor).
- **Layout.** `ShardLayout.of` (`torchure/checkpoint/layout.py:45`) asks
  TP, EP and the DP engine, in that order, which axis each cuts and along
  which tensor dim. The shard axes form a grid; the rank at grid cell k
  writes its local `state_dict` as is. Cell 0 also writes the
  `*_shards.json` index: grid, unsharded shapes, and each tensor's splits.
- **Resharding load.** Every saved piece is a box of the full tensor.
  `read_tensor` (`torchure/checkpoint/layout.py:113`) assembles the box this
  rank wants from the overlap with each saved box, so a checkpoint from any
  grid (including unsharded) loads onto any other. Files are mmapped and
  only shard files that intersect are opened.
- **Optimizer state** shaped like its param is sharded the same way;
  anything else (step counters) is replicated. Under PP, state is matched by
  param name (`param_names`).
- **Completion without a barrier.** Each rank drops a `.done{rank}of{world}`
  marker in the attempt dir; when all are present the dir is renamed to
  `published` (`torchure/checkpoint/checkpointer.py:268-285`). Readers only
  see `published/` or a complete legacy flat directory. Saving over a
  complete step raises `FileExistsError`.
- **Async.** `save_*` snapshot to CPU and return; `commit()` hands the
  snapshot to a non-daemon thread. At most one save is in flight.

**What may change on resume** (`torchure/train/trainer.py:491-560`): model
and optimizer state load onto any mesh, including a different number of
pipeline stages. Loader state is per dp coordinate, so restoring the exact
data stream needs the same number of data ranks; otherwise set
`checkpointing.resume_dataloader: false` to reshuffle. Changing the
scheduler class needs `checkpointing.resume_scheduler: false`. `init_from`
is the other entry: weights only, from a torchure checkpoint or a Hugging
Face Qwen3 repo, with a fresh optimizer, schedule and stream
(`torchure/train/trainer.py:562-611`).

Operational detail (launching, preemption, debugging hangs) belongs in
[operations.md](operations.md).

## The loader

`build_dataloader` (`torchure/dataloader/builder.py:12`) returns one of two
loaders. Neither uses `torch.utils.data.DataLoader`.

**`MixtureLoader`** (`torchure/dataloader/mixture.py:385`), streaming. A
single `data.source` is a mix of one.

- *Sources* (`dataloader/sources.py`): `.jsonl` read by byte range,
  `.jsonl.zst` / `.gz` whole files, `.parquet` row groups, or pre-tokenized
  token shards (`index.json` + `*.bin`), from local disk, HTTP or
  `hf://datasets/...`. Text is tokenized as it arrives, each document
  followed by EOS, concatenated and cut into `seq_len` rows. Caption and
  conversation sources produce their own row formats.
- *Per step*, every rank computes the same plan from `(seed, step)`: rows per
  source from the mix script's `weights(step, total_steps)` with a carried
  rounding credit, a shuffled assignment of sources to batch positions, and
  rank r's slice of it. No communication.
- *Per source per rank*, a `SourceStream`
  (`torchure/dataloader/mixture.py:134`): the source's blocks are permuted
  per epoch and dealt round-robin to the dp ranks; rows are shuffled within
  windows of `window_blocks` blocks; the next `prefetch_windows` windows
  download in the background.
- *Optional rolling shuffle*: `data.shuffle_buffer_rows > 0` keeps that many
  rows per source per rank; each incoming row replaces a random slot and the
  evicted row is emitted; the buffer is drained at the end of the rank's
  epoch (`torchure/dataloader/mixture.py:257-294`). Default 0
  (`torchure/config.py:101`).

**`ReplayLoader`** (`torchure/dataloader/replay.py:255`), selected by
`data.replay`. It tokenizes a fixed token budget of one plain-text source
into a shared cache once, then serves rows by a global cursor: each epoch
either permutes the fixed packed rows, or with `shuffle_documents: true`
permutes documents and re-packs them
(`torchure/dataloader/replay.py:293-301`). Its state is one cursor in
`trainer.pt`, so it resumes on a different number of data ranks.

`CUDAPrefetcher` (`torchure/dataloader/prefetcher.py:26`) always holds one
batch ahead of training; a checkpoint saves the held batch so a resumed run
sees every batch exactly once.

The ordering study in [notes/ORDERING_STUDY.md](../notes/ORDERING_STUDY.md)
is the one multi-seed experiment on these shuffle modes. Source formats,
mix scripts and token shards are covered in [data.md](data.md).

## Objectives and loss

Objectives own the loss so models stay decoupled from it
(`torchure/objectives/builder.py:10-14`):

| name | file | notes |
|---|---|---|
| `AR` | `objectives/autoregressive.py` | next-token; by default uses the fused loss on `model(ids, return_final_hidden=True)` and `model.lm_head.weight` |
| `masked_diffusion` | `objectives/masked_diffusion.py` | MDLM / LLaDA; needs a model with `causal: false` |
| `flow_matching` | `objectives/flow_matching.py` | rectified flow on image patches (the DiT) |

An objective is a class with `compute_loss(model, batch) -> scalar` and
`target_count(labels)`. The trainer sets `objective.tp` and `objective.cp`
(`torchure/train/trainer.py:114-117`): the fused path bypasses the head
module, so it must do what TP's head hooks would have done
(`tp.head_input`, `tp.vocab_axis`), and under CP it shifts labels on the
full row, slices both ids and labels with `cp.local`, and applies
`cp.loss_scale` (`torchure/objectives/autoregressive.py:74-105`).

`loss/fused_linear_ce.py` computes the head matmul and cross-entropy in row
chunks, producing the loss and the grads of the hidden states and head
weight in the forward pass, so nothing logits-sized outlives a chunk. It has
a vocab-parallel variant, optional per-token weights (masked diffusion), a
logit softcap (Inkling2) and a per-token loss buffer (per-source loss of a
mix).

### Triton kernels

The models and the loss are plain PyTorch. A few hot paths also have a
hand-written Triton kernel, used on CUDA when Triton is importable and the
shapes fit:

| kernel | file | replaces |
|---|---|---|
| fused loss | `loss/fused_linear_ce.py` | `_chunk_fwd`, `_chunk_loss` and the vocab-parallel chunk loop |
| QK-norm + RoPE | `models/rope_triton.py` | `apply_rotary(norm(x))` (Qwen3, OLMo 3) |
| KDA scan | `models/kimi_k31/kda_triton.py` | the rest of `_kda_scan` (Kimi K3.1) |

`triton_kernels: false` turns them all off (`torchure/kernels.py`).
A new kernel needs:

1. the PyTorch version kept beside it, as the fallback and the reference;
2. a parity test of values and every gradient in `tests/triton_kernels.py`,
   which `scripts/gpu_check.py` runs (CI has no GPU);
3. the switch: its call site checks `triton_kernels_enabled()`;
4. an interleaved A/B showing at least 3% end-to-end throughput on a model
   we train, or a real memory saving. Below that, the model code stays plain.

Pipeline parallel supports the `AR` objective only
(`torchure/config.py:443-445`).

## What composes with what

`config.validate` (`torchure/config.py:397-467`) rejects unsupported
launches before any weights are allocated. A model declares the axes it
supports in `parallel_axes`:

| model (registry name) | `parallel_axes` |
|---|---|
| Qwen3 (`qwen3_dense`), Llama 3 (`llama3`), OLMo 3 (`olmo3`), LoopedQwen3 (`looped_qwen3`) | tp, sp, cp, pp |
| Kimi K3.1 (`kimi_k31`), Inkling2 (`inkling2_mini`) | tp (vocab only), ep |
| Qwen3-VL (`qwen3_vl`) | pp |
| Qwen3 DiT (`qwen3_dit`) | none |

`dp_shard` and `dp_replicate` are always allowed. The full list of refused
combinations is in [gpu-status.md](gpu-status.md#refused-by-the-validator).

## Where to read next

- [adding-a-model.md](adding-a-model.md), [adding-a-parallelism.md](adding-a-parallelism.md)
- [config.md](config.md) for every config key, [testing.md](testing.md) for the test scripts
- `tests/trainer.py` runs every layout through the real trainer on CPU and is
  the best executable description of how the pieces compose.
