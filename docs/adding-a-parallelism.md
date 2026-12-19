# Adding a parallelism

What an engine is, the interface the existing six expose to
`torchure/train/parallelize.py`, and every place that has to change to wire
a new one in. References are `path:line` at `a18e5e7`. Read
[architecture.md](architecture.md) first.

There is no engine base class and no plugin registry. The six engines are
plain classes; `ParallelContext` constructs them by name in a fixed order.
Adding one is a handful of explicit edits, listed in the checklist at the
end.

## What an engine is

An engine is a class in `torchure/parallelism/` that:

1. is constructed with the mesh, the name of **one** mesh axis (`dim`), and
   a *plan* supplied by the model;
2. changes the model in place at construction: rewrites parameter shapes,
   registers hooks, replaces a method, or swaps modules;
3. is a **no-op when its axis has size 1**, so callers never special-case it;
4. launches collectives only through `torchure/core/collective.py`, by axis
   name;
5. keeps collectives paired across ranks: every rank issues the same ones in
   the same order, whatever its local data looked like.

It knows nothing about any particular model. Each engine's module docstring
says so and lists the plan keys it accepts; that docstring is the engine's
specification.

| engine | file | constructed as | how it changes the model |
|---|---|---|---|
| `DDP` | `data_parallel.py` | `DDP(model, mesh, dim, bucket_mb, reduce_dtype, dim_of)` | broadcast from coord 0; grad hook per param |
| `FSDP` | `fsdp2.py` | `FSDP(model, mesh, units=..., shard_dim, replicate_dim, ...)` | swaps `param.data` between shard and gathered buffer; forward / backward hooks per unit |
| `TP` | `tensor_parallel.py` | `TP(mesh, **model.tp_plan(...), dim, sequence_parallel, seq_dim, overlap)` | slices weights; hooks on regions, embeddings, heads |
| `CP` | `context_parallel.py` | `CP(mesh, **model.cp_plan(), dim, layout)` | replaces `scaled_self_attention`; pre-hook on positions modules |
| `EP` | `expert_parallel.py` | `EP(mesh, model.ep_plan(), dim)` | slices expert banks; sets `bank.remote` |
| `PP` | `pipeline_parallel.py` | `PP(mesh, model, **model.pp_plan(), dim, schedule, act_dtype, wire_shape)` | replaces what a stage doesn't own with `Absent` |

## The interface `parallelize.py` uses

Not every engine has every member. This is the union, and which engines
provide what.

### Construction on a meta model

On the sharded path the model is on the `meta` device when the engines are
constructed (`torchure/train/parallelize.py:81-86`). An engine that changes
parameter shapes must handle both cases:

- **meta**: replace the `Parameter` with a meta one of the local shape. No
  storage exists yet.
- **real weights** (tests, small models): slice out this rank's part and
  keep an owning copy so the full weight is freed.

`EP._shard` is the shortest example of both branches
(`torchure/parallelism/expert_parallel.py:85-102`).

Because materializing a meta model *replaces the `Parameter` objects*
(`torchure/core/meta.py:12-44`), an engine must not remember parameters by
`id()` across that point. TP and EP record `(module, attribute name, ...)`
and look the parameter up through the module, rebuilding an id map lazily
(`torchure/parallelism/expert_parallel.py:104-114`).

### `finish_init`

Called once after `model.init_weights()` on the sharded path, in the order
FSDP, TP, EP, PP (`torchure/train/parallelize.py:282-289`). Each rank
initialized with its own seed, which is right for its shards; `finish_init`
copies everything that must be *identical* along the engine's axis from one
rank:

| engine | `finish_init` |
|---|---|
| `FSDP.finish_init()` | re-zeros shard padding the init wrote over; broadcasts shards along the replicate axis and buffers along both (`torchure/parallelism/fsdp2.py:252`) |
| `TP.finish_init(model)` | every param not sharded over tp, and all buffers, broadcast from tp coord 0 (`torchure/parallelism/tensor_parallel.py:389`) |
| `EP.finish_init(model)` | every non-expert param and all buffers, from ep coord 0 (`torchure/parallelism/expert_parallel.py:116`) |
| `PP.finish_init()` | the weight tied between the first and last stage (`torchure/parallelism/pipeline_parallel.py:213`) |

If your engine shards parameters, also add its coordinate to the per-cell
seed in `_init_shards` (`torchure/train/parallelize.py:274-280`), or two
shards will be initialized with the same values.

### `sync()`

Called once per optimizer step from `finish_backward`, after the last
backward and before clipping (`torchure/train/parallelize.py:291-301`).
It finishes whatever gradient reduction the engine owes:

| engine | `sync()` |
|---|---|
| `DDP` / `FSDP` | wait for the bucket all-reduces / unit reduce-scatters |
| `PP` | add the other end stage's grad to a tied weight |
| `TP` | all-reduce the grads of `shared` (and, under sp, `seq_local`) params |
| `EP` | divide expert grads by ep |
| `CP` | none: its ranks are data-parallel over tokens, so the DP engine syncs over `dp_cp` |

An engine's `sync` must run after `dp.sync()` if it touches gradients DDP
may still be all-reducing in the background.

### Shard bookkeeping

Three consumers need to know how an engine laid parameters out.

**The global grad norm** (`torchure/train/parallelize.py:303-319`,
`torchure/core/grad_helper.py:10`). A sharded grad's norm is spread over the
ranks of its axis; a replicated one must be counted once.

- `shard_dims_of(param) -> tuple[str, ...]`: the mesh axes this param's grad
  is sharded over. TP, EP and PP have it. The DP engine exposes
  `shard_dims` (the same for every param): `()` for DDP,
  `("dp_shard",)` for FSDP.
- `counts(param) -> bool` (PP only): False leaves this rank's copy out of
  the norm, for a grad that sits on some ranks of an axis but not all.

**The checkpoint layout** (`ShardLayout.of`,
`torchure/checkpoint/layout.py:45-80`). Any engine that cuts parameter
tensors must expose:

- `shard_dims`: a tuple with its one mesh axis, or `()` when inactive;
- `shard_dim_of(param) -> int | None`: the tensor dim the param is cut
  along, or None if this engine does not cut it;
- `full_shape_of(param) -> tuple`: the shape before this engine cut it.

`ShardLayout.of` takes the engines outermost first (TP, EP, then the DP
engine) and supports one shard axis per engine. A new shape-cutting engine
needs a new argument there and a place in that order matching the order it
is applied in `build_model`. `torchure/checkpoint/layout.py` is otherwise
generic: it works on a grid of axes and boxes, not on engine types.

**Who writes checkpoint files**
(`torchure/train/trainer.py:368-396`). `_writes_model_state` lists the axes
a rank must be at coordinate 0 on unless the state is sharded over them;
`_writes_dp_state` lists the axes whose peers hold identical RNG and loader
state. A new axis has to be added to one or both lists.

Engines that hold no parameters differently (CP) need none of this. PP is
special: stages hold different parameters, so each stage is its own
checkpoint *part* (`part="pp{stage}_"`, `torchure/train/trainer.py:166`)
rather than a shard axis.

### Things the DP engines add

`DDP` and `FSDP` are interchangeable behind `self.dp`
(`torchure/train/parallelize.py:96-147`). Both expose `requires_sync` (the
trainer sets it False for all but a step's last microbatch; FSDP ignores
it), `sync()` and `shard_dims`. FSDP also has `prepare_backward()` and
`reshard()`.

### Things only some engines need

- **Hooks into the objective.** The fused loss bypasses the head module, so
  the trainer hands the objective `tp` and `cp`
  (`torchure/train/trainer.py:114-117`) and the AR objective calls
  `tp.head_input`, `tp.vocab_axis`, `cp.set_documents`, `cp.local` and
  `cp.loss_scale` (`torchure/objectives/autoregressive.py:74-105`). An
  engine that changes what the head sees, or which tokens a rank holds,
  needs the same treatment in every objective it supports.
- **Owning the step.** PP replaces the microbatch loop: `PP.step(next_batch,
  compute, num_microbatches, before_last_backward, before_backward)` and
  `PP.evaluate` (`torchure/parallelism/pipeline_parallel.py:261`,
  `torchure/parallelism/pipeline_parallel.py:348`). The trainer branches on
  `self.parallel.pp` in `train_step` and `_evaluate_batches`.
- **Checkpoint-time repair.** `TP.resync` is called before every save
  (`torchure/train/trainer.py:402-409`).

## Wiring a new engine in: every place to touch

In the order a launch reaches them.

**1. The mesh** (`torchure/core/mesh.py`). Add the axis to `AXIS_ORDER`
(`torchure/core/mesh.py:21`). Position matters: the last axis has stride 1,
so its peers are adjacent ranks. If the new axis changes which ranks read
their own data or which ranks hold copies of the same shard, add the
derived axes in `build_mesh` (`torchure/core/mesh.py:163-173`) the way cp
and ep do.

**2. Config** (`torchure/config.py`). Add an options block to `SCHEMA`
(`torchure/config.py:30-131`) if the engine has knobs; value checks go in
`_check_values`. Launch-time rules go in `validate`
(`torchure/config.py:397-467`): divisibility of batch or sequence by the
axis size, and which other axes it cannot be combined with. `validate`
already rejects any axis a model does not list in `parallel_axes`.

**3. The model contract** (`torchure/models/layers.py:22-81`). Add a plan
method to `LanguageModel` that raises `NotImplementedError` with the reason
by default (or returns an empty plan, as `ep_plan` does), document its keys
in the engine's module docstring, and add the axis name to `parallel_axes`
on each model that implements it. See
[adding-a-model.md](adding-a-model.md).

**4. `ParallelContext`** (`torchure/train/parallelize.py`).

- Read the axis size in `__init__` (the mesh drops size-1 axes, so use
  `mesh.sizes.get(axis, 1)`), and decide whether it changes `sync_axis`.
- Add a `_<name>_parallelize` method that returns `None` at size 1.
- Call it at the right point in `build_model`. The order is the design:
  each step works on what the earlier ones left on this rank
  (`torchure/train/parallelize.py:65-68`). Decide also whether the engine
  forces the meta path (`sharded`, line 72).
- Tell the DP engine about it if it changes which ranks hold replicas: the
  FSDP `replicate_dim` choice and DDP's `dim_of`
  (`torchure/train/parallelize.py:103-143`, `_expert_axis` at line 149).
- Add `finish_init` to `_init_shards`, `sync` to `finish_backward`, and
  `shard_dims_of` to `_grad_shard_dims`.
- If it changes the shape of activations between pipeline stages, extend
  `_wire_shape` (`torchure/train/parallelize.py:201-214`).

**5. The trainer** (`torchure/train/trainer.py`). Besides the checkpoint
writer lists above, three loops enumerate mesh axes explicitly and must
reach every rank:

- `_stop_requested` reduces the SIGTERM flag over `("pp", "dp", "cp", "tp")`
  (`torchure/train/trainer.py:466`). `ep` is covered because `dp` includes
  it.
- `_source_losses` sums over `("pp", "dp", "cp")`
  (`torchure/train/trainer.py:766`).
- `_resume` computes the saved number of data ranks from the saved mesh
  (`torchure/train/trainer.py:512-516`).

**6. Checkpoints.** `ShardLayout.of` if the engine cuts tensors (above).

**7. Tests and CI.**

- An engine-level suite, `tests/<name>.py`, in the style of the existing
  ones: spawn one process per rank over gloo, build the engine on a small
  model, and compare against a single-process reference *gradient by
  gradient*. `tests/expert_parallel.py` states its reference in its
  docstring and is a good template. Cover the meta build and a sharded
  checkpoint round trip.
- Scenarios in `tests/trainer.py` (`SCENARIOS`, from line 136): each one
  resumes a DDP reference run's checkpoint on its own mesh through the real
  entrypoint and must log the same losses. This is what catches wiring
  mistakes in steps 4 and 5.
- `tests/config.py` for the new validation rules.
- Name the new test file in `.github/workflows/ci.yml`; the lint job fails
  on any `tests/*.py` it does not mention.

## Composition is the hard part

Each of the existing engines was straightforward alone; the work was in the
pairs. Examples of what composing took, each of which is a place a new
engine may need the same care:

- **PP x FSDP**: a stage's backward runs after later microbatches' forwards,
  by which time FSDP has resharded. `FSDP.prepare_backward` re-gathers, and
  the trainer calls it before every stage backward
  (`torchure/train/trainer.py:706-717`).
- **PP x CP**: activation checkpointing re-runs the ring in backward, which
  masks by the documents of the last batch it was shown, so
  `cp.set_documents` is called again (same function).
- **PP x TP**: a stage's TP plan drops modules the stage does not hold
  (`torchure/train/parallelize.py:232-236`).
- **EP x DP**: expert weights have fewer replicas than dense ones, so both
  DP engines take a per-param axis function.
- **CP x FSDP**: cp ranks hold a full copy of every FSDP shard, so the
  replicate axis becomes `dp_replicate_cp`.
- **TP x fused loss**: the loss reads `lm_head.weight` directly and must
  gather the sequence and handle a vocab-sharded head itself.

Combinations that were not made to work are refused by the validator with
the reason, not left to fail at step 0: see
[gpu-status.md](gpu-status.md#refused-by-the-validator).

## What "done" means here

The bar the existing engines were held to, from the repo's own practice:

1. Gradient parity against a single-process reference on CPU / gloo, in CI.
2. Loss-curve parity through the real trainer in `tests/trainer.py`,
   including resharding resume from a DDP checkpoint.
3. A GPU run over NCCL in bf16, with parity against a single-GPU run and a
   measured throughput and memory number.

CI covers 1 and 2 only: it is CPU and fp32. Several existing engines are at
1 and 2 but not fully at 3. [gpu-status.md](gpu-status.md) records which.
The first NCCL run of CP and PP found a bug that no CPU test could have
(every p2p op failed because the backend name was not set), so step 3 is not
a formality.
