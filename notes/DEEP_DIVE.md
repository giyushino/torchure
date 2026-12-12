# torchure deep dive

A walk through the whole codebase: what each piece does, why it is built that
way, and how the pieces meet. Written against the working tree on top of
`0fe628d` (2026-11-21), including the uncommitted "round 3" changes described
in `notes/CHANGES.md`. Where a behaviour is new or not yet measured on GPUs,
the text says so.

**Reading this against the newer tree:** this is a historical walkthrough.
`train/parallelize.py` now owns model construction and compilation, with
`trainer.parallel.dp` for DDP/FSDP and `.tp`, `.pp`, `.cp`, `.ep` for
the other strategies. `finish_backward` synchronizes DP, PP, TP then EP.
See `models/dense.py` for shared decoder execution and
`checkpoint/layout.py:read_tensor` for the former `_read`. Sharded resume
now opens intersecting files on demand. Chat has an opt-in `--kv-cache`.
See [the design work log](DESIGN_LOG.md) for scope and verification.

Reading order follows a training step from the outside in. Each section names
the files it covers, so you can read the code alongside.

Contents

1. [The 30-second picture](#1-the-30-second-picture)
2. [Entry point and config](#2-entry-point-and-config)
3. [The trainer](#3-the-trainer)
4. [Core: mesh, collectives, placements](#4-core-mesh-collectives-placements)
5. [The dataloader](#5-the-dataloader)
6. [Models: shared layers, Qwen3, OLMo 3](#6-models-shared-layers-qwen3-olmo-3)
7. [Kimi K3.1: KDA, MLA, latent MoE, attention residuals](#7-kimi-k31-kda-mla-latent-moe-attention-residuals)
8. [The loss: fused linear + cross-entropy](#8-the-loss-fused-linear--cross-entropy)
9. [Parallelism: DDP, FSDP2, TP, EP](#9-parallelism-ddp-fsdp2-tp-ep)
10. [Optimizer, schedule, grad clipping](#10-optimizer-schedule-grad-clipping)
11. [Checkpointing and resume](#11-checkpointing-and-resume)
12. [Experimental architectures: VLM, looped, masked diffusion](#12-experimental-architectures-vlm-looped-masked-diffusion)
13. [Inference and profiling](#13-inference-and-profiling)
14. [Tests and CI](#14-tests-and-ci)
15. [Appendix: one microbatch, tensor by tensor](#15-appendix-one-microbatch-tensor-by-tensor)
16. [Loose ends found while reading](#16-loose-ends-found-while-reading)

---

## 1. The 30-second picture

```
train.py ── init_process_group ── Trainer(config)
                                     │
   load_config + validate            │  config.py
   build_mesh                        │  core/mesh.py
   build model (maybe on `meta`)     │  models/*
   TP / EP rewrite shapes            │  parallelism/tensor_parallel.py, expert_parallel.py
   DDP or FSDP attach hooks          │  parallelism/data_parallel.py, fsdp2.py
   init weights (per-shard seeds)    │
   torch.compile each block          │
   objective, optimizer, scheduler   │  objectives/, loss/, optimizer/
   MixtureLoader + CUDAPrefetcher    │  dataloader/*
   Checkpointer (+ resume)           │  checkpoint/checkpointer.py
                                     ▼
 train_step:  for each microbatch:  batch → autocast(bf16) → model → fused CE → backward
              parallel.sync() → tp.sync() → ep.sync() → clip → optimizer → scheduler
```

Three ideas run through everything:

- **One code path.** Single GPU is `world_size == 1`, not a special case. A
  process group and a mesh always exist; collectives over a size-1 axis are
  skipped.
- **Hooks, not wrappers.** DDP, FSDP, TP and EP never wrap the model or change
  its `forward`. They register module hooks and grad hooks, and (for sharding)
  replace a parameter's storage. The model files stay plain PyTorch.
- **The model declares, the engine acts.** A model subclasses
  `LanguageModel` (`models/layers.py`) and exposes a small contract
  (`blocks`, `norm`, `lm_head.weight`, `init_weights()`, `tp_plan()`,
  optionally `ep_plan()` and `balance_step()`). The parallelism code reads no
  other attribute names.
- **Determinism by arithmetic.** Wherever ranks must agree without talking
  (which data each reads, the order collectives are issued, how a checkpoint
  is cut), the answer is a pure function of `(seed, step, rank coordinates)`
  rather than a message.

Runtime dependencies are `torch==2.10`, `numpy`, `tokenizers`, `pyarrow`
(`pillow` and `wandb` are optional extras). There is no `datasets`, no torch
`DataLoader`, no Accelerate.

---

## 2. Entry point and config

### `torchure/train/train.py`

- Sets `MASTER_ADDR`, `MASTER_PORT`, `RANK`, `LOCAL_RANK`, `WORLD_SIZE` with
  `setdefault`, so a plain `python -m torchure.train.train` behaves like a
  one-process `torchrun`.
- Sets `NCCL_P2P_LEVEL=SYS` by default. On some PCIe boxes NCCL otherwise
  falls back to shared memory across the host bridge (8.4x all-reduce
  bandwidth difference measured on an 8x A40 node).
- Calls `torch.cuda.set_device(local_rank)` **before**
  `dist.init_process_group`, otherwise every rank's NCCL context lands on
  GPU 0.
- Builds a `Trainer`, then runs `trainer.train()` or, with `--steps N`,
  `trainer.train_n_step_test(N, warmup_steps)` (benchmark mode: no
  checkpointing, no wandb; prints throughput, peak memory and a
  steady-state tok/s past `--warmup-steps`; section 3.6).
- The whole run is inside `try / finally: dist.destroy_process_group()`.

### `torchure/config.py`

A run is one JSON file. `load_config(path)` does four things:

1. **Inheritance** (`_read`, `_merge`). `"base": "other.json"` is resolved
   relative to the file, recursively, with cycle detection. Dicts merge key
   by key; everything else replaces. `mesh` is the exception (`_WHOLE`): a
   variant's mesh replaces the base's whole, because merging two meshes would
   keep axes the variant meant to drop.
2. **Schema check** (`_check` against `SCHEMA`). Each schema leaf is a
   default value, `REQUIRED`, or `FREE` (a dict passed through as kwargs for
   something else). An unknown key is an error that names the closest known
   key via `difflib`.
3. **Kwarg check** (`_check_kwargs`). The `FREE` blocks (`model.config`,
   `objective.config`, `optimizer.scheduler`) are checked against the
   `__init__` signature of the class they will be passed to, so a typo in a
   model hyperparameter fails at load time, not after the mesh is built.
4. **Value check** (`_check_values`): enums, `source` xor `mix`,
   `global_batch_size % micro_batch_size == 0`, positive mesh sizes.

`validate(config, world_size)` is separate because it needs the launched rank
count. It checks everything that would otherwise show up as a hang or a shape
error at step 0:

- the mesh's product equals `world_size`;
- `pp` and `cp` are size 1 (not implemented);
- `parallelism: "fsdp"` needs `dp_shard > 1`;
- `tp > 1` and `ep > 1` together are rejected;
- `global_batch_size` divides by `micro_batch_size x data ranks`;
- sequence parallel needs `seq_len % tp == 0`; `sp_dim: "batch"` needs
  `micro_batch_size % tp == 0`;
- `num_experts % ep == 0`.

The result is a plain dict. It is saved inside every checkpoint and sent to
wandb.

Config keys worth knowing:

| key | meaning |
|---|---|
| `mesh` | axis sizes: `dp_replicate`, `dp_shard` (or `dp` as shorthand for `dp_shard`), `tp`, `ep` |
| `parallelism` | `"ddp"` or `"fsdp"`: how the dp axes hold the model |
| `ddp.bucket_mb`, `ddp.reduce_dtype` | bucket cap; dtype grads are all-reduced in |
| `fsdp.param_dtype`, `fsdp.reduce_dtype`, `fsdp.prefetch` | gathered-weight dtype, grad wire dtype, units gathered ahead |
| `fsdp.reshard_after_forward` | `true` (default) frees gathered weights after each unit's forward; `false` keeps them until backward (section 9.2) |
| `tp.vocab_parallel`, `tp.sequence_parallel`, `tp.sp_dim`, `tp.overlap` | see section 9.3 |
| `compile`, `compile_mode` | per-block `torch.compile` |
| `activation_checkpointing` | recompute block activations in backward |
| `doc_mask` | attend within documents only |
| `data.*` | section 5.2 |
| `checkpointing.*` | section 11 |
| `log_every` | steps per log window (10) |
| `seed` | model init and per-rank RNG streams (67) |
| `wandb.enabled`, `.project`, `.entity` | optional logging, rank 0 only |

### A resolved example

`configs/qwen3_dense_climbmix_fsdp_h100.json` is 30 lines:

```json
{ "base": "qwen3_dense_climbmix.json", "doc_mask": true,
  "mesh": {"dp_shard": 4}, "parallelism": "fsdp",
  "optimizer": {"scheduler": {"warmup_ratio": 0.01, "total_steps": 42000}},
  "data": {"global_batch_size": 32, "micro_batch_size": 8},
  "fsdp": {"param_dtype": "bfloat16", "reduce_dtype": "float32", "prefetch": 1},
  "checkpointing": {"save_steps": 6000}, "run_name": "climbmix_fsdp_h100" }
```

After `load_config` it is the base's model, optimizer (`adamw`, lr 3e-4,
betas 0.9/0.95, weight decay 0.1, `max_norm` 1.0), objective and data
source, with: `mesh` replaced whole by `{"dp_shard": 4}` (the base's
`{"dp": 1}` is gone, not merged); `optimizer.scheduler` merged key by key
(`type: "wsd"` and `decay_ratio: 0.1` survive from the base, `warmup_ratio`
and `total_steps` are overridden); `data` merged the same way; and every
key the file never mentions filled from `SCHEMA` (`compile: true`,
`tp.*`, `ddp.*`, `fsdp.reshard_after_forward: true`, `data.workers: null`,
`checkpointing.async_save: true`, ...).

### Configs in the repo

All but four inherit from `qwen3_dense_climbmix.json` (Qwen3 0.6B, one GPU,
ClimbMix from the hub, `seq_len` 4096, 100 steps).

| config | model | mesh / parallelism | notes |
|---|---|---|---|
| `qwen3_dense_climbmix` | Qwen3 0.6B | `dp: 1` | the root config |
| `qwen3_dense` | same | same | dolma3 instead of ClimbMix |
| `qwen3_100m_laptop` | Qwen3 12 layers x 512 | `dp: 1` | `seq_len` 2048, lr 1e-3, 5000 steps, `keep_last_n: 2` |
| `qwen3_dense_climbmix_ddp` | 0.6B | `dp: 8`, ddp | global batch 16 |
| `qwen3_dense_climbmix_ddp_a6000` | 0.6B | `dp: 8`, ddp | 16k steps, wandb |
| `qwen3_dense_climbmix_ddp_h100` | 0.6B | `dp: 4`, ddp | micro 4, global 32, 42k steps, `doc_mask` |
| `..._ddp_h100_continue` | 0.6B | `dp: 4`, ddp | `resume: "auto"` with `resume_scheduler` and `resume_dataloader` false, 84k steps: extends the run above under a new schedule; plain causal because it resumes a causal run |
| `qwen3_dense_climbmix_fsdp_h100` | 0.6B | `dp_shard: 4`, fsdp | micro 8, `doc_mask` |
| `qwen3_dense_climbmix_hsdp_h100` | 0.6B | `dp_replicate: 2, dp_shard: 2`, fsdp | micro 4, `doc_mask` |
| `qwen3_dense_climbmix_tp_h100` | 0.6B | `dp_shard: 2, tp: 2`, fsdp | vocab + sequence parallel, `doc_mask` |
| `qwen3_4b_dense_climbmix_ddp` | Qwen3 36 layers x 2560 | `dp: 4`, ddp | micro 1, global 16 |
| `qwen3_dense_mix_smoke` | 0.6B | `dp: 1` | `data.mix: mixes/example_mix.py` |
| `olmo3_7b_dolma` | OLMo 3 7B | `dp: 1` | own root config |
| `kimi_k31_4b_climbmix` | Kimi 4B | `dp: 4`, ddp | `compile: false`, activation checkpointing; own root |
| `kimi_k31_4b_climbmix_fsdp_ep` | Kimi 4B | `dp_shard: 2, ep: 2`, fsdp | |
| `qwen3_vl_coco`, `_ddp_h100` | Qwen3 + SigLIP | `dp: 1` / `dp: 4` | COCO captions, `seq_len` 128; own root |
| `looped_qwen3_climbmix`, `_ddp_h100` | looped 2 + 4x6 + 2 | `dp: 1` / `dp: 4` | own root |
| `qwen3_diffusion_climbmix`, `_ddp_h100` | 0.6B, `causal: false` | `dp: 1` / `dp: 4` | `masked_diffusion` objective |

---

## 3. The trainer

`torchure/train/trainer.py`. Module import time sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and enables TF32 for the
fp32 matmuls that bf16 autocast leaves alone.

### 3.1 Construction order

The order in `Trainer.__init__` matters; several steps depend on the one
before.

1. `load_config`, `validate`, `torch.manual_seed(seed)`.
2. `build_mesh(config["mesh"])`. `dp_size = mesh.size("dp")`; `tp_size` and
   `ep_size` default to 1 because the mesh drops size-1 axes.
3. Tokenizer (`Tokenizer.from_pretrained`).
4. `_build_model()` (below).
5. `model.activation_checkpointing` set from config. With `doc_mask`, the
   trainer asserts `model.supports_doc_mask` and that the model is causal
   (`doc_mask` cannot be combined with `causal: false`), then sets
   `model.doc_mask_eos` to the eos id.
6. Reseed: `torch.manual_seed(seed + 1 + dp_coordinate)`. Every data rank
   gets its own random stream after init; TP peers share a dp coordinate and
   so share a stream.
7. `_compile(model)`: `block.forward = torch.compile(block.forward)` for each
   block, and `model.norm.compile()`. It compiles `forward`, not the module:
   `module.compile()` would trace FSDP's hooks, which must stay eager.
   Identical blocks share one graph, and the graph boundaries match FSDP's
   units.
8. Objective (and `objective.tp = self.tp`, because the fused loss bypasses
   the head module and so bypasses TP's head hooks).
9. Optimizer, scheduler.
10. Dataloader. Asserts the sources' eos id equals `data.eos_token`'s id.
11. `microbatches_per_step = global_batch_size / (micro_batch_size x dp_size)`.
12. `Checkpointer`, then `_resume()` (returns the step to start at).
13. wandb (rank 0 only, after `_resume` so it can reattach to the saved run
    id).
14. `CUDAPrefetcher`, **after** resume, because it pulls a batch immediately
    and the loader's position must already be restored.

### 3.2 Building the model: two paths

`_build_model` picks between:

**Plain DDP** (no FSDP, TP or EP): build on the GPU, `init_weights()`,
then `DDP(...)`, which broadcasts rank 0's weights to everyone.

**Anything sharded** (FSDP, TP or EP): no rank should ever hold the full
weights, so:

```
with torch.device("meta"): model = build_model(...)   # shapes only, no storage
tp = TP(mesh, **model.tp_plan(...))                   # rewrites shapes on meta
ep = EP(mesh, model.ep_plan())                        # rewrites shapes on meta
if fsdp:  FSDP(...)          # allocates only this rank's shards
          _init_shards()
else:     materialize(model) # core/meta.py: real storage at the (tp/ep-cut) shapes
          _init_shards()
          DDP(...)           # replicates what tp/ep left
```

TP and EP cut first; FSDP then shards whatever is left on the rank along
`dp_shard`. With `mesh.ep > 1` on a dense model, `ep_plan()` returns the
base class's empty list and the trainer asserts with "expert parallel needs
a moe model".

`_init_shards` seeds each rank by its **shard cell**,

```
cell = ((dp_shard coord) * tp_size + tp coord) * ep_size + ep coord
torch.manual_seed(seed + cell)
```

so different shards of one weight get different random values, then runs
`model.init_weights()` on the shards, then calls `finish_init()` on FSDP, TP
and EP in that order. Each `finish_init` broadcasts whatever is supposed to
be *replicated* along its axis (HSDP replicas, params TP did not cut, dense
params under EP, buffers) from coordinate 0, so replicas agree regardless of
what each rank's RNG produced.

This is why every model's `init_weights` must be **elementwise**
(`normal_`, `zeros_`, `ones_`, a scalar `mul_`): it runs on a shard and
cannot depend on the full weight's shape.

`core/meta.py: materialize` replaces each meta `nn.Parameter` once, wherever
it is registered, so a tied weight stays tied, and returns
`{id(new param): original shape}`.

### 3.3 One optimizer step

```python
def train_step(self):
    self.parallel.requires_sync = False
    for _ in range(microbatches_per_step - 1):
        loss += self.micro_train_step()
    self.parallel.requires_sync = True      # only the last microbatch syncs (ddp)
    loss += self.micro_train_step()
    self.parallel.sync()                    # wait for grad collectives
    if self.tp: self.tp.sync()              # all_reduce grads of shared params
    if self.ep: self.ep.sync()              # divide expert grads by ep
    grad_norm = clip_grad_norm(params, mesh, max_norm, shard_dims_of=...)
    self.optimizer.step(); self.optimizer.zero_grad(); self.scheduler.step()
    return {"loss": loss, "grad_norm": grad_norm, **self._balance_experts()}
```

`micro_train_step` pulls a batch from the prefetcher, runs
`objective.compute_loss` under `torch.autocast(bfloat16)`, divides by
`microbatches_per_step`, and calls `backward()`.

Ordering constraints:

- `tp.sync()` comes after `parallel.sync()`: DDP may still be all-reducing
  those same grad tensors in the background until its `sync()` returns.
- Clipping comes after all three syncs, because only then is every `.grad`
  the final (sharded or replicated) gradient.

`_balance_experts` calls `model.balance_step(reduce)` (MoE router-bias
balancing, section 7.4). The `LanguageModel` base returns `{}`, so a dense
model needs no special case. `reduce` all-reduces expert loads over `dp` so
every rank applies the same bias update.

**Gradient accumulation arithmetic.** Each microbatch's loss is divided by
`microbatches_per_step` before `backward()`, and DDP / FSDP average
gradients over the data ranks. So the gradient the optimizer sees is the
mean over all `global_batch_size` rows, regardless of how the batch is cut
into microbatches and ranks. (Exactly so when every microbatch has the same
number of scored tokens, which holds for packed text.)

### 3.4 The step loop

`_run_steps` keeps loss, grad norm and extra metrics **on the GPU** and only
calls `.item()` at log points, so the CPU can queue work ahead of the GPU.
At a log / save / stop point it all-reduces the loss sum over `dp` (avg),
divides by the window length, prints and logs on rank 0, and resets.
Step time is averaged over the log window and excludes checkpoint saves.

`tokens_per_step = seq_len x global_batch_size`; `tps = tokens_per_step /
step_time`.

### 3.5 SIGTERM

`train()` installs `_on_sigterm`, which only sets a flag. Ranks receive the
signal at different times, so `_stop_requested()` all-reduces the flag with
`max` over `dp` (and `tp`): every rank sees the same answer on the same step.
That costs a host sync, so it runs every `stop_check_every` steps (default
`log_every`). A stop turns the current step into a log + save point, then
breaks. A second SIGTERM more than 5 s after the first restores the default
handler and kills the process; the 5 s window exists because one kill often
arrives twice (directly, and forwarded by torchrun).

`train()`'s `finally` waits for the last async checkpoint write and finishes
the wandb run, so a crash shows as crashed rather than "running".

### 3.6 Benchmark mode

`_run_steps` returns its log windows as `(last step, steps, seconds)`.
`train_n_step_test(n_steps, warmup_steps)` runs `n_steps` without
checkpointing and then reports the mean tok/s over the windows that
**start** at or after `warmup_steps` (default `min(20, n_steps // 2)`),
leaving out compile, allocator and clock warmup:

```
uv run -m torchure.train.train --config <cfg> --steps 60
...
steady tps (steps 21-60): <tok/s>
```

With `log_every: 10` and `--steps 60` the windows end at 10, 20, ..., 60;
the ones starting at step 20 or later are the last four, so the number
covers steps 21-60. `AGENTS.md` and `notes/CHANGES.md` set the rule for
performance claims: compare this number between runs with the same warmup
and step count, **interleaved** A/B/A/B on real GPUs.

### 3.7 Timing and logging helpers

`@debug_time` (`utils.py`) prints how long a call took, on rank 0 only. It
wraps `_build_mesh`, `_build_model`, `_compile`, `_build_dataloader`,
`checkpoint` and `train_n_step_test`, so a launch prints where startup time
went.

`_log_metrics` sends to wandb: `train/loss`, `train/grad_norm`, `train/lr`,
`train/tokens`, `perf/tps`, `perf/step_time`, `perf/peak_mem_gib`, the mix
weights as `mix/<name>` (if there is more than one source) and any extra
metrics from `train_step` (the MoE balance stats). The wandb step is the
count of **completed** steps, the same convention as checkpoints; wandb
silently drops logs at a step at or below the last one, so the two must
agree after a resume.

### 3.8 Precision: what runs in which dtype

| thing | dtype | why |
|---|---|---|
| master weights, Adam moments | fp32 | optimizer precision |
| forward / backward compute | bf16 | `torch.autocast(bfloat16)` around `compute_loss` |
| residual stream | bf16 | `to_compute_dtype(token_emb(x))` (section 6.2) |
| RoPE tables, q/k L2 norms, KDA state, softmax in the loss | fp32 | numerically sensitive |
| FSDP gathered weights | `fsdp.param_dtype` (bf16) | half the bytes on the wire and in memory |
| gradients on the wire | `ddp.reduce_dtype` / `fsdp.reduce_dtype` (fp32 by default) | optional bf16 halves comm |
| `.grad` at `optimizer.step()` | fp32 | |
| fp32 matmuls that autocast leaves alone | TF32 | `allow_tf32`, `set_float32_matmul_precision("high")` |

---

## 4. Core: mesh, collectives, placements

### 4.1 `core/mesh.py`

The world's ranks are arranged as an n-d grid with named axes, laid out
row-major: the **last axis varies fastest**, so its peers are adjacent ranks.

```
spec {"dp": 2, "tp": 4}     strides {"dp": 4, "tp": 1}
rank 5 → dp coordinate 1, tp coordinate 1
its tp group is ranks [4,5,6,7]; its dp group is ranks [1,5]
```

- `strides[axis]` is how far apart in rank two neighbours along that axis
  are. `coordinate(axis) = (rank // stride) % size`.
- Along each axis a rank belongs to exactly one `ProcessGroup`: the ranks
  sharing its coordinates on every *other* axis. `dist.new_group` is itself
  collective, so every rank creates every group in the same order and keeps
  the ones it is in.
- `flatten(axes, name)` registers a **virtual axis** treating several axes as
  one row-major axis. It buckets ranks by "rank minus its offset along
  `axes`", creates one group per bucket, and records this rank's index in
  `_flat_coords` (strides cannot express a flattened coordinate).

`build_mesh(spec)` is what the trainer uses:

- puts axes in the fixed `AXIS_ORDER = (pp, dp_replicate, dp_shard, cp, tp, ep)`;
- reads `dp: N` as `dp_shard: N`;
- drops size-1 axes (each costs `world_size` `new_group` calls), except
  `dp_replicate` and `dp_shard`, which `flatten` needs;
- adds derived axes:

| axis | made of | used for |
|---|---|---|
| `dp` | `dp_replicate x dp_shard` (`x ep` under EP) | every rank that reads its own data: dataloader split, loss averaging, dense grad sync |
| `dp_expert` | `dp_replicate x dp_shard` (only with EP) | ranks holding a replica of the same experts |
| `dp_replicate_ep` | `dp_replicate x ep` (only with EP) | ranks holding a whole replica of a dense FSDP shard |

**Worked example: `{"dp_replicate": 2, "dp_shard": 2, "tp": 2}`, 8 ranks.**
Strides are `tp: 1`, `dp_shard: 2`, `dp_replicate: 4`, so rank `r` sits at
`(r // 4, (r // 2) % 2, r % 2)`.

| axis | groups (member ranks) |
|---|---|
| `tp` | [0,1] [2,3] [4,5] [6,7] |
| `dp_shard` | [0,2] [1,3] [4,6] [5,7] |
| `dp_replicate` | [0,4] [1,5] [2,6] [3,7] |
| `dp` (flattened) | [0,2,4,6] [1,3,5,7] |

Rank 6 is at `(1, 1, 0)`: its `tp` peer is rank 7 (same data, other half of
each TP-split weight), its `dp_shard` peer is rank 4 (holds the other FSDP
shard of the same replica), its `dp_replicate` peer is rank 2 (holds the
same shard in the other replica), and its `dp` coordinate is 3, so it reads
data stream 3 of 4. Ranks 6 and 7 share that coordinate and get identical
batches.

**With expert parallel: `{"dp_shard": 2, "ep": 2}`, 4 ranks.** `ep` groups
are [0,1] [2,3]; `dp_shard` groups are [0,2] [1,3]; `dp` is all four ranks
(each reads its own data); `dp_expert` is [0,2] [1,3] (the copies of one
expert slice); `dp_replicate_ep` is [0,1] [2,3] (the ranks holding a whole
copy of one dense shard).

### 4.2 `core/collective.py`

The only module that calls `torch.distributed` communication ops. Callers
pass `(tensor, mesh, axis_name)`, never a `ProcessGroup`.

| collective | per-rank size | notes |
|---|---|---|
| `all_reduce` | same, in place | `"avg"` is emulated on gloo (divide locally, then sum) |
| `broadcast` | same, in place | `src` is a coordinate within the group, not a global rank |
| `all_gather` | x g | concatenates along `gather_dim`, ordered by coordinate; optional caller-owned `output_tensor` |
| `reduce_scatter` | / g | reduce, then keep your coordinate's shard along `scatter_dim` |
| `all_to_all` | same | even (a transpose) or uneven with `input_splits` / `output_splits` (EP's token dispatch) |
| `ring_send_recv` | same | send to coord+1, receive from coord-1, batched so it cannot deadlock |
| `barrier` | | |

`async_op=True` returns `(tensor, work)`; the tensor is garbage until
`work.wait()`.

The identity `all_gather(reduce_scatter(x)) == all_reduce(x)` is tested and
is exactly FSDP's decomposition of DDP's all-reduce.

`MeshLike` is a `Protocol` (`size`, `get_group`, `coordinate`) so tests can
pass a stand-in.

### 4.3 `core/placement.py` and `core/dtensor.py`

A **placement** says how one tensor is laid out along one mesh axis:

- `Shard(dim)`: split evenly along tensor dim `dim`; coordinate `c` holds
  chunk `c`. Negative dims are rejected so `Shard(-1)` and `Shard(1)` cannot
  describe the same layout yet compare unequal.
- `Replicate()`: every rank holds the whole tensor.
- `Partial(op)`: every rank holds a contribution; the true value is their
  reduction. An unreduced gradient is `Partial`.

They are frozen dataclasses: hashable, comparable by value. Pure local math
lives here (`local_shape`, `global_shape`, `local_slice`).

`padded_chunk(global_size, group_size, coord) -> (length, start, valid)` is
the opt-in padded layout for a dim that does not divide evenly: every rank
holds `ceil(global / group)` rows, of which the first `valid` are real. FSDP
and the checkpointer both use it.

`DTensor` is `(local_tensor, mesh, mesh_dims, placements)` with an explicit
`redistribute`. Unlike PyTorch's `DTensor` it is **not** a
`__torch_dispatch__` subclass: placements are not propagated through ops.
The redistribute table is one collective per cell:

| from → to | collective |
|---|---|
| `Shard(d)` → `Replicate` | `all_gather(gather_dim=d)` |
| `Replicate` → `Shard(d)` | local slice, no comm |
| `Partial(op)` → `Replicate` | `all_reduce(op)` |
| `Partial(op)` → `Shard(d)` | `reduce_scatter(op, scatter_dim=d)` |
| `Shard(i)` → `Shard(j)` | `all_to_all(split_dim=j, concat_dim=i)` |

There are no transitions *into* `Partial`.

In practice the training hot paths (FSDP, TP) call collectives directly
because they know exactly which one they want. `Shard` and `padded_chunk`
are used everywhere; `DTensor` itself is the vocabulary and the tested
reference, and the optimizer never sees one.

### 4.4 `core/grad_helper.py`

`clip_grad_norm` is in section 10.

---

## 5. The dataloader

Files: `dataloader/{builder,mixture,sources,shards,prefetcher,tokenize_shards}.py`.
Notes: `notes/DATA_LOADING.md`, `notes/DATA_MIXING.md`.

There is one loader, `MixtureLoader`. A single dataset (`data.source`) is a
mix of one source at weight 1. There is no torch `DataLoader`, no Hugging
Face `datasets`, and nothing is downloaded ahead of time or written to disk.

### 5.1 Why it is built this way

The loader it replaced was `datasets.load_dataset(streaming=True)` → shuffle
buffer → `split_dataset_by_node` → `.map` packing → a `StatefulDataLoader`
with spawn workers. Its problems, each of which a design decision below
answers:

| old problem | cause | answer here |
|---|---|---|
| resume took minutes | a streamed shard has no seek; HF re-downloads and re-parses every record already consumed in the shard | blocks are byte ranges; state is three integers per source; resume refetches one window |
| `resume_dataloader: false` replayed the run's own data | same seed, epoch 0 | `reseed(seed + step)` |
| every rank read the whole stream | ranks get whole shards only when dp divides the shard count (COCO: 182 shards over 4 ranks) | blocks are dealt round-robin to ranks, disjoint |
| weak shuffle | a 1000-doc buffer over a stream that may be sorted by topic | a full per-epoch block permutation plus a row shuffle within windows of several blocks |
| slow start | 30 s (ClimbMix) to 110-180 s (COCO) to the first batch | 4-14 s |
| static mixing | `interleave_datasets(probabilities=...)` has no schedule | a Python `weights(step, total_steps)` function |

The single idea: **random access**. Once a block of data is addressable by a
byte range, resume, rank splitting, shuffling and mixing are all arithmetic
on block indices, and every rank can do that arithmetic independently.

### 5.2 Config keys (`data.*`)

| key | default | meaning |
|---|---|---|
| `source` | `null` | one dataset: a location string, or `{"path", "files", "text_field", "image_field", "window_blocks"}` |
| `mix` | `null` | path to a mix script (several sources, scheduled). Exactly one of `source` / `mix` |
| `tokenizer` | required | a `tokenizers` name on the hub, e.g. `Qwen/Qwen3-0.6B` |
| `eos_token`, `pad_token` | required | token strings; eos ends every document, pad fills caption rows |
| `seed` | 42 | seeds block order, window shuffles and step plans |
| `global_batch_size` | required | rows per optimizer step, over all ranks |
| `micro_batch_size` | required | rows per backward, per rank |
| `seq_len` | required | tokens per row |
| `block_mb` | 16 | bytes per range request (token shards, JSONL) |
| `window_blocks` | 4 | blocks per shuffle window (a source can override) |
| `prefetch_windows` | 2 | windows downloading ahead of the current one |
| `fetch_threads` | 8 | threads that download / tokenize / decode |
| `workers` | `null` | processes that fetch instead of the threads. `null` picks **8 for image sources, 0 for text**; a number overrides |

Locations, anywhere a path is accepted:

```
/abs/or/relative/dir                      local disk (pread)
https://host/prefix                       any server that honours Range (r2, s3, a cdn)
hf://datasets/<org>/<name>[/<subdir>]     the hub; HF_TOKEN is sent if set
<any of the above>/file.jsonl             a single file
```

### 5.3 Layers and startup

```
MixtureLoader            per-step plan: which source each row comes from
  └─ SourceStream        one rank's endless shuffled row stream over one source
       └─ Source         blocks + fetch(block) → {key: array of rows}
            └─ Reader    byte-range reads: local pread or http Range
CUDAPrefetcher           host → device copy on a side stream, one batch ahead
```

What `MixtureLoader.__init__` does, in order:

1. Load the mix: `load_mix(path)` imports the script as a module and checks
   it has a non-empty `SOURCES` dict and a callable `weights`. For
   `data.source` it synthesizes `SOURCES = {"data": spec}` and a constant
   weight function. The script's text (or the source spec as JSON) is kept
   as `mix_text` for the checkpoint.
2. Compute `micro_per_step = global_batch / (micro x dp_size)`.
3. Resolve eos / pad ids through the tokenizer, build one `RowConfig`.
4. Create the fetch `ThreadPoolExecutor(fetch_threads)`.
5. **Open every source in parallel** on that pool (`open_source`). Listing a
   hub dataset and reading parquet footers is a few seconds of round trips
   per source.
6. Check the sources agree on `eos_id` and on their row keys (text and image
   sources cannot be mixed).
7. Decide on worker processes (section 5.9) and build a `submit(block) →
   Future` function per source.
8. Create one `SourceStream` per source.
9. Zero the plan state: `micro_index`, `_credit`, `_next_step`.

Nothing is fetched until the first `next()`.

### 5.4 `Reader` (`shards.py`)

Byte-range reads of one source's files, shared by every fetch thread.

- **Local**: `os.pread`; a short read is an `OSError`.
- **`hf://`**: `resolve()` rewrites it to
  `https://huggingface.co/datasets/<org>/<name>/resolve/main[/<subdir>]`.
- **HTTP** (`_http_read`), a hand-written loop over `http.client`:
  - One **kept-alive connection per (scheme, host, thread)** in a
    `threading.local`. A failed request drops the connection.
  - **Redirect cache.** The hub answers every resolve URL with a redirect to
    a presigned CDN URL. The target is cached per file in `_redirects`; up to
    5 hops are followed. If a cached target answers 401/403/404 (the
    signature expired) the entry is dropped and the original URL is resolved
    again.
  - **Auth stays home.** `HF_TOKEN` is attached only when the request's host
    equals the original URL's host, so it never reaches the CDN. The
    separate `get()` path (used for listings and size probes) does the same
    through `_StripAuthOnRedirect`.
  - **Validation.** With a `Range` header the status must be 206: a server
    that ignores `Range` and answers 200 with the whole file is an error, not
    a silent full download. A body shorter than requested is retried.
  - **Retries**: 408/425/429/500/502/503/504 and connection errors, up to 8
    times, exponential backoff `0.5 * 2^(attempt-1)` s with jitter in
    `[0.5, 1.5)`, capped at 60 s. Any other 4xx raises immediately; 404 is
    `FileNotFoundError`.
- `size(path)` uses `os.path.getsize` locally and a one-byte range read's
  `Content-Range` over HTTP.
- `__getstate__` / `__setstate__` drop and recreate the thread-local, so a
  `Reader` (and the source holding it) can be pickled to worker processes.

Measured, a 3.5 MB range read from the hub: 0.38 s with a new connection
through the resolve URL, 0.29 s to the CDN URL with a new connection,
**0.08 s** to the CDN URL over a kept-alive connection.

### 5.5 Opening a source (`sources.open_source`)

`parse_spec` turns a string or dict into a `SourceSpec(path, files,
text_field="text", image_field=None, window_blocks=None)`; unknown keys are
an error. Then:

1. **Single file?** If the path ends in a known extension, the location is
   split into directory + file name (handling `hf://`, URLs and local paths
   separately) and the file's size is probed.
2. **Otherwise, token shards?** Probe for `index.json` (a read over HTTP, an
   `isfile` locally). If present: build a `TokenSource`, assert no
   `image_field`, and assert the recorded tokenizer equals the config's.
3. **Otherwise, raw files.** `list_files` walks the directory locally, or
   pages through the hub's tree API
   (`/api/datasets/<org>/<name>/tree/<rev>/<subdir>?recursive=true`,
   following `Link: rel="next"`). Plain HTTP directories cannot be listed:
   point at one file, a token-shard directory, or an `hf://` location. Files
   are filtered to known extensions and then by the optional `files` glob
   (`fnmatch`).
4. All remaining files must be **one kind**; otherwise the error says to use
   `files` to pick.
5. An `image_field` requires parquet and a model with a vision tower.
6. Dispatch: `.jsonl` → `JsonlSource`, `.parquet` → `ParquetSource`,
   `.jsonl.zst` / `.jsonl.gz` → `CompressedJsonlSource`.

Every source exposes the same surface to `mixture.py`:

```
source.blocks         descriptors; a pure function of the files, identical on every rank
source.fetch(block)   {key: array}, one row per leading index; deterministic
source.keys           ("input_ids",) or ("input_ids", "labels", "pixel_values")
source.eos_id
source.window_blocks  default blocks per shuffle window, or None for the loader's
```

Two properties carry the whole design: `blocks` must be **identical on
every rank** (so ranks can split them without talking), and `fetch` must be
**deterministic** (so resume can refetch a block and get the same rows).

### 5.6 The source kinds

| kind | block descriptor | block size | a resume refetches |
|---|---|---|---|
| `*.jsonl` | `ByteRange(file, start, end)` | ~`block_mb` of text | one 16 MB range |
| `*.jsonl.zst` / `.gz` | `WholeFile(file)` | a whole file | one file (dolma: ~85 MB) |
| `*.parquet` | `RowGroup(file, group)` | one row group | one row group |
| `index.json` + `*.bin` | `Block(file, row, num_rows)` | ~`block_mb` of tokens | one range |

**JSONL without an index** (`JsonlSource`). Blocks are fixed byte ranges
(`_make_blocks`: at least 4096 bytes, halved until there are at least
`dp_size` blocks). A block `[start, end)` owns the lines that *start* in it
(`lines`):

```
read [start-1, end)
if start > 0:  cut everything up to and including the first newline
               (if byte start-1 IS a newline, nothing real is lost: the block
                begins on a line boundary; otherwise the partial line belongs
                to the previous block)
               no newline at all → return b"": the block sits inside one long
               line that an earlier block owns
while the data does not end in a newline and the file has more:
               read on in chunks of 64 KB, doubling up to 16 MB, stopping at
               the first newline
```

So every line has exactly one owner whatever the block size, with no index
file and no coordination. This is tested for block sizes from 4 KB up, a
file without a trailing newline, and lines spanning several blocks.
`records` then `json.loads` each non-blank line and takes `text_field`.

**Compressed JSONL** (`CompressedJsonlSource`). Compressed streams do not
seek, so a block is a whole file, decompressed with the stdlib
(`compression.zstd` in Python 3.14, or `gzip`). Its class-level
`window_blocks = 1`, since one file is already tens of MB.

**Parquet** (`ParquetSource`).

- At startup `_make_blocks` reads each file's **footer** once: the last
  64 KB, on 32 threads, parsed by pyarrow through a `_SpanFile`. It checks
  the needed columns exist and emits one `RowGroup` per non-empty row group.
- `_SpanFile` is a fake seekable file of known size: a read inside a
  preloaded span is served from memory; anything else becomes a range read
  (counted in `misses`).
- `_span(block)` computes the byte range covering the row group's column
  chunks for **only the fields being read** (from each column's
  dictionary/data page offset and compressed size), so a row group is one
  range request.
- `records` reads the row group with the cached footer metadata. HF's
  `Image` feature is a struct `{bytes, path}`; a plain binary column also
  works.

**Token shards** (`TokenSource`, `shards.py`). A directory or URL prefix:

```
index.json   {"format": "torchure-tokens", "version": 1, "dtype": "uint32",
              "tokenizer": "Qwen/Qwen3-0.6B", "eos_id": 151643,
              "files": [{"path": "000000.bin", "num_tokens": ...}, ...]}
000000.bin   raw little-endian tokens, each doc followed by eos
```

Each file is cut into `seq_len` rows (its tail is dropped: at most one row
per file) and rows into blocks of `block_mb`. At `seq_len` 4096 and uint32,
a row is 16 KB, so a 16 MB block is 1024 rows. `fetch` is one range read and
an `np.frombuffer(...).reshape`: no parsing, no tokenizing.

### 5.7 Turning records into rows (`RawSource`)

**Text rows** (`tokenize`, `pack`):

```python
encodings = tokenizer.encode_batch(texts)           # one Rust call for the block
flat = [doc0 ..., eos, doc1 ..., eos, ...]          # uint16 if vocab <= 65536 else uint32
rows = flat[: n * seq_len].reshape(n, seq_len)      # the tail (< seq_len) is dropped
```

Rows are **packed**: a row can hold several documents and a document can
span rows. There is no padding and no attention mask. A row starts on a
document boundary only at the start of a block. The dropped tail is at most
one row per block: about 0.1% at 16 MB JSONL blocks, about 0.2% at
fineweb-edu's ~1M-token row groups. Cross-document attention within a row is
what `doc_mask` removes (section 6.2).

**Caption rows** (`_caption_rows`; `image_field` set, parquet only). One
image and one caption per row, **not** packed:

```
ids:     <|vision_start|> <|image_pad|> x num_image_tokens <|vision_end|> caption eos pad...
labels:  ignore_index over the prefix ........................  caption eos  ignore_index...
```

- The prefix is built once in `__init__` from the tokenizer's own special
  tokens (each must exist in the vocab). `seq_len` must exceed its length.
- Captions are encoded with `add_special_tokens=False` and truncated to
  `seq_len`.
- Images: `Image.open` → `draft("RGB", (S, S))` (JPEG only: a DCT-domain
  2/4/8x downscale inside the decoder, about 25% faster, pixels differ
  slightly from a full decode) → `convert("RGB")` → bicubic resize to
  `S x S` → `(3, S, S)` **uint8**.
- Normalizing is left to the vision tower, on the GPU. SigLIP and CLIP use
  different constants, and uint8 makes the host-to-device copy 4x smaller.

PIL releases the GIL while decoding: 1 → 16 threads scaled 221 → 2,390
images/s.

### 5.8 `SourceStream`: one rank's stream over one source

Position is three integers: `(epoch, window, pos)`.

Every random decision is a pure function of a key tuple
(`_rng(*keys) = np.random.default_rng([...])`):

| decision | key | same on every rank? |
|---|---|---|
| block order within an epoch | `(seed, crc32(name), epoch)` | yes: that is what makes the split disjoint |
| row order within a window | `(seed, crc32(name), epoch, dp_rank, window)` | no: per rank |
| source label order within a step | `(seed, step)` | yes: that is what makes the plan shared |

`crc32(name)` gives each source a stable key, so adding a source to a mix
does not reshuffle the others.

Mechanics:

- **`_my_blocks(epoch)`**: `perm[dp_rank::dp_size]`. Cached per epoch; only
  the current and previous epoch are kept, since prefetch crosses at most one
  boundary.
- **Windows**: the rank's blocks in groups of `window_blocks`;
  `_num_windows = ceil(n / window_blocks)`. `_next(epoch, window)` rolls into
  the next epoch after the last window, so the stream never ends.
- **`_submit(epoch, window)`**: submit `fetch` for each block of that window
  and remember the futures in `_pending`. Idempotent.
- **`_load()`**: submit and collect the current window, then submit the next
  `prefetch_windows` windows. If the window came out empty (raw blocks
  shorter than `seq_len`) it is skipped as if consumed; a whole epoch of
  empties is an assertion.
- **No concatenation.** A window can be hundreds of MB (COCO: 16 blocks,
  240 MB of pixels). Its blocks are kept as separate `parts`;
  `_where[row] = (part, row_in_part)` maps a window row to its block, and
  `_order` is the row permutation.
- **`take()`**: `part, i = _where[_order[pos]]`, return
  `{key: parts[part][key][i]}`, advance; at the end of the window move on
  and drop the parts.

Worked example: a source with 10 blocks, `dp_size = 2`, `window_blocks = 2`.

```
epoch 0 permutation (say): [7, 2, 9, 0, 4, 5, 1, 8, 3, 6]
rank 0 takes perm[0::2]:    [7, 9, 4, 1, 3]   → windows [7,9] [4,1] [3]
rank 1 takes perm[1::2]:    [2, 0, 5, 8, 6]   → windows [2,0] [5,8] [6]
rank 0 at (epoch 0, window 0): rows of blocks 7 and 9, in a permuted order;
                               windows 1 and 2 are already downloading
```

After window 2, rank 0 moves to epoch 1 with a fresh permutation. Across
ranks, one epoch covers every row exactly once (tested).

`state_dict()` is `{epoch, window, pos}`. `load_state_dict` cancels pending
futures and drops the resident window; the next `take()` refetches that one
window and re-derives the same permutation, so `pos` lands on the same row.

Shuffle quality at the text defaults: rows are mixed within 4 random blocks
(4096 rows, ~16M tokens at `seq_len` 4096) drawn from anywhere in the
source, and block order is a full permutation per epoch. Documents inside a
row stay in file order.

### 5.9 Threads or processes

`fetch(block)` does everything expensive: the range read, JSON or parquet
parsing, tokenizing, image decoding. Where it runs:

- **Threads** (`workers: 0`): `fetch` runs on the `fetch_threads` pool inside
  the trainer process. Socket reads, `tokenizers`' Rust code and PIL's
  decoder release the GIL, so this scales well for text.
- **Processes** (`workers: N`): a `ProcessPoolExecutor` with the **spawn**
  context (not fork: the parent already has threads). `_worker_init` receives
  the opened `sources` dict once via `initargs`, stores it in a module
  global, sets `TOKENIZERS_PARALLELISM=false` (parallelism comes from the
  processes; a rayon pool per worker would be hundreds of threads), and
  **ignores SIGTERM**. Each job is `_worker_fetch(name, block)`: a tiny
  pickle in, the block's rows back by pickle.

Why SIGTERM is ignored: a job-wide SIGTERM reaches the workers too, but the
trainer answers it by checkpointing at its next log point and needs batches
until then. `MixtureLoader.close()` (registered with `atexit`) shuts the pool
down and `kill()`s the workers outright.

**The default (new).** `data.workers` now defaults to `null`, resolved in
`MixtureLoader.__init__`:

```python
workers = data_cfg.get("workers", 0)
if workers is None:
    workers = IMAGE_WORKERS if "pixel_values" in self.keys else 0     # IMAGE_WORKERS = 8
```

So text sources use threads and image sources use 8 processes without any
config. The reason is measured, and it is not loader throughput: on threads
the VLM trained **15-30% slower** end to end even though the loader alone
had 1.75x headroom. Decoding ~500 images/s per rank in the trainer process
holds the GIL enough (PIL's Python-side work, pyarrow conversion) to slow
the training thread that launches the GPU kernels. With processes the VLM
matched the old loader; for text there was no difference either way. The
cost of processes is the pickle round trip: about 7 ms to unpickle a
100-image block, off the training thread.

Either way a block is fetched once, by one rank, and `test_workers` checks
that processes yield exactly the thread path's batches, through a resume
too.

### 5.10 `MixtureLoader`: the per-step plan

A mix script is plain Python (`mixes/example_mix.py`):

```python
SOURCES = {
    "climbmix": "hf://datasets/OptimalScale/ClimbMix",                     # raw jsonl
    "fineweb_edu": "hf://datasets/HuggingFaceFW/fineweb-edu/sample/10BT",  # raw parquet
}

def weights(step: int, total_steps: int) -> dict[str, float]:
    edu = 0.1 if step < 0.9 * total_steps else 0.5
    return {"climbmix": 1 - edu, "fineweb_edu": edu}
```

Weights are relative (`normalize` divides by the sum); a source left out
gets 0; unknown names, negatives, non-finite values and all-zero are errors.
**`weights` must be a pure function of its arguments.** Every rank calls it
independently and a resume calls it again, so randomness, wall clock or file
reads would desync ranks.

`_plan(step)` produces the source index of each of the step's
`global_batch_size` rows:

1. **Counts** (`allocate`). `owed = credit + weights * G`; counts start at
   `floor(owed)` clamped at 0; the shortfall goes to the largest remainders
   (ties to the earlier source); the new credit is `owed - counts`. Counts
   always sum to exactly `G`, and the credit stays within about one row per
   source.
2. **Order.** `labels = repeat(arange(n_sources), counts)`, shuffled with
   `rng(seed, step)`.
3. **Rank split.** Rank `r`'s micro batch `m` reads label positions
   `[(m * dp_size + r) * micro, + micro)`.

Worked example of the credit, `G = 8`, weights 0.9 / 0.1:

| step | owed (a, b) | counts | credit after |
|---|---|---|---|
| 0 | 7.2, 0.8 | 7, 1 | +0.2, −0.2 |
| 1 | 7.4, 0.6 | 7, 1 | +0.4, −0.4 |
| 2 | 7.6, 0.4 | 8, 0 | −0.4, +0.4 |
| 3 | 6.8, 1.2 | 7, 1 | −0.2, +0.2 |
| 4 | 7.0, 1.0 | 7, 1 | 0, 0 |

Over 5 steps: 36 and 4 rows, exactly 90% and 10% of 40. Without the carried
credit, plain rounding would give source `b` either 1 row every step
(12.5%) or none. At batch 64 a source at 0.1% still gets about one row
every 16 steps.

Worked example of the split, `dp_size = 2`, `micro = 2`, `G = 8` (so 2 micro
batches per step):

```
shuffled labels:   a a b a | a a a a          positions 0..7
rank 0, micro 0:   positions [0, 2)
rank 1, micro 0:   positions [2, 4)
rank 0, micro 1:   positions [4, 6)
rank 1, micro 1:   positions [6, 8)
```

Every rank computes the whole plan (`G` small integers), so there is no
communication, yet the step's global batch has exactly the planned mix.
Which *rows* a rank gets for label `a` comes from its own `SourceStream`.

`weights(step)` (the public method) returns the normalized mix for logging;
the trainer sends it to wandb as `mix/<name>` when there is more than one
source.

### 5.11 Building a batch

`__next__`:

```python
step, m = divmod(self.micro_index, self.micro_per_step)
labels  = self._plan(step)
rows    = [self.streams[names[s]].take() for s in labels[start : start + micro]]
```

then `stacked(key, dtype)` allocates one **pinned** tensor and stacks the
rows straight into it (`np.stack(..., out=tensor.numpy(), casting="unsafe")`):
one copy, from the window's block arrays to page-locked memory.

| key | dtype | shape | source |
|---|---|---|---|
| `input_ids` | int64 | `(micro, seq_len)` | always |
| `labels` | int64 | `(micro, seq_len)` | a copy of `input_ids` for text; the source's own for captions |
| `pixel_values` | uint8 | `(micro, 3, S, S)` | caption sources only |

Labels are **unshifted**. The next-token shift is the objective's job, so
other objectives (masked diffusion) can use the same batch.

What the training thread pays per `next()`: about 0.5 ms for text, 4-5 ms
for the VLM (it copies ~19 MB of uint8 pixels).

### 5.12 State and resume

```
micro_index                          micro batches this rank has yielded
credit {name: float}                 carried INTO the current step
streams {name: {epoch, window, pos}}
mix_text                             the mix script's source (or the source spec)
dp_size, global_batch_size, micro_batch_size, seq_len
```

A subtlety: `_plan` updates `_credit` when it plans a step, but a checkpoint
can land mid-step (after some of the step's micro batches). `state_dict`
therefore saves `_labels_credit`, the credit as it was *before* the current
step was planned, when the current step is already planned. On load,
`_next_step` is set to the current step and the plan cache is cleared, so
the first `next()` re-plans that step from the saved credit and gets the same
labels.

`load_state_dict`:

- asserts `dp_size`, batch sizes and `seq_len` match (per-rank streams do not
  remap; use `resume_dataloader: false` after a mesh change);
- prints a note if `mix_text` changed: editing the schedule mid-run is
  allowed, and the new one applies from the resumed step;
- a source added since the checkpoint starts fresh with zero credit; one
  removed is dropped.

Cost of a resume: one window refetch per source, independent of how far into
the data the run was. Tested: resuming mid-step, on a step boundary and
after an epoch wrap gives batches identical to an uninterrupted run. On GPUs
a resume from step 30 matched the uninterrupted run's losses to 4 decimals
through a schedule switch.

`reseed(seed)` (only before the first batch) changes block order, window
shuffles and step plans. The trainer calls it with `seed + step` when
resuming without loader state.

### 5.13 `CUDAPrefetcher`

Holds one batch ahead. `_preload` pulls the next batch and issues
`.to(device, non_blocking=True)` inside `torch.cuda.stream(self.stream)`, a
side stream, so the copy overlaps the current step's compute. `__next__`:

1. `current_stream().wait_stream(self.stream)`: make sure the copy is done;
2. `record_stream` on each tensor, so the allocator does not recycle the
   memory while the compute stream still uses it;
3. preload the following batch;
4. return.

The non-blocking copy only works from pinned memory, which is why the loader
allocates batches pinned.

Because it is one batch ahead, the loader's saved state is one batch ahead
of training. `state_dict()` returns the held batch (moved to CPU); the
checkpoint saves it as `prefetcher_dp{c}.pt` and resume hands it back as
`first_batch`, before anything is pulled from the already-advanced loader.
The resumed run therefore sees every batch exactly once.

### 5.14 Memory and throughput

Host memory per rank, per source: `(1 + prefetch_windows) x window_blocks`
blocks are resident or in flight. At the defaults that is 12 blocks. For
token shards a block is 16 MB, so about 190 MB; for raw text the bytes held
are tokens, which are smaller than the 16 MB of JSON they came from.
(`notes/DATA_MIXING.md` quotes 128 MB, computed when one window was
prefetched.)

Loader-only throughput, 4 loader processes on the 4x H100 box, data cold
from the hub (`tests/bench_dataloader.py`):

| | old HF stream | new |
|---|---|---|
| text tok/s, all 4 ranks | 1.62M | **9.58M** |
| text, time to first batch | 31.5 s | 6.4 s |
| COCO images/s, all 4 ranks | 670 | ~3,000 |
| COCO, time to first batch | 111-183 s | 4-14 s |

Training needs about 240k tok/s at that text shape, so the loader has ~40x
headroom. End to end (2-GPU DDP, interleaved runs) text is identical to the
old loader within ±0.3%, and the VLM matches once it uses worker processes.

The lesson recorded in the notes: the loader-only benchmark did **not**
predict the threads regression. It measures the loader's own thread, not
what the loader does to a busy training thread. Judge loader changes with an
end-to-end run.

### 5.15 `tokenize_shards.py`

Optional. Converts any raw text source into token shards, for data reused
across many runs or epochs:

```bash
uv run -m torchure.dataloader.tokenize_shards \
    --source hf://datasets/OptimalScale/ClimbMix --tokenizer Qwen/Qwen3-0.6B \
    --eos-token "<|endoftext|>" --max-tokens 2e9 --out data/climbmix_qwen3
```

- Opens the source with `seq_len = 1` and uses `source.records` +
  `source.tokenize`, the same calls training uses.
- `in_order` keeps at most `2 x threads` blocks in flight and yields results
  **in block order**, so the output is deterministic.
- A new `.bin` starts when the current one would exceed `--shard-tokens`
  (2.5e8, i.e. 1 GB at uint32); a block's docs never straddle files.
- `index.json` is written last through `os.replace`, so a half-written
  source is unreadable rather than silently short. It also records
  `num_docs` and `made_from`.
- Re-run after a tokenizer change: the loader refuses a mismatch.

Docs are written in the source's block order and the loader shuffles at
block granularity, so do not rely on doc order within a 16 MB block being
random.

### 5.16 Adding a source kind

The interface is small enough that a new format is one class:

1. Subclass `RawSource`.
2. `_make_blocks(block_mb, min_blocks)`: return descriptors that are a pure
   function of the file list and sizes, at least `min_blocks` of them.
3. `records(block)`: return `{field: list}` in file order, deterministically.
4. Register the extension in `TEXT_EXTS` and the dispatch dict in
   `open_source`.

Text packing, caption rows, threads vs processes, shuffling, mixing and
resume then work unchanged.

### 5.17 Known limits

- **Resume across a mesh change** has no loader state to restore, so it
  reseeds: a new order, which can repeat data the run already saw. A
  mesh-independent position (a global row counter over a rank-independent
  block order) would fix it.
- **Hub listing.** A whole-repo `hf://` location lists the repo recursively
  at startup, on every rank; parquet footers are also read per file per
  rank (COCO's 182 files take ~6 s). Point at a subdirectory or use `files`
  for big repos.
- **Compressed JSONL** is a whole file per block.
- **No eval split.** `eval_ppl.py` reshuffles the training data.
- **No per-source loss**: the batch does not carry each row's source.
- **Schedules see only `(step, total_steps)`.** A metric-driven schedule
  would no longer be pure and would need its realized weights logged and
  replayed.
- Text and image sources cannot be mixed in one loader.

`packers.py` and `tests/dataloader_packing.py` (stream and best-fit packers
from the old `.map` pipeline) were removed: nothing on the training path
used them. Best-fit packing had saved only ~0.04% of tokens on ClimbMix.

### 5.18 Tests

- `tests/mixture_loader.py`: `allocate` (cumulative counts within one row of
  target), streams disjoint and covering across ranks, plan and rank split,
  resume (mid-step, boundary, epoch wrap), HTTP range reads against a local
  server, config validation, tokenizer mismatch.
- `tests/data_sources.py`: JSONL block ownership at many block sizes,
  zst/gz, parquet, packing, caption rows, mix resume, **workers match
  threads**, ranks disjoint, empty windows, HTTP including expiring
  signatures.
- `tests/bench_dataloader.py`: loader-only throughput for one rank, `max`
  (tight loop) and `paced` (one `next()` per simulated step). Not in CI: it
  reads real data.

---

## 6. Models: shared layers, Qwen3, OLMo 3

### 6.1 The trainer contract: `LanguageModel`

Every model subclasses `LanguageModel` (`models/layers.py`), which states in
one place what the trainer, the parallelism engines and the objectives need.

A model must provide:

| member | used by |
|---|---|
| `blocks` (`nn.ModuleList`) | per-block compile, FSDP units |
| `norm` | compiled separately |
| `lm_head` (`nn.Linear`) | the fused loss reads `lm_head.weight` directly |
| `init_weights()` | sets ALL state, buffers included, elementwise; also fills a model built on `meta` or sharded |
| `tp_plan(tp_size, vocab_parallel)` | tensor parallel; the base raises `NotImplementedError` |
| `forward(ids, attention_mask=None, return_hidden_states=False, return_final_hidden=False)` | `return_final_hidden=True` returns `norm(x)` and skips the head |

The base class supplies optional features, **off unless a model turns them
on**, as class attributes and default methods:

| member | default | meaning |
|---|---|---|
| `activation_checkpointing` | `False` | set by the trainer from config |
| `supports_doc_mask` | `False` | Qwen3 and OLMo 3 set it `True` |
| `doc_mask_eos` | `None` | set by the trainer when `doc_mask` is on |
| `image_size`, `num_image_tokens` | `None` | a VLM's image spec, read by the dataloader |
| `ep_plan()` | `[]` | expert banks for expert parallel |
| `balance_step(reduce)` | `{}` | MoE load balancing, once per optimizer step |

This replaced a set of `hasattr` checks in the trainer: it now reads
`model.supports_doc_mask`, `model.num_image_tokens is not None`, and calls
`ep_plan()` / `balance_step()` unconditionally.

`models/builder.py` maps `model.name` to a class through `MODEL_REGISTRY`:
`qwen3_dense`, `olmo3`, `kimi_k31`, `looped_qwen3`, `qwen3_vl`. To add a
model: subclass `LanguageModel`, implement the required members, register
it.

### 6.2 `models/layers.py`

**`to_compute_dtype(x)`** returns `x` in the autocast dtype when autocast is
on, else unchanged. Every model applies it to the embedding output.
`nn.Embedding` is not autocast, so with fp32 weights (DDP, single GPU) the
embedding output, the whole residual stream, the norms on it and everything
saved for backward used to run in fp32, while under FSDP (bf16 gathered
weights) it was bf16. Casting here makes both train the same numerics and
cuts elementwise time and activation memory under DDP. This is new in round
3: DDP loss curves will differ slightly from older DDP runs, and the speedup
is not yet measured.

**RoPE.** `RotaryEmbedding` holds `inv_freq` as a *non-persistent* buffer
filled by `init_buffers()`, so a model built on `meta` gets it when
`init_weights()` runs. `frequencies()` returns `(inv_freq, scale)`; plain
RoPE returns `1 / base^(2i/d)` and scale 1, and a subclass overrides it.
`forward(position_ids, cacheable)` returns `(cos, sin)` shaped
`(B, 1, S, D)` in fp32; when positions are a plain `arange` it caches one
row per `(seq_len, device)`. `apply_rotary` is
`x * cos + rotate_half(x) * sin`.

**`positions(ids, attention_mask)`** returns `(position_ids, bool mask,
cacheable)`. With a mask, only non-pad tokens are numbered (cumsum of the
mask minus 1), so left padding works with RoPE.

**Document masking** (`doc_mask`). For packed rows, each token should attend
only to earlier tokens of its own document, and positions should restart per
document:

```python
starts[:, 1:] = ids[:, :-1] == eos_id        # a doc starts right after an eos
doc = starts.cumsum(1)                       # document index per token
position_ids = idx - cummax(where(starts, idx, 0))   # restart at each start
mask_mod(b, h, q, kv) = (doc[b,q] == doc[b,kv]) & (q >= kv) [& (q - kv < window)]
```

It returns `{window: BlockMask}` built with flex attention's
`create_block_mask`, once per forward, outside the compiled blocks, shared
by every layer. `masked_attention` runs a compiled `flex_attention` on GPU
(eager flex materializes the full score matrix) and falls back to a dense
mask through SDPA on CPU, where the compiled flex backward fails on torch
2.10. The README reports doc masking as *faster* on short-document data
(246k → 276k tok/s at 0.6B FSDP); the likely reason is that a `BlockMask`
lets flex attention skip fully masked blocks of the score matrix, though I
did not find that attribution stated in the notes.

**`SwiGLU`**: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
`swiglu_ffn_dim` is `8/3 * emb_dim` rounded up to a multiple of 256.
Attribute names inside these modules are part of every state_dict, so
renaming one breaks checkpoints.

### 6.3 Qwen3 (`models/qwen3/qwen3.py`)

A pre-norm decoder:

```
x = token_emb(ids)
for block:  x = x + gqa(norm1(x), cos, sin, mask)
            x = x + ffn(norm2(x))
logits = lm_head(norm(x))          # lm_head.weight is tied to token_emb.weight
```

- **Grouped-query attention.** `q_proj` produces `num_heads * head_dim`,
  `k_proj` / `v_proj` produce `num_kv_heads * head_dim`; `head_dim` is
  decoupled from `emb_dim / num_heads`. Per-head `RMSNorm(head_dim)` on Q and
  K (QK-norm) before RoPE. `split_heads` reads the head count **off the
  tensor width**, not `self.num_heads`, because under tensor parallel a rank
  holds only its slice of the heads.
- **Three attention paths** (`scaled_self_attention`):
  a `BlockMask` → flex attention (doc masking); no mask → SDPA with
  `is_causal=True, enable_gqa=True` (the flash kernel; packed training);
  a padding mask → an explicit bool causal-and-key mask (`is_causal` cannot be
  combined with a mask).
- **Init.** Normal(0, 0.02) for linears and embeddings, ones for RMSNorm,
  and `o_proj` / `down_proj` scaled by `1 / sqrt(2 * num_layers)` so
  residual variance does not compound with depth.
- **Activation checkpointing.** `torch.utils.checkpoint.checkpoint(block,
  ..., use_reentrant=False)` per block when grad is enabled: roughly one
  extra forward for most of the activation memory.
- **`tp_plan`.** Two regions per block: attention (q/k/v column, o row) and
  the MLP (gate/up column, down row). q/k/v split by whole heads and a KV
  head must stay with the Q heads that share it, so `tp` must divide
  `num_kv_heads`. `q_norm` / `k_norm` are `shared`; `norm1`, `norm2` and the
  final norm are `seq_local`; the tied embedding / head is `vocab` when
  `vocab_parallel`.

- **Extension points** used by the experimental architectures (section 12):
  - `causal: bool = True`. `False` gives bidirectional attention on both the
    flash path (`is_causal=False`) and the padding-mask path (no `tril`).
  - `inputs_embeds`: if given, replaces `token_emb(x)`; `x` still sets the
    positions. The VLM splices image features in this way.
  - `transformer_blocks()`: every distinct transformer block, which is what
    `init_weights` and `tp_plan` iterate. For plain Qwen3 it is
    `list(self.blocks)`.
  - `run_block(block, x, *args)`: applies one entry of `blocks`, with
    activation checkpointing if enabled.
  - `depth`: blocks applied per forward, which sets the residual init scale
    `1 / sqrt(2 * depth)`. More than `len(blocks)` when blocks are reused.

The base config is the 0.6B shape: 28 layers, 16 heads, 8 KV heads, width
1024, head dim 128, vocab 151,936.

Parameter count for that shape: the tied embedding is 151,936 x 1024 =
155.6M. Each block has `q_proj` 2048 x 1024, `k_proj` and `v_proj`
1024 x 1024, `o_proj` 1024 x 2048 (6.3M), and a SwiGLU with
`ffn_dim = swiglu_ffn_dim(1024) = 2816`, three 2816 x 1024 matrices
(8.7M): about 14.9M per block, 418M over 28 blocks, 574M in total. The
embedding is 27% of the model, which is why it gets its own DDP bucket, why
vocab-parallel TP exists, and why the logits dominate activation memory.

### 6.4 OLMo 3 (`models/olmo3/olmo3.py`)

Faithful to `allenai/olmo-3-7b`, with two deliberate deviations.

- **Post-norm blocks**: `x = x + post_attn_norm(attn(x))`, then
  `x = x + post_ffn_norm(ffn(x))`. The sublayer output is normed, not its
  input.
- **3:1 sliding : full attention.** `_layer_types`: layer `i` is sliding
  unless `(i + 1) % 4 == 0`. Window 4096.
- **YaRN RoPE** (`_yarn_inv_freq`): frequencies are a ramp between
  extrapolation (`1 / pos_freqs`) and interpolation (`1 / (factor *
  pos_freqs)`), with `low` / `high` from `beta_fast` / `beta_slow`, and an
  attention factor `0.1 * ln(factor) + 1` multiplied into cos and sin (the
  `scale` slot of the base class). Base 500k, factor 8, original max 8192.
- **Untied head**, no biases anywhere.

Deviations:

- QK-norm is **per head** (`RMSNorm(head_dim)` after `split_heads`). HF norms
  the flattened `heads * head_dim` vector jointly. Per-head is what the
  paper describes and the only form that stays correct when heads are
  sharded over TP.
- The sliding window is an explicit bool mask on SDPA
  (`(q - kv) < window`), not a flash-attention window argument: same math,
  more memory at long sequences. With `S <= window` it takes the plain
  causal flash path.

With doc masking, `forward` builds one `BlockMask` per distinct window size
in use and hands every block the whole dict; each block picks its own.

`tp_plan` matches Qwen3's vocabulary; embedding and head are separate
params, each vocab-sharded on its own.

---

## 7. Kimi K3.1: KDA, MLA, latent MoE, attention residuals

`models/kimi_k31/kimi_k31.py`, `models/moe.py`. A scaled-down (~4B) version
of the Kimi K3.1 architecture: the structure is kept and every width, depth
and count is reduced.

Scaled defaults: 28 layers, hidden 2048, 16 heads. `_is_mla_layer`: 1-based
layers 4, 8, ... and the final layer are MLA, the rest KDA, giving 21 KDA +
7 MLA. The first layer has a dense `SiTUMLP`; the other 27 have a
`LatentMoE` with 56 experts, top-4, plus 1 shared expert.

### 7.1 SiTU-GLU

```
situ_glu(g, u) = (β1 * tanh(g / β1) * sigmoid(g)) * (β2 * tanh(u / β2))     β1 = 4, β2 = 25
```

A GLU whose gate and linear branches are both soft-clipped, so the output is
bounded by `β1 * β2 = 100`. `SiTUMLP` is `down(situ_glu(gate(x), up(x)))`.

### 7.2 KDA: Kimi Delta Attention

KDA is linear attention with a recurrent state instead of a softmax over
past tokens. Per head it keeps a `D x D` matrix `S` (a fast-weight
associative memory mapping keys to values) and applies the **gated delta
rule** at every timestep:

```
S ← (I − β_t k_t k_tᵀ) diag(α_t) S + β_t k_t v_tᵀ          o_t = Sᵀ q_t
```

Read it as three moves:

1. **Forget**: `diag(α_t) S` decays each key channel by `α_t ∈ (0, 1)`.
2. **Predict and correct**: `pred = Sᵀ k_t` is what the memory currently
   returns for this key. The write is `u_t = β_t (v_t − pred)`: only the
   *error* is stored (the delta rule), scaled by a write gate `β_t`.
3. **Write and read**: `S ← S + k_t u_tᵀ`, then `o_t = Sᵀ q_t`. The read
   happens after the write, so a token sees its own write.

**Inputs** (`KimiDeltaAttention.forward`):

- `q`, `k`, `v`: linear projection → depthwise **causal** conv (kernel 4,
  left-padded by 3) → SiLU on q and k (not v). q and k are then L2-normalized
  in fp32. Unit-norm keys keep `I − β k kᵀ` a contraction.
- **Forget gate**, per channel:
  `log α = −exp(A_log) * softplus(gate_proj(x) + dt_bias)`, clamped at
  `gate_lower_bound = −5`. `A_log` is a per-(head, channel) parameter
  initialized to `log 8`. Always ≤ 0, so `α ∈ (e⁻⁵, 1]`.
- **Write gate**: `β = sigmoid(beta_proj(x))`, one scalar per head.
- **Output**: per-head `RMSNorm`, multiplied by
  `sigmoid(out_gate_proj(x))` (a gated norm), then `o_proj`.

KDA uses **no positional encoding** (the `cos` / `sin` arguments are
ignored; order comes from the recurrence and the convs) and cannot apply a
padding mask, so only the packed path is supported.

**`_kda_reference`** is the rule exactly as written, one timestep at a time.
It is slow and memory hungry under autograd (it keeps a `(B, H, D, D)` state
per step) and exists as the oracle the fast path is tested against.

**`_kda_scan`: the chunked solve.** The sequence is cut into chunks of
`KDA_CHUNK = 64` steps. Within a chunk, let `g_t = Σ_{s ≤ t} log α_s` be the
log decay accumulated from the chunk's start, and `S0` the state entering
the chunk. The state just before step `t`'s write is

```
diag(e^{g_t}) S0 + Σ_{i<t} diag(e^{g_t − g_i}) k_i u_iᵀ
```

Substituting into `u_t = β_t (v_t − Sᵀ k_t)` gives a linear system in the
chunk's writes `U`:

```
(I + diag(β) A) U = diag(β) (V − (K ⊙ e^G) S0)
A[t, i] = Σ_d k_t[d] e^{g_t[d] − g_i[d]} k_i[d]     for i < t   (strictly lower triangular)
```

That is a **unit lower-triangular** system, solved with
`torch.linalg.solve_triangular(..., unitriangular=True)`. The right-hand
side is linear in `S0`, so `_kda_intra` solves for both parts at once by
stacking `[V, K ⊙ e^G]`:

```
U    = U0 − Wk · S0                         U0, Wk from the solve
out  = out0 + P · S0                        out0 = Aq · U0,  P = Q ⊙ e^G − Aq · Wk
S_end = diag(e^{g_end}) S0 + KLᵀ · U        KL = K ⊙ e^{g_end − G}
```

where `Aq` is the same kernel as `A` with `q_t` in place of `k_t`, **with**
the diagonal (a token reads its own write).

So everything that does not involve the state (`U0, Wk, out0, P, KL`) is
computed **for all chunks at once**, and only the state is carried
sequentially: two small matmuls per chunk in a Python loop
(`u = u0 − wk @ state; state = end_decay * state + klᵀ @ u`). The outputs
are then one batched matmul against every chunk's incoming state. The state
is kept in fp32.

**The overflow problem and the sub-block trick.** `A[t, i]` needs
`e^{g_t − g_i}` per channel. Forming it pairwise costs a `(C, C, D)` tensor.
Factoring it as `e^{g_t} · e^{−g_i}` would make it a plain matmul, but
`e^{−g_i}` overflows: with the −5 floor, `g` can reach −320 over 64 steps.
The code splits each chunk into sub-blocks of `KDA_SUB = 16`:

- **Across sub-blocks**, the decay is factored through the first step `r` of
  the later sub-block: `e^{g_t − g_r} · e^{g_r − g_i}`. Both exponents are
  ≤ 0, so both factors are ≤ 1 and it is a plain matmul.
- **Within a sub-block**, it is formed pairwise on a `16 x 16 x D` tensor
  (the exponent is clamped at 0), which never overflows.

Padding: the last chunk is zero-padded; a padded step has `k = β = 0` and
`log α = 0`, so it writes nothing and does not decay.

**Checkpointing only the scan** (`checkpoint_kda`, new, opt-in, not yet
measured). The scan's intermediates are most of a KDA layer's activation
memory. With `model.config.checkpoint_kda: true`, each KDA layer calls
`_kda_scan_checkpointed`, a plain `torch.utils.checkpoint` around the scan
(it has no parameters), so only the scans are recomputed in backward, not
the MLA and MoE sublayers as with whole-block activation checkpointing. It
must be used with `activation_checkpointing: false` (the forward asserts
this: together they would run every scan twice in backward).
`tests/models.py` checks it gives the same loss and grads.

`_kda_intra` is `torch.compile`d on its own on GPU (the pairwise decay's
elementwise ops dominate eagerly: 213 ms → 128 ms fwd+bwd at B=8, S=4096,
H=16, D=128 on an H100), while `_kda_scan` around it is
`@torch.compiler.disable`d.

### 7.3 MLA: multi-head latent attention

`MultiHeadLatentAttention` is softmax attention with low-rank Q and KV
bottlenecks:

```
q  = q_up(q_norm(q_down(x)))                 emb → 512 → heads * (128 nope + 64 rope)
kv = kv_down(x)                              emb → 256 latent + 64 rope
k_nope, v = kv_up(kv_norm(latent))           256 → heads * (128 + 128)
```

- Position is applied only to the **RoPE slices**: `q_rope` per head, and
  `k_rope` as **one head shared by all heads** (it comes straight from
  `kv_down`, broadcast across heads). `Q = [q_nope, q_rope]`,
  `K = [k_nope, k_rope]`.
- Scale is `(qk_nope_dim + qk_rope_dim)^-0.5`.
- A per-head sigmoid **output gate** (`out_gate(x)`) multiplies the attention
  output before `o_proj`.
- **DSA** (optional, `dsa_topk`, off by default): a learned indexer
  (`index_q`, `index_k`) scores every (query, key) pair, averaged over index
  heads, and each query attends only to its causal top-k. At the scaled
  context it is an inference optimisation, not a quality lever.

The model's `RotaryEmbedding(qk_rope_dim)` exists only for these MLA slices.

### 7.4 Latent MoE (`LatentMoE`, `models/moe.py`)

```
z = latent_norm(down_proj(x))                  hidden 2048 → latent 1024, per token
probs = sigmoid(router(z))                     one score per expert, independent (not softmax)
indices = topk(probs + router_bias, k)         the bias only steers the CHOICE
weights = probs[indices] / sum(probs[indices]) mixing weights from the UNBIASED scores
routed = experts(z[token], counts)             (N*k, latent)
out = index_add over tokens of routed * weights
result = up_proj(out) + Σ shared_expert(x)     shared experts run on the hidden stream
```

**The expert bank.** `ExpertBank` stores a layer's experts as three weights
stacked on a leading expert dim, `(num_experts, out, in)` (`GroupedLinear`),
instead of `num_experts` modules. That buys:

- dispatch as one sort plus one grouped matmul per projection, not a Python
  loop of masked selects;
- a grad for the bank's params on every backward, even if some expert got no
  tokens (its rows are just zero);
- the expert dim is dim 0, which is what both FSDP and expert parallel
  shard.

`sort_by_expert(indices)` flattens the `(N, k)` choices, does a **stable**
argsort by expert id, and returns `(token index, slot index, counts per
expert)`. `grouped_linear(x, weight, counts)` applies
`x[group g's rows] @ weight[g].T`; on CUDA in bf16 it uses `F.grouped_mm`
(one jagged grouped GEMM kernel for all experts), otherwise a loop.

`ExpertBank.forward(x, counts)` is the single step expert parallel replaces:
if `bank.remote` is set, the rows travel to the rank holding their expert
(section 9.4); otherwise `bank.local` runs `down(act(gate(x), up(x)))`.

`LatentMoE.forward` is `@torch.compiler.disable`d (data-dependent sort and
counts).

**Aux-loss-free balancing.** There is no balancing loss. `router_bias` is a
*buffer*, added to the scores only to pick experts, and moved by a rule
rather than by gradient. Each forward (when grad is enabled, so not eval and
not the no-grad first pass of a checkpointed block) adds the per-expert pair
counts into a `load` buffer. After each optimizer step
`KimiK31.balance_step(reduce)`:

```
load = reduce(stack(load per layer))                       # summed over all data ranks
router_bias += router_bias_rate * sign(mean(load) − load)  # toward under-used experts
load.zero_()
```

and returns `balance_stats`: min and max load relative to uniform (worst
layer) and the dead-expert count. Summing over ranks first means every rank
applies the same update and the bias stays replicated.

### 7.5 Block attention residuals

With `attn_res=True` the model replaces the plain residual stream with a
learned mix over depth. Layers are grouped into residual blocks of
`attn_res_block_size` (6). The forward keeps:

- `completed`: `[emb, sum of block 1's sublayer outputs, sum of block 2's, ...]`
- `partial`: the running sum of sublayer outputs in the current block.

Before each sublayer the input is

```
attn_res_mix(sources, w, norm):   α = softmax over sources of ( w · rmsnorm(source) )
                                  h = Σ α_i * source_i
```

with a learned pseudo-query `w` per sublayer (`attn_res_q_attn`,
`attn_res_q_mlp`). Sublayer outputs accumulate into `partial`, not into the
mix. The final hidden state is a mix over `completed` with
`attn_res_q_final`. The queries are initialized to zero, so every mix starts
as a uniform average. At a block boundary `partial` is all zeros and is left
out of the sources (`has_partial=False`).

### 7.6 Parallelism for Kimi

`tp_plan` is **vocab only**: the KDA scan, MLA's latent bottleneck and
expert dispatch do not fit the TP engine's `(B, S, D)` region vocabulary, so
block weights stay replicated over `tp` and there are no regions (the
trainer turns sequence parallel off when a plan has none). The scaling paths
are FSDP over `blocks` and expert parallel over the routed experts
(`ep_plan()` returns each MoE layer's bank).

The configs set `compile: false` and `activation_checkpointing: true`.

---

## 8. The loss: fused linear + cross-entropy

Files: `objectives/autoregressive.py`, `loss/fused_linear_ce.py`,
`loss/cross_entropy.py`.

### 8.1 The objectives

`objectives/builder.py` registers `AR` (`ARObjective`) and
`masked_diffusion` (`MaskedDiffusionObjective`, section 12.3). An objective
owns the loss, so models stay decoupled from loss functions. The trainer
sets `objective.tp` to the run's tensor parallel, if any.

`model_inputs(batch)` returns every batch entry except `input_ids` and
`labels`. Both objectives pass it to the model as keyword arguments, which
is how a VLM's `pixel_values` reaches `forward` without the objective
knowing about images.

`ARObjective.compute_loss(model, batch)`:

- **Fused path** (default): `hidden = model(ids, return_final_hidden=True,
  **model_inputs(batch))` (the head is skipped), shift the labels by one
  (`labels[:, :-1] = batch["labels"][:, 1:]`, last position `ignore_index`),
  then `fused_linear_cross_entropy(hidden, model.lm_head.weight, labels,
  ...)`. If TP is on, `tp.head_input(hidden)` first gathers the sequence
  (what the head's hooks would have done), and `vocab_axis=tp.vocab_axis`
  selects the vocab-parallel variant.
- **Unfused path**: `logits = model(ids, ...)`, then `cross_entropy_loss`,
  which does the same shift and calls `F.cross_entropy`. The inference
  scripts use this.

### 8.2 Why fuse

With a ~152k vocab, the full logits are the largest activation in the step.
At `B=2, S=4096` (8192 rows):

| tensor | size |
|---|---|
| logits, bf16, `(8192, 151936)` | 2.5 GB |
| the fp32 upcast inside `F.cross_entropy` | 5.0 GB |
| the logits' gradient | the same again |

All of it would be alive across the forward/backward boundary. The trick:
for cross-entropy, `d(loss) / d(logits) = softmax − onehot`. The gradient is
known in closed form **during the forward pass**. So the forward can compute
the loss *and* the gradients with respect to `hidden` and `W` chunk by
chunk, and nothing logits-sized has to survive a chunk.

### 8.3 `_FusedLinearCE` (single device / replicated head)

`forward(hidden (N, D), weight (V, D), labels (N,), ignore_index,
chunk_size, weights)`.

First `_row_weights` builds one fp32 weight per row: 1 for a scored token
(or the caller's per-token `weights`), 0 where the label is `ignore_index`.
Ignored rows therefore need no branch: they contribute zero loss and zero
gradient.

For each chunk of `chunk_size` rows, the compiled kernel `_chunk_fwd` does:

```python
logits = (hidden @ weight.T).float()                 # (C, V) fp32
safe   = labels.clamp_min(0).unsqueeze(1)            # ignore_index (-100) → 0, gather-safe
lse    = logsumexp(logits, -1)                       # (C,)
target = logits.gather(1, safe).squeeze(1)           # (C,)
loss_sum = ((lse - target) * row_weight).sum()

# gradient wrt logits = (softmax − onehot) * row_weight
grad_logits = (exp(logits - lse[:, None]) * row_weight[:, None]).to(hidden.dtype)   # (C, V) bf16
target_grad = (exp(target - lse) - 1) * row_weight                                  # (C,) fp32
grad_logits.scatter_(1, safe, target_grad.to(hidden.dtype)[:, None])
grad_hidden = grad_logits @ weight                   # (C, D)
```

**The target entry.** The softmax is written straight in the activation
dtype, so there is no fp32 `(C, V)` probability buffer (new in round 3: one
`(C, V)` write and one cast pass fewer per chunk, about 2.3 GiB less peak at
chunk 4096; not yet measured). The one entry that needs care is the target
column, where the one-hot's `−1` lands: for a confident prediction
`p ≈ 1`, and `p − 1` computed in bf16 would round to 0. So that single
entry is computed in fp32 as `exp(target − lse) − 1`, rounded once, and
written over the bf16 value with `scatter_`. A confident target keeps its
small gradient.

The caller writes `grad_hidden` into a preallocated `(N, D)` buffer and
accumulates the weight gradient with one

```python
torch.addmm(grad_weight, grad_logits.T, hidden_chunk, out_dtype=torch.float32, out=grad_weight)
```

That is a bf16 GEMM accumulating straight into an fp32 `(V, D)` buffer: no
per-chunk bf16 partial and no lossy rounding. `grad_logits` is deleted
before the next chunk so it does not sit at peak memory.

The forward returns `loss_sum / n_valid`, where `n_valid` is the number of
non-ignored labels (the mean divides by that even when `weights` are given),
and stashes `grad_hidden`, `grad_weight` and `n_valid` as plain `ctx`
attributes (not `save_for_backward`), so backward can modify them in place
and drop them early.

`backward(grad_out)` is `_scaled_grads`: scale both stashed gradients **in
place** by `grad_out / n_valid` and return them. `grad_weight` is a full
fp32 `(V, D)`; a copy would double it. The `ctx` references are cleared so
the buffers free as soon as autograd consumes them. Consequence: backward
can run once; a second call raises a clear error (`retain_graph` does not
work through this op).

GEMM count is the same as the unfused path (one for logits, one for
`grad_hidden`, one for `grad_W`); only where they happen moves.

In the wrapper `fused_linear_cross_entropy`:

- 3-d `hidden` and 2-d `labels` / `weights` are flattened.
- Autocast does not reach inside an `autograd.Function`, so a hidden state
  that arrives in fp32 is cast to the autocast dtype here; otherwise
  everything would run in fp32. With the bf16 residual stream it is usually
  already cast and this is a no-op.

Because the returned `grad_weight` flows to `lm_head.weight` as an ordinary
autograd input, the grad-accumulate hooks DDP and FSDP hang off that
parameter fire as usual. This is also why FSDP keeps the root unit (which
holds the head weight) gathered from forward until its backward: code
outside `model.forward` is still reading it.

### 8.4 `_VocabParallelFusedLinearCE`

Under tensor parallel with `vocab_parallel`, `weight` is this rank's slice
of the vocab rows, so the logits are a slice and the softmax needs every
rank's. Setup, once: `local = labels − coordinate * rows` is the label's
index into this rank's slice; `owned` marks rows whose label falls inside
it; `safe` is `local` where owned and 0 elsewhere. Per chunk:

```
local logits → row max                     ── all_reduce(max) ──▶ global max
Σ exp(logits − max), and the target logit
  where this rank owns the label (else 0)  ── all_reduce(sum) ──▶ logsumexp, target
```

`lse = max + log(Σ exp)`. Two all-reduces of a few floats per row. After
that the gradient with respect to the local logits is local:
`(softmax − onehot) * row_weight` restricted to this rank's rows, with the
same "finish one entry in fp32" trick: the entry at `safe` gets
`(exp(logit − lse) − owned) * row_weight`. On the rank that owns the label
that subtracts the one-hot; on the others it rewrites column 0 with the
value it already had.

`grad_hidden` on each rank is the part that flows through its rows, a
partial sum, all-reduced **once** at the end. `hidden` and `labels` are
still full and replicated, and every rank returns the same loss.

The three pieces between the collectives (`_vp_logits`, `_vp_stats`,
`_vp_grads`) are compiled on CUDA (cached in `_VP_COMPILED`) and run eagerly
on CPU, where the `out_dtype` overload of `addmm` is also unavailable.

### 8.5 Memory at the default chunk size

`ce_chunk_size: 4096`, `V = 151,936`, `D = 1024`:

| buffer | size | lifetime |
|---|---|---|
| logits, fp32 `(4096, V)` | 2.3 GiB | one chunk |
| `grad_logits`, bf16 `(4096, V)` | 1.2 GiB | one chunk |
| `grad_hidden`, bf16 `(N, D)` | 64 MB at N = 32768 | until backward |
| `grad_weight`, fp32 `(V, D)` | 0.6 GiB | until backward, then it *is* the head's grad |

So the loss costs about 3.5 GiB transient regardless of batch size, instead
of growing with `B x S`. A smaller chunk lowers the transient further at the
cost of more kernel launches.

---

## 9. Parallelism: DDP, FSDP2, TP, EP

All four share a small surface so the trainer and checkpointer never branch
on the strategy: `shard_dims`, `shard_dim_of(param)`,
`full_shape_of(param)`, `sync()`, and for DDP / FSDP `requires_sync`.

### 9.1 DDP (`parallelism/data_parallel.py`)

Replicate the model along `dp`; keep replicas in lockstep by averaging
gradients after every backward.

- **Construction.** `_replicate` broadcasts every param and buffer from
  coordinate 0. Trainable params are taken in **reverse**
  `model.parameters()` order (roughly the order backward produces grads) and
  packed greedily into buckets of up to `bucket_mb` (25 MB). A new bucket
  also starts where the dtype or the reduce axis changes.
- **Buckets.** A multi-param bucket owns one flat buffer with a view per
  param. A single-param bucket (a param at or over the cap, such as the tied
  embedding) is reduced directly through its `.grad`, with no staging copy.
- **Hooks.** Each param gets a `register_post_accumulate_grad_hook`. When a
  grad lands, the bucket's `pending` count drops and `_launch_ready` launches
  buckets **strictly in bucket order**, stopping at the first one still owed
  a grad.
- **Launch.** Copy the bucket's grads into the flat buffer
  (`torch._foreach_copy_`), repoint each `.grad` at its view, and
  `all_reduce(flat, "avg", async_op=True)`. The reduce runs on NCCL's stream
  while backward keeps computing: that is the comm/compute overlap.
- **`reduce_dtype`.** If set (e.g. bf16), a cast copy goes on the wire and
  the average is copied back into the fp32 grads at `sync()`: half the bytes
  for a rounding of the average.
- **`sync()`.** Force-launch any bucket still unready, wait on every handle,
  copy back wire results, reset.
- **Grad accumulation.** With `requires_sync = False` the hook returns
  immediately and grads simply accumulate locally. The last microbatch sets
  it `True`, so its backward launches the reduces on the accumulated grads:
  one all-reduce per *step*, however many microbatches.
- **Missing grads.** A param that got no grad this step (an MoE expert no
  token picked) leaves its bucket unready. `sync()` launches what is left
  with zeros for the missing grads. Ranks can differ in which grads are
  missing; the fixed bucket order keeps their collectives paired.
- **`dim_of(param)`.** Per-param override of the reduce axis. Under expert
  parallel, expert weights average over `dp_expert` and everything else over
  `dp`.

`shard_dims` is `()`: DDP shards nothing.

### 9.2 FSDP2 (`parallelism/fsdp2.py`)

Per-parameter `Shard(0)` along `dp_shard`; HSDP when a replicate axis is
also set.

**The core idea.** Each param keeps **one** `nn.Parameter` object whose
`.data` is swapped between two storages:

| storage | dtype | when it is `param.data` |
|---|---|---|
| `sharded` | fp32, this rank's rows (zero-padded) | between steps: what the optimizer sees |
| `full` (a view of `unsharded` without padding) | `param_dtype` (bf16) | during forward and backward |

Keeping one `Parameter` means tied weights stay tied, grad hooks register
once, and the optimizer never sees a wrapper type.

**Units.** The caller passes the modules to gather and reshard
independently (`units=model.blocks`). Everything *not* inside a passed unit
forms **unit 0, the root** (embedding, final norm, head). FSDP reads no
model attribute names. Units must not nest or share a param.

**Lifecycle of a block unit** (`_FREE → _GATHERING → _UNSHARDED → _FREE`):

| hook | action |
|---|---|
| forward-pre | wait for this unit's all-gather; point params at the full buffers; start gathering the next `prefetch` units |
| forward-post | reshard: point params back at shards and **resize the buffer's storage to 0** |
| backward-pre | re-gather; start gathering the previous `prefetch` units |
| grad hook, when the unit's last grad lands | `_post_backward`: reduce-scatter grads, reshard |

The root unit is gathered at forward and stays gathered until its own
backward, because code outside `model.forward` (the fused loss) still reads
the head weight.

**`reshard_after_forward: false`** (new, opt-in, not yet measured). The
forward-post hook then does nothing, so every unit stays gathered from its
forward to its backward, and the backward-pre hook finds it already
gathered. That is **one all-gather per parameter per microbatch instead of
two**, at the price of holding one full `param_dtype` copy of the model in
memory between forward and backward (about 1.1 GiB in bf16 at 0.6B, 7.5 GiB
at 4B). `tests/fsdp2.py::test_no_reshard_after_forward` counts the gathers,
checks the grads match and that nothing is left gathered after `sync()`.

**Freeing memory** (`_free_storage`). Dropping the Python reference would
not free a gathered weight: activations saved for backward keep the tensor
alive. `untyped_storage().resize_(0)` frees the bytes while keeping the same
tensor object and shape, which also keeps `torch.compile`'s guards stable
across steps.

**Gather.** `_start_gather` allocates the buffer storage, casts the fp32
shard to `param_dtype` if needed, and launches
`all_gather(..., async_op=True, output_tensor=st.unsharded)` straight into
the unit's buffer. It keeps the (possibly cast) source alive until the
gather completes. `_wait_gather` blocks, then sets `param.data = st.full`.
Prefetch means unit `i+1`'s gather runs while unit `i` computes. The forward
order of units is recorded on the first step and then pinned
(`_check_order`); a wrong order would silently turn prefetch off.

**Gradients** (`_post_backward`). For each param of the unit: take `.grad`
(or zeros if it got none), cast to `reduce_dtype`, zero-pad to the padded
length, and `reduce_scatter(grad, "avg", async_op=True)`. Before launching,
`_drain` waits on the *previous* unit's reduce-scatters, which had this
unit's whole backward to complete, so the wait is usually free and in-flight
unsharded grads are bounded to about one unit's worth. Results accumulate
into `st.sharded_grad` in fp32.

Grads are reduce-scattered **every microbatch**. Holding a full unsharded
grad per unit across an accumulation step is exactly the memory FSDP exists
to reclaim, so `requires_sync` is ignored. The cost: each microbatch pays a
gather in forward, a gather in backward and a reduce-scatter. This is why
the notes recommend a larger `micro_batch_size` over more accumulation
steps under FSDP.

**HSDP.** With a replicate axis, `_drain` chains a second collective: after
a reduce-scatter (avg over `dp_shard`) completes, it launches an async
`all_reduce(avg)` of the sharded result over the replicate axis, finishing
the ones from the unit before.

**`sync()`.** Close any unit left short, flush both pipelines, and publish
`param.grad = sharded_grad`. Afterwards every `.grad` is a sharded fp32
tensor the same shape as `param.data`, so the optimizer just works.

**Uneven shards.** A dim-0 size that does not divide by the shard count is
padded (`padded_chunk`): every rank's shard has `ceil(rows / shards)` rows,
zero past the rows it owns. The gathered buffer carries the padding at its
tail and `full` is a `narrow` view of the real rows. Padding rows get zero
grads, so they stay zero.

**Meta init.** From a meta model, `_materialize` allocates only this rank's
(padded) shard for each trainable param. The caller runs the model's init on
the shards and then `finish_init()`, which re-zeros the padding the init
wrote over and broadcasts shards along the replicate axis and buffers along
both.

**Activation checkpointing.** A checkpointed unit's forward is re-run inside
its backward. `unit.in_backward` makes the forward hooks stand down for that
re-run: the backward-pre hook already gathered the unit, and resharding
there would free weights the backward is about to read.

**Missing grads.** A unit's grads are reduced once every one of its params
has a grad. A unit left short is closed with zeros: a block unit when
backward moves on to another unit (`_close_open_units`), the rest at the
next forward or at `sync()` (`_close_backward`). A late close lands exactly
where an on-time one would, so every rank issues the same collectives in the
same order.

All hooks are `@torch.compiler.disable`d: they resize storages, which
inductor cannot compile. The graph break lands on a unit boundary, which is
also a compile boundary, so it costs nothing.

`shard_dims` is `(dp_shard,)`. `reshard()` exists for eval or generation: a
forward with no backward leaves the root gathered.

Not done yet (per the file): a dedicated comm stream, flat per-unit buffers.

### 9.3 Tensor parallel (`parallelism/tensor_parallel.py`, `tp_overlap.py`)

Split a layer's weights across the `tp` axis so each rank computes a slice
of the layer's features. TP peers share a dp coordinate and therefore see
the **same batch**.

**Two ways to split a linear `weight[out, in]`:**

| | weight | input | output | forward comm | backward |
|---|---|---|---|---|---|
| **column** | `Shard(0)` (output features) | replicated | this rank's slice | none | grad of input is a partial sum |
| **row** | `Shard(1)` (input features) | already feature-sharded | a partial sum of the full output | reduce | none |

They pair up as a **region**: a module whose input and output are replicated
and whose inside is sharded. Column linears first, then ops that never mix
features across the split (elementwise ops, per-head attention), then one
row linear. A region costs one collective in forward (its output) and one in
backward (the grad of its input).

For Qwen3's attention: q/k/v are column (each rank gets whole heads), the
attention itself is per head, and `o_proj` is row. For the MLP: gate/up are
column, the SiLU and product are elementwise, `down_proj` is row.

Concretely, Qwen3 0.6B at `tp = 2` (per-rank shapes):

| weight | full | per rank | role |
|---|---|---|---|
| `q_proj` | (2048, 1024) | (1024, 1024) | column: 8 of 16 Q heads |
| `k_proj`, `v_proj` | (1024, 1024) | (512, 1024) | column: 4 of 8 KV heads |
| `o_proj` | (1024, 2048) | (1024, 1024) | row |
| `gate_proj`, `up_proj` | (2816, 1024) | (1408, 1024) | column |
| `down_proj` | (1024, 2816) | (1024, 1408) | row |
| `token_emb` / `lm_head` (tied) | (151936, 1024) | (75968, 1024) | vocab |
| `q_norm`, `k_norm` | (128,) | (128,) | shared: replicated, sees this rank's heads |
| `norm1`, `norm2`, final `norm` | (1024,) | (1024,) | replicated; `seq_local` under SP |

With sequence parallel on `seq`, the residual stream between regions is
`(B, 2048, 1024)` on each rank and `(B, 4096, ·)` inside a region. This is
why the model code reads head counts off tensor widths: inside the
attention region a rank sees 8 Q heads and 4 KV heads, and the 2:1 GQA
grouping still lines up because shards hold whole KV heads with their Q
heads.

**The plan.** The model hands over lists of modules:

| key | meaning |
|---|---|
| `column`, `row` | linears to shard on dim 0 / dim 1 (row linears must have no bias) |
| `regions` | modules that get the two collectives |
| `shared` | modules *inside* a region whose params are replicated but see only this rank's features (per-head norms); their grads are partial sums |
| `embeddings`, `heads` | modules at the ends of the residual stream |
| `vocab` | the subset of those sharded by vocab rows |
| `seq_local` | replicated modules *between* regions (block norms); matters only under sequence parallel |

**Sharding** (`_shard`). On a meta model it just replaces the parameter with
one of the local shape. On real weights it keeps an owning copy of this
rank's slice. A tied weight reached twice is sharded once and both modules
point at the same new `Parameter`. Entries are tracked by `(module,
attribute)` rather than by parameter id, because materializing from meta
replaces the `Parameter` objects.

**The autograd functions.** Each pairs a forward collective with its
backward dual:

| function | forward | backward |
|---|---|---|
| `_ReduceGrad` | identity | `all_reduce(sum)` |
| `_ReduceOutput` | `all_reduce(sum)` | identity |
| `_Gather(partial)` | `all_gather(dim)` | `reduce_scatter(sum)` if consumers produce partial grads, else local slice |
| `_Scatter` | `reduce_scatter(sum, dim)` | `all_gather` |
| `_Slice` | local slice | `all_gather` |

All launch collectives and are `@torch.compiler.disable`d; a compiled block
splits into graphs around them.

**Plain TP** (no sequence parallel): region entry is `_ReduceGrad`, region
exit is `_ReduceOutput`. Between regions every rank holds all activations.

**Sequence parallel.** Between regions the activations are replicated, which
wastes memory and compute. SP shards them along the sequence (or batch)
dim instead: a region **gathers** the sequence on entry and
**reduce-scatters** it on exit, the same bytes on the wire as the two
all-reduces it replaces. Norms and residual adds between regions then run on
1/tp of the tokens. Their params (`seq_local`) get partial grads, so they
join `shared`.

`sp_dim: "batch"` shards dim 0 instead of dim 1: each rank's chunk is
contiguous (no copies around the collectives) but it needs
`micro_batch_size % tp == 0`.

**Vocab parallel.**

- *Embedding* (`_embedding_pre` / `_embedding_post`): subtract this rank's
  row offset from the ids, look up row 0 for ids it does not hold, and zero
  those outputs. The ranks' outputs sum to the full lookup, which is exactly
  a region exit: an all-reduce, or under SP a reduce-scatter that sums and
  shards the sequence in one collective.
- *Head*: the head is a column linear over the vocab. Called as a module it
  reduces the input's grad and gathers the logit slices into full logits.
  The memory-efficient path is the fused loss, which takes the local weight
  and never builds full logits (section 8.4).

`head_input(hidden)` gathers the sequence under SP; the head's hooks call
it, and a loss that bypasses the head module must call it itself (the
trainer's objective does).

The full table:

```
op                     forward              backward
region entry           identity             all_reduce
  under sp             all_gather(seq)      reduce_scatter(seq)
region exit            all_reduce           identity
  under sp             reduce_scatter(seq)  all_gather(seq)
embedding out, sp      (as region exit when vocab-sharded, else:)
                       local slice(seq)     all_gather(seq)
head input, sp         all_gather(seq)      local slice(seq)
head input, vocab      identity             all_reduce
head output, vocab     all_gather(vocab)    local slice(vocab)
```

**`sync()`.** One `all_reduce(sum)` over `tp` for the concatenated grads of
all `shared` params. Everything else replicated needs nothing: TP peers get
the same batch and the same activations, so they compute the same grads.
Nothing re-syncs those replicas, which relies on kernels being deterministic
across peers (as Megatron does).

**`finish_init`.** After a meta build, broadcast everything *not* sharded
over tp, buffers included, from tp coordinate 0.

#### Comm/compute overlap (`tp_overlap.py`)

Only under sequence parallel. The plain path runs each SP collective with
nothing behind it. Overlap fuses a collective with the matmuls next to it
into one autograd node:

```
column(x_local, Ws)   all_gather(x) along the sp dim, then y_i = x_full @ W_iᵀ for every column linear
row(h, W)             y = h @ Wᵀ, then reduce_scatter(y) along the sp dim
```

Wiring (in `TP.__init__` when `overlap != "none"`): the region's pre hook
(`_fused_region_pre`) runs **all** of the region's column linears at once
and parks the outputs in `_column_out`; each column linear's `forward` is
replaced by a function that just pops its parked output; the row linear's
`forward` becomes the fused matmul + reduce-scatter.

Everything works on "rows": the activation with its SP dim moved to the
front and flattened to `(tokens, features)`, so rank `k`'s chunk is a
contiguous block.

Two modes:

- **`"backward"`**: in the column op's backward, compute
  `dX = Σ dY_i W_i`, launch its reduce-scatter **async**, compute the weight
  grads `dW_i = dY_iᵀ X_full` (which do not need it) while it flies, then
  wait. Forward is the plain collective + matmul.
- **`"collective_matmul"`**: additionally split every collective into `tp`
  **ring steps** over token chunks and pipeline them with the matmuls
  (Megatron's `tp_comm_overlap`):
  - `_gather_matmul`: at step `s` this rank holds chunk `r − s`, starts
    receiving chunk `r − s − 1` from its ring neighbour, and computes the
    matmuls on the chunk it holds while the next one arrives.
  - `_matmul_scatter`: at step `s` this rank computes its partial for chunk
    `r − 1 − s`, adds the running sum received from rank `r − 1`, and passes
    it on; the last step lands on its own chunk `r`. The send buffer is held
    until its wait so the allocator cannot hand its memory to the next
    matmul.

Matmuls run in the autocast dtype, and `x` is gathered in that dtype (half
the bytes of the plain path, which gathers the fp32 norm output and casts
after). The ops return the weight grads as ordinary autograd outputs, so
DDP's and FSDP's grad hooks fire as usual.

### 9.4 Expert parallel (`parallelism/expert_parallel.py`)

Split a MoE layer's experts across the `ep` axis and **move the tokens to
the experts** rather than the expert weights to the tokens.

Each ep rank holds `num_experts / ep` experts of every bank (`Shard(0)` on
the expert dim) and its **own batch**: ep ranks are data-parallel for
everything that is not an expert. That is why the mesh's `dp` axis includes
`ep`.

`EP.__init__` shards `bank.gate`, `bank.up`, `bank.down` on dim 0 and sets
`bank.remote = self._remote`.

**Dispatch** (`_remote(bank, x, counts)`; `x` is this rank's rows sorted by
global expert id):

```
1. table = all_gather(counts)                    (sender, expert): who sends how many to whom
2. send  = counts summed per destination rank    experts are assigned to ranks in contiguous
   recv  = table[:, my experts] summed per sender   blocks, so rows sorted by expert are
                                                    already grouped by destination
3. arrived = all_to_all(x, send, recv)           uneven; rows go to the rank holding their expert
4. reorder arrivals from (sender, expert) to expert order; run bank.local once
5. undo the reorder; all_to_all back with the splits swapped
```

The exchange is `_Exchange`, an autograd function whose backward is the
reverse all-to-all, so gradients retrace the same route. Two all-to-alls per
layer in forward and two in backward. The split sizes must be Python ints,
so each layer costs one host sync (`.tolist()`).

**Gradient bookkeeping.** The loss is a mean over all data ranks, ep ranks
included.

- *Dense params*: every rank has a copy and a grad from its own batch, so
  DDP / FSDP average over `dp` (which includes ep), as usual.
- *Expert params*: an expert lives on one ep rank, and the return trip of
  the dispatch already delivered the grads from every ep peer's tokens: a
  **sum** over the ep group. `EP.sync()` multiplies expert grads by `1/ep` to
  make it a mean. DDP / FSDP then average only over the *other copies* of
  that expert: `dp_expert` (the dp axes without ep).

The trainer wires this with `_expert_axis(dense, expert)`, a
`param → axis` function: under DDP it is `dim_of` (`dp` vs `dp_expert`);
under FSDP it is `replicate_dim_of` (`dp_replicate_ep` for dense params,
since each ep rank holds a whole copy of a dense shard; `dp_replicate` for
expert params).

`finish_init` broadcasts everything that is not an expert weight, and all
buffers, from ep coordinate 0.

Measured (notes/KIMI_MOE_H100.md): EP does not pay at this size. 56 small
experts inside one node; `dp_shard=2 x ep=2` was slightly slower than
`dp_shard=4` and used more memory, because dense params are sharded only
2-way.

### 9.5 How the axes compose

| mesh | `parallelism` | what happens |
|---|---|---|
| `dp: 8` | ddp | 8 replicas, bucketed all-reduce over `dp` |
| `dp_shard: 4` | fsdp | every param split 4 ways on dim 0 |
| `dp_replicate: 2, dp_shard: 2` | fsdp | HSDP: reduce-scatter on `dp_shard`, then all-reduce on `dp_replicate` |
| `dp_shard: 2, tp: 2` | fsdp | TP cuts features; FSDP shards what TP left on each rank along dim 0 |
| `dp: 2, tp: 2` | ddp | TP cuts; DDP replicates what TP left |
| `dp_shard: 2, ep: 2` | fsdp | EP cuts experts; dense params sharded over `dp_shard`, replicated over `dp_replicate_ep` |

`tp > 1` together with `ep > 1` is rejected by `validate`.

---

## 10. Optimizer, schedule, grad clipping

### `optimizer/builder.py`

`build_optimizer` makes two param groups. Weight decay applies only to the
`.weight` of `nn.Linear`, `nn.Embedding`, `nn.Conv1d/2d/3d` and
`GroupedLinear`. Biases, norm weights and bare `nn.Parameter`s (gates,
learned queries, log-rates such as KDA's `A_log`) are exempt. The selection
is by **module type**, not `p.dim()`: a 2-d bare parameter is not a matrix
to regularize. `OPTIMIZER_REGISTRY` has `adamw` and `sgd`; the configs use
fused AdamW.

Under FSDP the optimizer is built *after* sharding, so its params and Adam
moments are sharded: 1/N of the optimizer state per rank.

### `optimizer/scheduler.py`

- `WarmupStableDecayScheduler` (`wsd`): linear warmup over
  `warmup_ratio * total_steps` (step `W−1` already reaches scale 1.0), hold,
  then linear decay to 0 over the last `decay_ratio * total_steps`.
- `CosineAnnealingScheduler` (`cosine`): linear warmup, then cosine decay to
  `min_lr_ratio * base_lr`.
- `TrollScheduler`: a random LR every step. Not registered; a joke.

### `core/grad_helper.py: clip_grad_norm`

The global grad norm has to know how grads are laid out. A sharded grad's
norm is spread over the ranks of its mesh axes; a replicated one must be
counted once.

```
norms  = torch._foreach_norm(grads)
groups = norms grouped by shard_dims_of(param)        # e.g. (), ("dp_shard",), ("dp_shard", "tp")
for axes in sorted(groups):                           # sorted: same collective order on every rank
    squared = ||group norms||²
    for dim in axes: all_reduce(squared, dim, "sum")
    total += squared
total = sqrt(total)
clip_coef = clamp(max_norm / (total + 1e-6), max=1);  grads *= clip_coef
```

The trainer's `_grad_shard_dims(param)` is
`parallel.shard_dims + tp.shard_dims_of(param) + ep.shard_dims_of(param)`.
`max_norm=None` measures without clipping. The pre-clip norm is returned for
logging.

---

## 11. Checkpointing and resume

`checkpoint/checkpointer.py`, plus `Trainer.checkpoint` / `_resume`.

### 11.1 What is on disk

```
<checkpointing.dir or repo/checkpoints>/<run_name>/<step>/published/
    model.pt | model_shard{k}.pt + model_shards.json
    optimizer.pt | optimizer_shard{k}.pt + optimizer_shards.json
    scheduler.pt
    trainer.pt                 {step, config, wandb_id}
    rng_dp{c}.pt               cpu + cuda rng state, per dp coordinate
    dataloader_dp{c}.pt        MixtureLoader.state_dict(), per dp coordinate
    prefetcher_dp{c}.pt        the one batch the prefetcher held
    .done{rank}of{world}       per-rank completion markers
```

The directory name is the number of **completed** steps, so resume returns
`state["step"]` with no `+1` anywhere. The run directory is not timestamped
(only the wandb name is): it must be the same on every rank and every
relaunch or `resume: "auto"` could not find it.

### 11.2 Who writes what

| file | writer |
|---|---|
| model / optimizer shards | `_writes_model_state()`: the rank at coordinate 0 on every axis the state is **replicated** over. DDP: rank 0 alone. FSDP, TP, EP each add their shard axis |
| scheduler, trainer | rank 0 |
| rng, dataloader, prefetcher | one per dp coordinate; with TP only the `tp == 0` peer writes |

Before saving, rank 0 prunes to `keep_last_n` complete checkpoints (prune
first: if this save dies, `keep_last_n` complete ones are still there).

### 11.3 Shard layouts

`ShardLayout.of(model, parallel, mesh, tp, ep)` describes how *this run*
lays params out:

- `counts`: shards along each shard axis (TP, then EP, then FSDP: TP and EP
  cut first);
- `coords`: this rank's cell; `index` is its row-major position, i.e. which
  shard file it writes;
- `splits[id(param)]`: the `(axis index, tensor dim)` cuts applied to the
  param, outermost first;
- `shapes[id(param)]`: its unsharded shape (from the outermost strategy that
  cut it, which saw it whole).

The rank at cell `k` writes its **local `state_dict` as is**. Cell 0 also
writes `*_shards.json`: the grid, each tensor's unsharded shape and its
splits. A tensor an axis does not cut is replicated along that axis and read
from coordinate 0.

### 11.4 Resharding on load

Every saved piece owns a **box** of the full tensor. `_box(shape, splits,
counts, coords)` applies `padded_chunk` per cut to get, per tensor dim,
`(first index, real entries, stored length)`.

`_read` builds one tensor of the *current* layout from its saved pieces: for
every saved cell, intersect the saved box with the box this rank wants, and
copy the overlap. So a checkpoint saved on **any** grid (including
unsharded) loads onto **any** current layout: FSDP ↔ HSDP ↔ DDP, a different
GPU count, with or without TP.

Files are opened with `torch.load(..., mmap=True)`, so a rank reads only the
byte ranges it owns and no rank materializes the full model. `_read` always
returns an owning copy, because handing an mmap view to `load_state_dict`'s
deepcopy would drag the whole backing storage along.

**Optimizer state follows its param.** A state tensor shaped like the param
(Adam's `exp_avg`, `exp_avg_sq`) is a "follower" and is sharded the same
way; anything else (the `step` counter) is replicated. On load, a tensor
saved whole is treated as following its param if it has the param's full
shape.

`_legacy_meta` upgrades the older single-axis metadata format.

**Worked example.** A parameter with 10 rows, saved under FSDP on 4 shards,
resumed on 2. `padded_chunk(10, 4)` gives every saved shard 3 stored rows:

```
saved cell 0: rows [0, 3)     saved cell 2: rows [6, 9)
saved cell 1: rows [3, 6)     saved cell 3: row  [9, 10) + 2 rows of zero padding
```

The new layout wants 5 rows per rank. Rank 0's box is `[0, 5)`: it copies
rows 0-2 from cell 0 and rows 3-4 from cell 1. Rank 1's box is `[5, 10)`:
row 5 from cell 1, rows 6-8 from cell 2, row 9 from cell 3 (the recorded
unsharded shape says where cell 3's real rows end, so its padding is never
read). Each rank touches only those byte ranges of the mmapped files. The
same intersection logic handles a second axis: under FSDP + TP a
column-parallel weight is cut on dim 1 by `tp` first and on dim 0 by
`dp_shard` second, and its box is a rectangle.

### 11.5 Completion without a barrier

`begin(step)` shares a fresh attempt UUID across ranks. Each rank writes
under `<step>/.attempt-<uuid>/`; `commit(step)` writes its `.done{rank}of{world}`
marker after its last file. Once every rank has committed, a writer atomically
renames that directory to `published/`. No collective fences the background
write. Readers ignore abandoned attempts, even if they have a different mesh
or their own shard index. Completed legacy flat steps also load. A new save at a completed
step raises `FileExistsError` rather than mixing files from two layouts.
To branch from an older step, copy it into a new run directory.

### 11.6 Async save

With `async_save` (the default in the trainer), `save_*` snapshot state to
CPU (`_snapshot`: a detached copy training cannot mutate) and return.
`commit()` hands the queued snapshots to a background thread that writes the
files and then the marker, while training continues. At most one save is in
flight: `begin()` and `wait()` block on the previous one and re-raise
anything it failed with. The thread is not a daemon, so a save that has
started finishes even if training dies. The trainer calls `wait()` before
exiting.

### 11.7 Resume (`Trainer._resume`)

`checkpointing.resume` is `null`, `"auto"` (latest complete step) or an
explicit step (an error if it is not complete).

1. Load `trainer.pt`. If the mesh changed, `resume_dataloader` must be
   `false`: model and optimizer state reshard onto any mesh, but the
   per-dp-rank dataloader files do not.
2. `load_model` with the current layout.
3. `_resume_optimizer`: per-param state comes from the checkpoint,
   **hyperparameters from this config** (`load_state_dict` would otherwise
   bring back the old ones). If `resume_scheduler` is true the LR and
   scheduler state come from the checkpoint. If false, this config's
   schedule is fast-forwarded to `step` and its LR applied immediately, so
   the first resumed step does not use the step-0 LR.
4. Dataloader: restore the prefetcher's held batch and the loader state, or
   (with `resume_dataloader: false`) `reseed(seed + step)` for a fresh
   shuffle rather than a replay of the run's own order.
5. RNG: each dp rank restores its own stream; a rank with no file (the mesh
   grew) keeps its seed-derived stream.
6. `resume_wandb_id` so wandb reattaches with `resume="must"`.

Verified in the notes: a resume from step 30 matches the uninterrupted run's
losses to 4 decimals through a mix-schedule switch.

---

## 12. Experimental architectures: VLM, looped, masked diffusion

Three model families built on Qwen3. They were developed on
`claude/experimental-arch` and are now merged into `main` (`e3f7994`).
Write-up with numbers: `notes/EXPERIMENTAL_ARCHS.md`. Tests:
`tests/experimental_archs.py`.

| arch | registry name | config | new code | what it touches elsewhere |
|---|---|---|---|---|
| Qwen3 + SigLIP VLM | `qwen3_vl` | `qwen3_vl_coco.json` | `models/vlm/{siglip,vlm}.py` | Qwen3 `inputs_embeds`; caption rows in the loader; objectives pass extra batch keys; the trainer hands the image spec to the loader |
| looped transformer | `looped_qwen3` | `looped_qwen3_climbmix.json` | `models/looped/looped.py` | Qwen3 `transformer_blocks()` / `run_block()` / `depth` |
| masked diffusion LM | `qwen3_dense` + `causal: false` | `qwen3_diffusion_climbmix.json` | `objectives/masked_diffusion.py`, `inference/diffusion_generate.py` | Qwen3 `causal` flag; per-token `weights` in the fused loss |

The hooks these needed in `Qwen3` (section 6.3) are small: a `causal` flag,
`inputs_embeds`, `transformer_blocks()`, `run_block()` and `depth`.

### 12.1 The VLM

LLaVA-style: vision tower → MLP projector → image features replace
placeholder tokens in the text embeddings → the Qwen3 decoder runs as usual.

```
pixel_values (N, 3, 224, 224) uint8
   │  SiglipVisionTower: cast + x/127.5 − 1, patchify, 12 ViT blocks
   ▼
(N, 196, 768) patch features
   │  Projector: 2x2 pixel shuffle → fc1 → GELU → fc2
   ▼
(N, 49, 1024) image tokens
   │  masked_scatter into the <|image_pad|> positions of token_emb(ids)
   ▼
Qwen3 decoder (1-d RoPE over the whole sequence) → hidden → fused CE on caption + eos
```

**`SiglipVisionTower`** (`models/vlm/siglip.py`). A plain pre-norm ViT with
no CLS token; defaults are siglip-base-patch16-224 (12 layers, width 768, 12
heads, MLP 3072, about 86M params).

- `patch_embedding`: `Conv2d(3, 768, kernel 16, stride 16)`. A 224 x 224
  image becomes a 14 x 14 grid; `.flatten(2).transpose(1, 2)` gives
  `(N, 196, 768)`.
- `position_embedding`: `nn.Embedding(196, 768)`; its whole weight is added
  to the patches (learned absolute positions, no interpolation).
- `SiglipBlock`: `x + self_attn(layer_norm1(x))`, then
  `x + mlp(layer_norm2(x))`. Attention is plain bidirectional SDPA with
  `num_heads = 12`, head dim 64, **with biases** on q/k/v/out. The MLP is
  `fc2(gelu_tanh(fc1(x)))`.
- `post_layernorm` at the end.
- **uint8 handling**: if `pixel_values` is uint8 (what the loader sends) it
  is cast to the conv weight's dtype and normalized as `x / 127.5 − 1`,
  which is SigLIP's mean = std = 0.5. Float inputs are assumed to be in
  `[-1, 1]` already.
- Module names follow HF's `SiglipVisionModel` (`patch_embedding`,
  `layer_norm1`, `self_attn.q_proj`, `mlp.fc1`, `post_layernorm`), so loading
  pretrained weights would be a key rename rather than a re-layout. No
  pretrained loading exists yet.
- `init_weights`: Normal(0, 0.02) for linear / conv / embedding weights,
  zero biases, LayerNorm at (1, 0).

**`Projector`** (`models/vlm/vlm.py`). With `pixel_shuffle = r > 1`, each
`r x r` patch neighbourhood is folded into one token (idefics3 / SmolVLM
style):

```python
# (N, grid*grid, D) → (N, (grid/r)^2, r*r*D)
g = grid // r
x.view(N, g, r, g, r, D).permute(0, 1, 3, 2, 4, 5).reshape(N, g * g, r * r * D)
```

The view splits the 14 x 14 grid into 7 x 7 windows of 2 x 2; the permute
brings each window's two inner axes together; the reshape concatenates a
window's 4 patch vectors. With `r = 2`: 196 patches of 768 → 49 tokens of
3072, cutting the image's share of the sequence by 4. Then
`fc1 (3072 → 1024) → GELU → fc2 (1024 → 1024)`.

**`Qwen3VL(Qwen3)`**. A subclass adding `vision`, `projector`, and:

- `num_image_tokens = (grid // pixel_shuffle)²` = 49 and
  `image_size = grid * patch stride` = 224. These fill the two optional
  `LanguageModel` attributes; the trainer passes them to the loader, which
  uses them to build caption rows. That is the only coupling between the
  model and the data path.
- `forward(x, pixel_values=None, **kwargs)`: with no pixels it is plain
  Qwen3 (text-only batches work). Otherwise

  ```python
  embeds   = self.token_emb(x)                              # (B, S, 1024)
  features = self.projector(self.vision(pixel_values))      # (N, 49, 1024)
  slots    = (x == self.image_token_id).unsqueeze(-1)       # (B, S, 1) bool
  embeds   = embeds.masked_scatter(slots, features.to(embeds.dtype))
  return super().forward(x, inputs_embeds=embeds, **kwargs)
  ```

  `masked_scatter` fills the `True` positions in row-major order from the
  source's elements in order, so image `i`'s 49 features land in row `i`'s
  49 `<|image_pad|>` slots. It relies on the number of placeholder tokens
  equalling `N x 49`, which the loader guarantees. `x` is still passed so
  positions are computed from the ids.
- `init_weights` also initializes the tower.
- `tp_plan` raises `NotImplementedError`.

**Data path end to end.**

1. Config (`qwen3_vl_coco.json`): `data.source` is
   `{"path": "hf://datasets/jxie/coco_captions", "files": "data/train-*",
   "text_field": "caption", "image_field": "image", "window_blocks": 16}`;
   `seq_len: 128`; `image_token_id: 151655` (Qwen's own `<|image_pad|>`);
   `pixel_shuffle: 2`. It still sets `workers: 8` explicitly; with the new
   default that line is no longer needed.
2. Trainer: `vision=(model.image_size, model.num_image_tokens)` goes to
   `build_dataloader` when `num_image_tokens is not None`.
3. `ParquetSource` with images: one row group per block; `fetch` returns
   `input_ids`, `labels`, `pixel_values` (section 5.7). With 49 image tokens
   the prefix is 51 tokens, leaving 77 for caption + eos.
4. `MixtureLoader` stacks uint8 pixels into a pinned tensor;
   `CUDAPrefetcher` copies it to the GPU.
5. `ARObjective`: `model_inputs(batch)` returns every batch key except
   `input_ids` and `labels`, so `pixel_values` reaches `forward` as a keyword
   argument. Fused CE scores only caption + eos positions.

**Parallelism and limits.**

- **DDP** works and is what was run on GPUs.
- **FSDP**: only the decoder blocks are units, so the vision tower and
  projector sit in the **root unit**: gathered for the whole step and not
  compiled. Fine at siglip-base; a larger tower would want its blocks as
  units. Tested only on gloo/CPU.
- **TP: not supported.** TP's embedding hooks shard the sequence before the
  image features are spliced in.
- One image per row, padded, no packing: about 45% of each 128-token row is
  padding at COCO caption lengths.
- No pretrained weights, so nothing yet shows the model uses the image
  beyond the CPU tests (changing one image moves only its own row, and only
  from the image span on; grads reach every vision / projector param; uint8
  and float pixels agree).

Measured on 4x H100 NVL, DDP: 664M params; micro 64 gives 172k tok/s
(~1,350 images/s); micro 128 gives 216k tok/s (~1,690 images/s), kept in
`qwen3_vl_coco_ddp_h100.json`. Token counts include padding and image
tokens. The short 32k-token step was dominated by per-step costs (a full
664M-parameter grad all-reduce, AdamW), which doubling the batch amortizes.

### 12.2 The looped transformer

`models/looped/looped.py`. A depth-recurrent Qwen3:

```
tokens → prelude → [core] x num_loops → coda → lm_head
```

Effective depth is `prelude + core * num_loops + coda` at the parameter
count of `prelude + core + coda`. The shipped config is 2 + 4x6 + 2: depth
28 (the same as the 0.6B baseline) with 8 distinct blocks, 275M params.

How it is built:

- `LoopedQwen3.__init__` calls `Qwen3.__init__` with
  `prelude + core + coda` layers, then **regroups** the block list:
  `self.blocks = [*prelude, LoopedCore(core, num_loops), *coda]`.
- `LoopedCore.forward` applies its `layers` in order, `num_loops` times.
- The core is registered **only** through `self.blocks`; `self.core` is a
  property that indexes it (`core_index`). A second submodule attribute
  would put every core weight in the `state_dict` twice.
- `self.depth` is the unrolled depth, which sets the residual init scale
  `1 / sqrt(2 * depth)`.
- `transformer_blocks()` returns every distinct `Qwen3TransformerBlock`
  (flattening the core), which is what `init_weights` and `tp_plan` iterate.

Why "one module in `blocks`" matters:

- **FSDP**: the core is one unit, so its weights are gathered once and
  reused for every iteration, not gathered `num_loops` times.
- **Compile**: one graph, with the loop unrolled.
- **Activation checkpointing**: `run_block` sets
  `core.activation_checkpointing` and the core checkpoints **per block
  application**. Checkpointing the whole core as one unit would recompute,
  and hold, every iteration at once.

`model.core.num_loops` can be changed after training to spend more or less
compute per token. The model does not implement random-depth training or
state injection (Geiping et al.), so extrapolating to more loops is not
expected to help.

Measured (4x H100, DDP): 248.9k tok/s vs the AR baseline's 238.2k, +4.5% at
the same depth, because it all-reduces 48% of the gradients. Peak memory
31.4 vs 36.9 GiB.

### 12.3 Masked diffusion

`objectives/masked_diffusion.py` (MDLM / LLaDA). The model is ordinary Qwen3
with `causal: false`; everything else is in the objective.

**Forward process** (`noise`). Per row draw a noise level
`t ~ U(eps, 1)` (`eps = 1e-3` keeps `1/t` bounded). Each token is replaced
by `[MASK]` independently with probability `t`, never at an `ignore_index`
position. Targets are the original token at masked positions and
`ignore_index` elsewhere. `[MASK]` is id 151669, the first unused slot of
Qwen's padded 151,936 vocab, so no embedding resize is needed.

**Loss.** An upper bound on the sequence NLL:

```
E_t [ (1/t) * Σ over masked i of −log p(x_i | x_t) ] / num_tokens
```

There is no next-token shift: position `i` predicts its own token. The fused
loss divides by the number of non-ignored targets, which here is
`num_masked`, so the objective passes `weights = (1/t) * (num_masked /
num_tokens)` to get a mean over **all** tokens instead. The unfused path
computes the same thing directly with `reduction="none"`.

**`causal: false`** switches both attention paths: SDPA gets
`is_causal=False`, and the padding-mask path drops the `tril` term.
`doc_mask` is causal-only (and finds documents by eos in the input ids,
which the objective may have masked), so the trainer rejects the
combination.

**Sampling** (`inference/diffusion_generate.py`), LLaDA's low-confidence
remasking:

```
x = [prompt, MASK x gen_len]
for step in range(steps):
    k = ceil(masks_left / steps_left)
    logits = model(x);  logits[..., mask_id] = −inf
    pred = argmax(logits)            (or gumbel-max sampling at temperature > 0)
    confidence = softmax(logits)[pred], set to −1 at already-revealed positions
    reveal the k most confident masked positions with their predictions
```

Every step predicts all masked positions but commits only the most
confident ones, so `gen_len / steps` tokens are revealed per step.

Measured (4x H100, DDP): 199.4k tok/s, −16.3% vs AR, because bidirectional
attention cannot skip the upper triangle. `eval_ppl.py` is AR-only and
reports a meaningless number on a diffusion checkpoint.

All three: loss going down in these short runs is a wiring check, not a
quality claim. Only DDP was run on GPUs; FSDP and TP for these models were
tested on gloo/CPU only.

---

## 13. Inference and profiling

`inference/common.py: load_model_and_tokenizer` builds the model, and calls
`checkpointer.load_model(model, step)` with the default **unsharded** layout,
so a checkpoint saved sharded by FSDP / TP / EP is reassembled into full
weights by the same resharding load. Single process, no mesh.

- `inference/export.py`: write one plain `state_dict` file. CPU; needs host
  memory for the full weights.
- `inference/eval_ppl.py`: mean loss and perplexity over freshly streamed
  batches of the *training* set with the seed bumped by 1. There is no
  held-out split, so it is a progress signal, not a benchmark. Uses the
  unfused loss.
- `inference/chat.py`: a text-continuation REPL with temperature and top-k.
  A base LM with no chat template. **No KV cache**: every new token
  recomputes the full prefix.
- `inference/diffusion_generate.py`: sampling from a masked-diffusion
  checkpoint with low-confidence remasking (section 12.3).

`profiling/overlap.py` measures how much of the grad all-reduce hides behind
backward. It runs warmup steps, profiles a few `train_step`s with
`torch.profiler` (CPU + CUDA), exports a Chrome trace, and analyzes it: GPU
kernels are split into comm (`ncclDevKernel_*`) and compute; the *union* of
each is taken (kernels on different streams overlap in time, so summing
would double-count); then

```
hidden  = comm ∩ compute
exposed = comm − hidden        ← the number to optimize
```

It also ranks the largest NCCL kernels by exposed time. The tied-embedding
grad is ready last, so its reduce is always exposed: the "structural tail".
`--analyze trace.json` re-analyzes an existing trace with no GPUs.

---

## 14. Tests and CI

Each test is a standalone script (`uv run tests/<name>.py`), most on CPU
with the gloo backend and several ranks spawned locally.

| test | checks |
|---|---|
| `collective.py` | every collective, incl. `all_gather(reduce_scatter(x)) == all_reduce(x)` |
| `placement.py`, `dtensor.py` | placement math, the redistribute table |
| `data_parallel.py` | DDP grad parity and accumulation parity vs single process |
| `fsdp2.py` | FSDP parity and memory invariants; `reshard_after_forward=False` gather count |
| `tensor_parallel.py` | TP equivalence across ddp/fsdp x vocab/sp/overlap, meta init, checkpoint |
| `expert_parallel.py` | dispatch, grads, meta build, checkpoint |
| `missing_grads.py` | grad sync when some params get no grad, DDP + FSDP |
| `grad_helper.py` | sharded clip vs `torch.nn.utils.clip_grad_norm_` |
| `checkpointer.py`, `sharded_checkpoint.py` | roundtrip; resharding between grids |
| `mixture_loader.py` | schedule, rank split, resume, HTTP range reads |
| `data_sources.py` | JSONL byte ranges, zst/gz, parquet, captions, resume, HTTP |
| `doc_mask.py` | a packed row equals each doc alone (Qwen3 + OLMo 3 windows) |
| `models.py` | model contracts (OLMo 3, Kimi), `_kda_scan` vs `_kda_reference`, `checkpoint_kda` parity, MoE dispatch |
| `experimental_archs.py` | bidirectional attention, diffusion noise / loss / sampler, looped == unrolled flat model, VLM image-token wiring and uint8 pixels, 2-rank FSDP for looped and VLM, weighted vocab-parallel loss |
| `fused_linear_ce.py` | fused loss vs `F.cross_entropy`; **needs CUDA**, not in CI |
| `bench_dataloader.py` | loader throughput benchmark |

`.github/workflows/ci.yml` runs `ruff check` and the CPU suites, installing
CPU torch from `pyproject.toml` (not `uv.lock`) to avoid multi-GB CUDA
wheels. `AGENTS.md` at the repo root has the short version of how to run
things: `uv run` (`--no-sync` to leave the env alone),
`uvx ruff@0.14.0 check .`, and the benchmark rule.

---

## 15. Appendix: one microbatch, tensor by tensor

A concrete trace of `qwen3_dense_climbmix_fsdp_h100.json`: Qwen3 0.6B,
`mesh: {dp_shard: 4}`, FSDP, `micro_batch_size` 8, `global_batch_size` 32,
`seq_len` 4096, `doc_mask` on. So 4 ranks, one microbatch per step
(`32 / (8 x 4)`). Shapes are for one rank.

**Data.**

| step | tensor | shape | dtype |
|---|---|---|---|
| `MixtureLoader.__next__` | `input_ids`, `labels` | (8, 4096) | int64, pinned host |
| `CUDAPrefetcher` | same | (8, 4096) | int64, cuda (copied on the side stream during the previous step) |

**Forward** (`Qwen3.forward`, under `autocast(bfloat16)`).

1. `doc_mask(ids, eos_id)` → `position_ids` (8, 4096) and one `BlockMask`.
   Built once, outside the compiled blocks.
2. FSDP root forward-pre hook: gather the root unit. The tied embedding is
   stored as an fp32 shard of `151936 / 4 = 37984` rows, (37984, 1024), and
   gathered into a bf16 (151936, 1024) buffer, 311 MB. The final norm's
   weight comes with it. Block 0's gather is started (prefetch 1).
3. `token_emb(ids)` → (8, 4096, 1024) bf16. `to_compute_dtype` is a no-op
   here (the gathered weight is already bf16); under DDP it is the cast that
   makes the stream bf16.
4. `rope(position_ids)` → `cos`, `sin` (8, 1, 4096, 128) fp32, not cached
   (positions restart per document).
5. Each of 28 blocks, compiled:
   - forward-pre hook: wait for this block's gather, start the next block's.
   - `norm1` → `q_proj` (2048 x 1024), `k_proj`, `v_proj` (1024 x 1024).
   - split heads: Q (8, 16, 4096, 128); K, V (8, 8, 4096, 128).
   - `q_norm`, `k_norm` per head, RoPE on Q and K.
   - flex attention under the `BlockMask` with GQA → (8, 16, 4096, 128).
   - `o_proj` (1024 x 2048) → residual add.
   - `norm2` → SwiGLU with `ffn_dim = 2816` (`swiglu_ffn_dim(1024)`):
     `gate_proj`, `up_proj` (2816 x 1024), `down_proj` (1024 x 2816) →
     residual add.
   - forward-post hook: reshard (the gathered buffers shrink to 0 bytes).
6. `norm(x)` → hidden (8, 4096, 1024). The head is skipped
   (`return_final_hidden=True`).

**Loss** (`fused_linear_cross_entropy`).

- Labels shifted by one; the last position of each row is `ignore_index`.
- Hidden flattened to (32768, 1024); 8 chunks of 4096 rows.
- Per chunk: logits (4096, 151936) fp32, 2.3 GiB, transient; `grad_logits`
  in bf16, 1.2 GiB, transient; `grad_hidden` written into a (32768, 1024)
  buffer; `grad_weight` accumulated into one fp32 (151936, 1024) buffer,
  0.6 GiB.
- Returns the mean loss; divided by `microbatches_per_step` (1 here).

**Backward.**

1. The fused op's backward scales `grad_hidden` and `grad_weight` in place.
   `grad_weight` is the head's contribution to the tied weight. Autograd
   sums every contribution to a leaf before its grad hook fires, and the
   embedding's contribution comes at the very end of backward, so the tied
   weight's hook fires last.
2. The final norm's grad lands (a root-unit param; the root stays open).
3. Blocks 27 → 0. For each: backward-pre hook closes the previous block,
   re-gathers this block's weights and starts the gather for the one before
   it; the block's backward runs; when its last grad lands, `_post_backward`
   casts grads to fp32 (`reduce_dtype`), launches async
   `reduce_scatter(avg)` over `dp_shard`, and reshards.
4. The embedding's contribution arrives and the tied weight's hook fires.
   The root unit is now complete: close open blocks, reduce-scatter the
   root's grads, reshard the root.

**Step.**

- `parallel.sync()`: wait for the remaining reduce-scatters; every `.grad`
  is now a fp32 shard shaped like `param.data`.
- `clip_grad_norm` with `shard_dims = ("dp_shard",)`: local squared norm,
  one scalar `all_reduce(sum)`, sqrt, scale.
- Fused AdamW on the shards; each rank holds 1/4 of the params and 1/4 of
  the Adam moments.
- `scheduler.step()`.

Collectives in this step, per rank: 2 all-gathers per parameter (forward and
backward) for the blocks and 1 for the root's, 1 reduce-scatter per
parameter, 1 scalar all-reduce for the norm. With
`fsdp.reshard_after_forward: false` the blocks' backward gather disappears.

Under DDP the same step has no gathers at all: several dozen bucketed
all-reduces (about 1.6 GiB of block grads in buckets of at most 25 MB, plus
the 0.6 GiB tied embedding on its own) launched from grad hooks during
backward.

---

## 16. Loose ends found while reading

Small things that do not match, in case they are worth cleaning up. None
affect correctness as far as I can tell.

- README's repository layout still lists "packing" under `dataloader/`;
  `packers.py` is gone.
- `notes/DATA_MIXING.md`, "design choices", still says "no worker
  processes"; the loader now has them and defaults to 8 for image sources.
  Its memory figure (128 MB per source) also predates
  `prefetch_windows: 2`.
- `configs/qwen3_vl_coco.json` still sets `"workers": 8`, now redundant with
  the default.
- `notes/KIMI_MOE_H100.md` says `_kda_chunk` is compiled and
  `KDA_CHUNK = 128`. The code compiles `_kda_intra` and has
  `KDA_CHUNK = 64` with `KDA_SUB = 16`.
- Stale comments from the old HF loader: `Checkpointer.load_dataloader`
  ("weights_only rejects the hf dataset state"), `CUDAPrefetcher` ("needs
  pin_memory=True on the dataloader"; the loader pins by itself), and
  `profiling/overlap.py`'s last line ("dataloader workers re-import
  `__main__`").
- `trainer.py` has three lines of trailing whitespace before the new
  `@debug_time` decorators (`_build_model`, `_compile`, `_build_mesh`).
- `AXIS_ORDER` includes `pp` and `cp`, which `validate` rejects above
  size 1.
- Round 3 in `notes/CHANGES.md` (bf16 residual stream under DDP, the fused
  CE change, `reshard_after_forward`, `checkpoint_kda`) is explicitly **not
  yet measured** on GPUs, and `tests/fused_linear_ce.py` needs CUDA and was
  not run.
