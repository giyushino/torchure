> **Superseded (2026-12-18):** the current roadmap is [ROADMAP_2027.md](ROADMAP_2027.md). This file is kept as the dated record and is no longer updated.

# roadmap

**December 16 continuation:** the implementation and experiment milestones
following this original roadmap are in [NEXT_PHASE.md](NEXT_PHASE.md).
The dated status blocks below are historical.

where torchure is going: a pure-pytorch training stack that composes every
major parallelism (DP/DDP, FSDP2, TP/SP, CP, EP, PP) over a named device mesh,
and trains multiple model families (dense AR, MoE, masked-diffusion LMs)
through the same trainer/objective/dataloader abstractions.

this document is ordered by dependency, not by calendar. each phase lists what
gets built, the design decisions that have to be made (with the current lean),
and a concrete exit criterion — nothing counts as done until the parity test
passes and the numbers are in CHANGES.md.

## guiding principles

these already shaped the code; write them down so future phases don't drift:

1. **own the primitives.** all comm goes through `torchure/core/collective.py`
   — nothing else touches `torch.distributed` comm ops directly. mesh, dtensor,
   fsdp2, tp, cp, ep are implemented here, not imported from
   `torch.distributed.*` wrappers. pytorch's versions are the reference to test
   against, not the dependency.
2. **correctness before throughput.** every parallelism must reproduce the
   single-gpu loss curve (tiny model, fp32, tight tolerance) before any
   overlap/perf work on it starts. gloo/cpu first (`mp.spawn`, no gpus needed),
   nccl second.
3. **measure everything.** the CHANGES.md discipline (baseline, ablation,
   adopted-or-rejected, profile snapshot) extends to distributed: every phase
   ends with a scaling table (tps/gpu, memory/gpu, comm overlap % from the
   profiler trace).
4. **per-block granularity is the contract.** `model.blocks` is the unit of
   compile, FSDP wrapping, activation checkpointing, and PP stage splitting.
   new architectures must expose it.
5. **config-driven.** every parallelism/feature is a json config knob with a
   safe default; eager/single-gpu must always keep working for debugging.
6. **minimal deps.** no framework imports (megatron, deepspeed, accelerate,
   liger). optional integrations (wandb, torchao fp8) stay optional.

## current state (2026-11-09)

phases 0 and 1 are done. phase 2 (fsdp2 + hsdp) is running and measured
(FSDP2_H100.md); meta init (2.3), activation checkpointing (2.4) and uneven
shards landed 11/10. phase 3 (sharded checkpointing with resharding load,
async save) landed 11/9, so fsdp runs are resumable, and SIGTERM now
checkpoints and exits. tensor parallel (phase 4) landed 11/10: tp over ddp
or fsdp, vocab-parallel embedding with a parallel fused loss, sequence
parallel, meta-device init. see the phase 4 status block. tp throughput,
the batch-dim sp layout and comm overlap were measured 11/12 (TP_H100.md).

**12/04:** context parallel (phase 5) and pipeline parallel (phase 7) landed,
wired into the trainer and the config validator, with part of phase 8 (the
golden 3d test, through the trainer). all of it is verified on cpu / gloo
only: no gpu has run cp or pp yet, so their exit criteria that need
hardware are still open. see the status blocks in phases 5, 7 and 8. the
table and the debt list below were written 11/09; rows touched since are
dated.

the 7/30 overlap trace (DDP.md) sharpens what phase 2 is *for* on this
hardware: at 8 gpus the grad all-reduce (442 ms/step) no longer fits inside the
backward window (~350 ms), so 156 ms/step is exposed no matter how it is
bucketed. FSDP2's reduce-scatter moves half the bytes of an all-reduce, which
is the direct fix — phase 2 is a throughput lever here, not only a memory one.

| area | state |
|------|-------|
| `core/collective.py` | **done.** all 7 ops implemented against the documented contracts; 12 tests green on gloo (`tests/collective.py --world-size 4`, in ci). nccl sweep still owed |
| `core/mesh.py` | **done.** named axes over the flat rank space: per-axis groups, strides, coordinates, `flatten()` for virtual axes (dataloader's dp coord) |
| `core/placement.py`, `core/dtensor.py` | **done (phase 2.1).** `Shard / Replicate / Partial` value types and a bookkeeping `DTensor` with an explicit redistribute table; no op dispatch. tests in `tests/placement.py`, `tests/dtensor.py` |
| `parallelism/data_parallel.py` | **done (phase 1).** bucketed grad all-reduce launched from `register_post_accumulate_grad_hook`, overlapped with backward; flat-buffer buckets with `.grad` repointed at views, oversized params (the tied embedding) reduced in place; dp=1 is a total no-op. `requires_sync` gives no_sync semantics for grad accumulation (1.3). grad parity + accumulation parity tested on gloo (`tests/data_parallel.py`) |
| `core/grad_helper.py` | **done (phase 1.3).** `clip_grad_norm(params, mesh, max_norm, shard_dims=())` — placement-aware global grad-norm clip, returns the pre-clip norm for logging. local path matches `torch.nn.utils.clip_grad_norm_` and runs at memory-bandwidth limit (~10 ms / 2.1 GiB of grads, ~1.8% of a step); sharded path is what fsdp passes its shard axis to. tests in `tests/grad_helper.py` |
| `parallelism/fsdp2.py` | **done (phase 2.2, 2.5).** per-param `Shard(0)` along `dp_shard`, hsdp when `dp_replicate > 1`. model-agnostic: the caller passes the unit modules (`units=model.blocks`), everything else is the root unit; fsdp reads no model attribute names. async gather with prefetch, reduce-scatter per microbatch, fp32 sharded masters + bf16 gathered buffers. uneven dims are zero-padded to equal shards. built from a meta-device model it allocates only this rank's shards (`finish_init()` after the model's init). hooks stand down for activation checkpointing's forward re-run. not done: dedicated comm stream, flat per-unit buffers. `tests/fsdp2.py` (gloo, in ci) |
| `parallelism/tensor_parallel.py` | **done (phase 4).** model-agnostic engine: column linears `Shard(0)`, row linears `Shard(1)`, one forward and one backward collective per region, vocab-parallel embedding / head, sequence parallel, grads of shared params all_reduced in `sync()`. the model supplies the plan (`Qwen3.tp_plan`). composes with ddp or fsdp on the dp axes. builds from a meta model, so no rank holds full weights. `tests/tensor_parallel.py` (gloo, in ci) |
| `parallelism/context_parallel.py` | **done on cpu (phase 5, 12/04).** ring attention over the cp axis with zigzag / contiguous layouts, global rope positions, sliding windows and document masking in the ring; composes with ddp / fsdp, tp and pp. model-agnostic (`cp_plan`: qwen3, llama3, olmo3, looped). kernel is plain matmul + softmax, not flash. never run on a gpu. `tests/context_parallel.py` (gloo, in ci) |
| `parallelism/pipeline_parallel.py` | **done on cpu (phase 7, 12/04).** gpipe and 1f1b over the pp axis, tied embedding / head shared by the end stages, stages cut by block count or by cost; composes with ddp / fsdp, tp and cp. model-agnostic (`pp_plan`: qwen3, llama3, olmo3, looped, vlm). never run on a gpu, bubble not measured on one. `tests/pipeline_parallel.py` (gloo, in ci) |
| models | qwen3 dense (0.6B validated, per-block compile, ~13k tps on A40, 73.5k global on 8x A40; 4x h100 nvl on cuda 13: 239k ddp, 245.5k fsdp micro 8 + bf16 reduce, 4B fsdp 50k — beats torchtitan, see TORCHTITAN_COMPARE.md); llama3 landed 12/04 (M2), cpu-tested only, no pretrained weights |
| trainer | **12/04:** also runs on cpu (fp32, gloo) when there is no cuda, which is what `tests/trainer.py` and `tests/sigterm.py` (both in ci) launch; held-out eval every `eval.every` steps. single-gpu and dp through the same path (world_size=1 is not a special case). lifecycle build → parallelize → init → optimizer → data, so sharded init slots in without reordering. grad accumulation (`global_batch_size / (micro_batch_size × dp)` microbatches) and grad-norm clipping both land in `train_step`; `train_step` returns a metrics dict (loss, grad_norm). metrics are printed by rank 0 and, with `wandb.enabled`, logged to wandb (`_log_metrics`). `self.parallel` is DDP or FSDP behind one surface (`requires_sync`, `sync()`, `shard_dims`, `shard_dim_of`), so `train_step` and checkpointing never branch on the strategy. torch is seeded from `config.seed`: one shared seed through init, then a per-dp-rank stream (`seed + 1 + dp coord`) |
| checkpointing | **done (phase 3; multi-axis layout 11/10).** shard layouts are a grid over one or more axes (dp_shard, tp), each piece a box of the full tensor, so any grid loads onto any other. per-step dirs, `resume: null \| "auto" \| <step>`, full state (model/optimizer/scheduler/dataloader/rng/config). sharded: one rank per shard writes `{model,optimizer}_shard{k}.pt`, load reshards any saved shard count onto the current layout (fsdp ↔ hsdp ↔ ddp) via mmap range reads. per-dp-rank dataloader and rng files. per-rank `.done{rank}of{world}` markers instead of a barrier. async by default (`checkpointing.async_save`): cpu snapshot, background-thread write. a mesh change needs `resume_dataloader: false`. the prefetcher's held batch is saved, so resume no longer skips one. SIGTERM → checkpoint at the next log point → exit (second SIGTERM kills). tests: `tests/checkpointer.py`, `tests/sharded_checkpoint.py` (both in ci) |
| objectives | AR CE, with the chunked fused-linear-CE landed and wired into `ARObjective` (default on). backward scales the stashed grads in place — see DEV_LOG 7/27 |
| dataloader | **one path (11/19)**, no torch DataLoader / hf `datasets`: `data.source` (one dataset) or `data.mix` (a python schedule, `mixes/*.py`). sources: raw jsonl (byte-range blocks split at newlines, no index), jsonl.zst/.gz (whole-file blocks), parquet (row-group blocks), all tokenized on fetch threads (or `data.workers` processes); image-caption parquet decoded the same way (uint8 pixels); optional pre-tokenized token shards (`tokenize_shards.py`). local / http / `hf://`, kept-alive connections + cached hub redirects. exact per-step counts, rank-disjoint blocks, O(1) resume. loader-only 5.9x the old hf path's text tok/s and 4.5x its coco images/s, first batch in seconds; end-to-end equal to the old path for text and the vlm (vlm with `data.workers`) — DATA_LOADING.md, DATA_MIXING.md, `tests/{data_sources,mixture_loader}.py` (ci). feeds the CUDA prefetcher. packing allows cross-document attention unless `doc_mask` is on (flex attention, qwen3 + olmo3; TORCHTITAN_COMPARE.md) |

### known correctness debt

- **torch now comes from the cuda 13.2 index** (13.0 from 11/19, +22% tok/s
  on h100, TORCHTITAN_COMPARE.md; 13.2 with torch 2.14.1 from 11/23, level
  with 13.0 on h100, CHANGES.md). needs nvidia driver >= 580: the a40 / a6000
  boxes the older configs target may not have it; drop `[tool.uv.sources]`
  in pyproject there. `uv sync` drops wandb; use `uv sync --extra wandb`.
- verified 11/19: mixture loader under the trainer (4×h100 ddp, 0.6B): a
  resume from step 30 matches the uninterrupted run's losses to 4 decimals
  through a schedule switch; `mix/*` reaches wandb. see DATA_MIXING.md.
- fixed 11/10: prefetcher one-batch skip on resume. the held batch is saved
  as `prefetcher_dp{c}.pt` and handed back first on resume.
- 11/19: the loader is threads in the trainer process by default; with
  `data.workers: N` it uses N spawn processes, which ignore SIGTERM (as the
  old torch workers did) and are killed by `MixtureLoader.close()` (atexit).
- fixed 11/19: `resume_dataloader: false` rebuilt the loader with the same
  seed at epoch 0, so the run replayed its own data from the start. it now
  reseeds with `seed + step`: a fresh order, which can still overlap what
  the run saw (a mesh-independent loader position is the real fix).
- **a vlm config needs `data.workers`** (`qwen3_vl_coco.json` sets 8): on
  threads the vlm trains 15-30% slower from gil contention
  (DATA_LOADING.md). it could default on for caption sources.
- fixed 12/28: rendering conversation (SFT) rows on threads stalled whole
  steps, 123k -> 154k tok/s with 4 workers at 0.6B on 2x h100 (SFT_H100.md).
  `data.workers: null` now means 4 processes for conversation sources.
- **the SIGTERM stop is checked every `checkpointing.stop_check_every`
  steps (default: the log points)**, so the worst case before the
  checkpoint starts is that many steps. each check is a host sync, which is
  why it is not every step by default. torchrun gives its
  workers a fixed grace period after forwarding the signal before it
  SIGKILLs them; a large `log_every` × step time, or a slow save, can exceed it.
- fixed: checkpoint done marker (per-rank `.done` markers; `latest()` skips a
  step any rank didn't finish).
- fixed 11/9: rank 0's rng used to land on every rank at resume. each dp rank
  now saves and restores its own stream. a rank the checkpoint has no rng
  file for (resume onto a larger mesh) keeps its seed-derived stream; tp/cp
  peers sharing a dp coordinate all write the same `rng_dp{c}.pt`, which
  wants a single designated writer once tp exists (same for the dataloader
  file).
- fixed 11/10: with tp on, only the tp=0 peer writes the per-dp files.
- fixed 11/10: a repeated SIGTERM within 5 s of the first counts as the same
  request (a group-wide signal plus torchrun's forwarded copy used to read as
  "kill now" and skip the checkpoint).
- **tp collective_matmul hangs at 4B under fsdp 2×tp2 (sp_dim seq).**
  reproduced twice, no error. guess: tp ring p2p and fsdp prefetch
  all_gathers enqueued in different orders across ranks. see TP_H100.md.
- **tp overlap ops are only tested in fp32 on cpu/gloo.** bf16 and real
  concurrency are only covered by the 11/12 gpu sweep (losses matched).
- fixed 12/04: tp replicas are re-synced at every checkpoint (`TP.resync`:
  params, buffers and adam state replicated over tp are overwritten with tp
  coordinate 0's, the copy the checkpoint keeps; drift is printed). between
  checkpoints they still stay equal only because peers compute identical
  grads from identical inputs.
- fixed 11/10: `tests/data_parallel.py`, `tests/grad_helper.py` and
  `tests/fsdp2.py` are in ci.
- **sharded checkpointing at scale**: exercised at 0.6B on 2 gpus with compile
  and activation checkpointing on (SIGTERM mid-run, resume, loss matches the
  uninterrupted run). not yet on a shared filesystem across nodes.
- fixed 12/04: meta init, activation checkpointing and the SIGTERM path
  are tested through the trainer on cpu (`tests/trainer.py`,
  `tests/sigterm.py`, both in ci). padded shards are covered by
  `tests/sharded_checkpoint.py`.
- **cp and pp have only ever run on cpu / gloo** (12/04). on a gpu the
  first things to check are bf16 through the ring's fp32 score matrix, the
  async ring hop over nccl, and pp's p2p pairs over nccl.
- **the benchmark numbers are boost-clock numbers.** throughput decays 2–3%
  over a run as the card power-caps (measured 7/30: `SwPowerCap` from step 0,
  clocks 1665 → 1590 MHz as it heats 70 → 79 °C). rounds 1–2 were 10–30 step
  runs, so any longer comparison against them reads as a regression that
  isn't one, and sequential A/B runs inherit each other's thermal state. see
  CHANGES.md 7/30 for the methodology fix; this also means some of the 8-gpu
  scaling gap in DDP.md is thermal, not comm.
- **experimental archs (EXPERIMENTAL_ARCHS.md)**: (fixed 12/04: `eval_ppl.py`
  reports the objective's nll bound for a masked-diffusion checkpoint.) the
  vlm's vision
  tower is in fsdp's root unit and uncompiled; vlm + tp is unsupported. new
  models were only tested multi-rank on gloo/cpu.
- fixed 7/27: norm weights were bf16 *parameters*, so AdamW's updates rounded
  to nothing and the gains never moved. see DEV_LOG — the CHANGES.md numbers
  were all measured with them frozen and want a re-run.

---

# part 1 — parallelism

## phase 0: distributed foundations — DONE (except the nccl sweep)

everything else stacks on this. smallest phase, highest leverage.

**0.1 implement `core/collective.py`.** ✅ all 7 ops green on gloo, in ci. the contracts and tests exist; make
them green. order of implementation: `all_reduce` → `broadcast` → `all_gather`
→ `reduce_scatter` (verify the fsdp identity test) → `all_to_all` →
`ring_send_recv` → `barrier`. gloo/cpu via `uv run tests/collective.py
--world-size 4`, then nccl via torchrun on a multi-gpu box. known traps are
already documented in the docstrings (coordinate vs global rank, gloo has no
`ReduceOp.AVG`, p2p deadlock without `batch_isend_irecv`).

**0.2 `core/mesh.py`.** ✅ built as `Mesh(spec)`, including `flatten()`.
`init_mesh({"pp": 1, "dp_replicate": 1, "dp_shard": 2,
"cp": 1, "tp": 2, "ep": 1})`-style constructor satisfying `MeshLike`.
decisions:
- **rank layout**: row-major with the *last* dim fastest-varying, and the
  convention that tp (then cp) are innermost so their groups land on
  NVLink/intra-node links. document the layout once, in mesh.py, with a
  worked 8-rank example.
- **group construction**: `dist.new_group` is itself a collective — all ranks
  must create every group in the same order, including groups they're not in.
  build all groups eagerly at init, cache by dim name.
- **flattening/submeshes**: data loading needs a single "which batch shard am
  i" coordinate = flattened (dp_replicate × dp_shard) index, with tp/cp/pp
  peers sharing it. provide `mesh.flatten(("dp_replicate", "dp_shard"))` or
  equivalent coords helper from day one — retrofitting this is painful.
- size-1 dims must be free (no groups, collectives become no-ops or asserts).

**0.3 trainer bootstrap.** ✅ including per-dim seed derivation (11/9): the
shared `config.seed` through init, then `seed + 1 + dp coordinate`, so tp/cp
peers share a stream and dp ranks don't; resume restores each dp rank's own
rng. torchrun entrypoint: read
`RANK/LOCAL_RANK/WORLD_SIZE` from env, `init_process_group` with an explicit
timeout, `destroy_process_group` on exit, single-gpu path unchanged when
`WORLD_SIZE` is absent. rank-0-only logging helper, per-dim seed derivation
(same seed across tp/cp for identical init, different seed per dp shard for
data), and route the dataloader's rank/world_size through mesh coords instead
of globals (the trainer TODO already notes this).

**exit criteria:** all `tests/collective.py` tests pass on gloo (4 ranks) and
nccl (2 gpus), including `test_subgroup_isolation` against the real mesh.
trainer still hits ~13k tps single-gpu.

## phase 1: data parallel (DDP) — DONE

simplest parallelism, and it exercises the whole stack (mesh, seeding, data
sharding, logging) with only one collective.

full work log + measurements in `notes/DDP.md`. 1.1 was skipped as a shipping
mode and folded into 1.2 (grad sync on a pcie-only box is the whole ballgame,
so overlap wasn't deferrable); the non-overlap path existed only as an
ablation and was removed before merge — **there is no `overlap` config knob**,
whatever DDP.md's prose says.

**1.1 `parallelism/data_parallel.py` v0 — correctness.** ✅ replicate the model
(broadcast params from dp-rank 0 after init so ranks agree even if RNG
drifts); after `loss.backward()`, `all_reduce(grad, mesh, "dp", "avg")` per
param (or one flattened buffer). loss logging averaged over dp for readable
curves.

**1.2 v1 — overlap.** ✅ bucketed gradient sync using
`register_post_accumulate_grad_hook` + `async_op=True`: fill ~25MB buckets in
reverse-parameter order, launch the all-reduce when a bucket fills, wait on
all works before `optimizer.step()`. this is where the async `(tensor, work)`
contract and the gloo-avg-after-wait caveat earn their keep.

**1.3 gradient accumulation + clipping.** ✅ accumulation is a
`DDP.requires_sync` flag the trainer drives: `False` for the first K−1
microbatches (the post-accumulate hooks return without touching bucket
counters, so nothing is launched over a partially accumulated grad), `True`
for the last, whose hooks launch the all-reduces over the fully accumulated
grads. `global_batch_size = micro_batch_size × dp × K` sets K in the trainer.

clipping lives in `core/grad_helper.py`, not on DDP: it is a per-step function
over params, not a lifecycle hook, and it has to serve DDP/FSDP/TP alike.
`clip_grad_norm(params, mesh, max_norm, shard_dims=())` — per-tensor norms via
`_foreach_norm`, stacked (‖concat‖_p = ‖(‖g₁‖_p,…)‖_p, so nothing gets
flattened into one buffer), then `_foreach_mul_` by a clamped coefficient.
`max_norm` is an `optimizer.max_norm` config knob; `null` means measure-only,
and the returned pre-clip norm goes in the log line either way.

⚠️ **`shard_dims` is the axes the grads are SHARDED over, and it is `()` for
pure DP** — post-sync DDP grads are replicas, so the local norm is already
global and reducing over `dp` would return √(dp) × the true norm and
over-clip by that factor. FSDP2 passes its shard axis here; that path works
and is tested, but nothing in the trainer uses it yet.

**exit criteria:** (a) parity: 2 ranks × bs=1 matches 1 rank × bs=2 loss
trajectory on identical data order (this forces the dataloader sharding to be
right); (b) scaling: tps table for 1/2/4 gpus in CHANGES.md; (c) profiler
trace showing grad all-reduce overlapped with backward.

**status:** (a) ✅ grad parity on gloo, all bucket shapes, tied embedding
exercised — **but** at the grad level, not the loss-trajectory level: the
committed test is synthetic and never touches the dataloader. **12/05:** the
dp sharding half of (a) is covered elsewhere, and the literal criterion can't
be met: the loader deals each epoch's block permutation round-robin by dp
rank (`SourceStream._my_blocks`), so 2 ranks x bs=1 and 1 rank x bs=2 read
different rows by design. what is tested instead: the dp ranks cover an epoch
exactly once and disjointly, and each step's global batch across ranks
matches the plan with no row twice (`tests/mixture_loader.py`); and the
trainer's ddp runs read through the real loader keyed by dp coordinate, with
every other layout on the same data ranks reproducing their loss curve
(`tests/trainer.py`).
(b) ✅ 1/2/4/8 A40 table in DDP.md — 73.5k global at 8 gpus, 69% eff.
(c) ✅ trace captured 7/30 (DDP.md): **65–83% of grad comm is hidden** behind
backward, GPU idle < 3 ms/step at every scale. exposed comm is 40/66/156 ms per
step at dp=2/4/8. at dp=2 that is 80% the tied-embedding tail, which is
structural — it is the last grad ready, so nothing is left to hide it behind.
at dp=8 the tail is only 47%: total comm (442 ms) exceeds the whole backward
window (~350 ms), so the rest cannot be scheduled away at any bucket size.
**this box is bandwidth-starved at 8 gpus, not badly bucketed** — which makes
phase 2's reduce-scatter (half the bytes of an all-reduce) the lever that
actually attacks it, ahead of any bucket tuning.

1.3 tests (all gloo/cpu): accumulation parity, N ranks × K microbatches ==
1 process × bs=(N·K), across all three bucket shapes, with a direct assert
that no collective is launched while `requires_sync` is `False`
(`tests/data_parallel.py`); clipping vs `torch.nn.utils.clip_grad_norm_` on a
real tied-embedding model, the sharded-norm path against a known split
vector, and a regression test that grads below the threshold are left
**bitwise** untouched (`tests/grad_helper.py`). both suites were
mutation-checked — disabling the suppression or reintroducing the clamp bug
makes them fail.

## phase 2: DTensor + FSDP2 — DONE except the comm stream and flat buffers

status: all of 2.1-2.5 landed; numbers in FSDP2_H100.md (measured before
11/10, so without meta init or activation checkpointing).

- 2.3 meta init: the fsdp path builds on `meta`, fsdp materializes this
  rank's shards, and `init_weights` fills them seeded per shard coordinate.
  shards are therefore NOT a slice of what a single process would init:
  statistically the same model, not bitwise. it requires the model's init to
  be elementwise and to set buffers too (`init_weights` contract). ddp keeps
  build → init → replicate.
- 2.4 activation checkpointing: `"activation_checkpointing": true` in the
  config; per block, non-reentrant. 0.6B / micro_bs 4 / seq 4096 on fsdp
  dp_shard=2: peak 28.19 → 8.60 GiB. throughput cost not measured (the box
  was shared during the run).
- uneven shards: padded in fsdp (`placement.padded_chunk`), not in `Shard`,
  which still asserts even division for dtensor's redistribute.
- comm stream / flat per-unit buffers: not built. a flat gather is one
  collective per unit instead of one per param, but nccl's output is
  rank-major, so each param needs a copy out of the flat buffer (and grads a
  copy in). whether that beats ~11 small collectives per block needs a
  profile on an idle box first. one deviation from
the 2.2 text below: units are not derived from `model.blocks` inside fsdp —
the caller passes them (`FSDP(model, mesh, units)`), and fsdp holds no
model-specific code. params are plain tensors with placements recorded
alongside, not DTensors. the dedicated comm stream is not done.

the centerpiece. FSDP2-style = per-parameter sharding over DTensors, not
flat-parameter FSDP1.

**2.1 `core/placement.py` + `core/dtensor.py`.** `Shard(dim)`, `Replicate()`,
`Partial(op)`; `DTensor` holding (local_tensor, mesh, placements) with
`from_local / to_local / full_tensor / redistribute`. **key design decision,
make it explicitly:** this is a *bookkeeping wrapper with explicit
redistribute*, NOT a `__torch_dispatch__` tensor subclass with sharding
propagation for every aten op. pytorch's DTensor does full op dispatch; that's
a compiler-sized project and none of fsdp2/tp/cp/checkpointing here needs it —
they all know exactly which collective they want. redistribute table to
implement and test:

| from → to | collective |
|-----------|-----------|
| Shard(d) → Replicate | all_gather(gather_dim=d) |
| Replicate → Shard(d) | local slice (no comm) |
| Partial → Replicate | all_reduce |
| Partial → Shard(d) | reduce_scatter(scatter_dim=d) |
| Shard(i) → Shard(j) | all_to_all |

test each against `full_tensor()` ground truth on gloo; uneven-shard padding
is out of scope for v0 (assert divisibility loudly, same policy as the
collectives).

**2.2 `parallelism/fsdp2.py`.** per-unit sharding where a unit = one
transformer block, plus one unit for (token_emb + lm_head + final norm) —
**the tied embedding forces embed and head into the same unit** (one weight,
two modules; sharding them in different units double-gathers and corrupts the
grad flow). mechanics per unit:
- params stored as `Shard(0)` DTensors (fp32 sharded "master" copy);
- pre-forward: async all-gather the unit's params (bf16 cast on the way — this
  replaces autocast for params; keep autocast for activations initially),
  prefetch the *next* unit's gather while the current one computes;
- post-forward: free unsharded params;
- pre-backward: re-gather; post-backward: reduce-scatter grads ("avg") into
  fp32 sharded grads, free unsharded;
- optimizer states built on the sharded fp32 params — adam states shard for
  free, which is the actual memory win.
- comm on a dedicated CUDA stream; wait-events at use sites.

**2.3 meta init.** trainer's `build → parallelize → init` order was designed
for this: build on `meta` device, shard, `to_empty(device)`, then
`init_weights`. v0 pragmatism: at ≤1B params, init full weights on each rank
with a fixed seed and slice locally — bit-identical across ranks, trivially
correct. proper shard-local RNG init is a later nicety; note it and move on.

**2.4 composition checks.** per-block `torch.compile` must keep working
(hooks sit outside the compiled region — this is exactly why per-block
granularity was chosen in change #2). activation checkpointing per block
(`checkpoint(block, ...)`) lands here too: it's the knob that buys microbatch
headroom, and CHANGES.md round 2 already identified bs=4 as +11% tps when
memory allows.

**2.5 HSDP.** once dp splits into (dp_replicate, dp_shard): reduce-scatter
along dp_shard, then all_reduce the sharded grads along dp_replicate. cheap to
add once both dims exist in the mesh; mostly a config/validation exercise.

**exit criteria:** (a) parity vs DDP on 2 ranks (fp32 tiny model: near-exact;
bf16 0.6B: matching trajectory); (b) memory: params+grads+adam states per gpu
shrink ~linearly in dp_shard (measure: 0.6B adam fp32 states ≈ 4.5GB → ~2.3GB
at shard=2); (c) tps within ~10% of DDP at 0.6B/2 gpus (FSDP overhead is real
at small scale — record it honestly); (d) compile + activation checkpointing
both composing, ablated in CHANGES.md.

## phase 3: distributed checkpointing — DONE (11/9)

status against the list below:
- sharded save ✅ — one file per shard (not per rank: hsdp replicas don't
  write), `*_shards.json` records the shard count and which tensors are split
  along which dim. crash consistency is per-rank `.done{rank}of{world}`
  markers rather than barrier + one marker, because the async writer thread
  can't run a collective.
- resharding load ✅ — went straight to the "v1": files are mmapped and each
  rank reads only its byte range. any saved shard count (including the
  unsharded `model.pt` format, old checkpoints included) loads onto any
  current layout.
- full state ✅ — optimizer state reshards with its param (state shaped like
  the param is sharded, the rest replicated); rng is per dp rank.
- async save ✅ — on by default. the snapshot is a plain cpu copy, not pinned
  memory; pin it if the snapshot stall ever shows up in step time. one save
  in flight at a time.
- `export_full` / relationship to `torch.distributed.checkpoint`: not done.
  own format; loading a sharded checkpoint at dp_shard=1 already yields plain
  state dicts, so the export is a thin wrapper when it's wanted.
- golden test: `tests/sharded_checkpoint.py` — train, checkpoint, resume on
  a different layout; state bitwise after load, same final model after the
  remaining steps. synthetic data, so it does not cover dataloader resume
  across a mesh change (unsupported: needs `resume_dataloader: false`).

do this immediately after fsdp2, before TP — resumable multi-gpu runs are the
prerequisite for every long experiment that follows, and the current
checkpointer doesn't survive contact with sharded state.

- **fix the existing bugs first** (`os.mkdir` is called on the file path, so
  `torch.save` targets a directory; no load path exists).
- **sharded save:** each rank writes its local shards + a metadata file
  (param name → global shape, placements, mesh dims). one file per rank per
  step directory; `barrier` to fence completion, rank 0 writes a `done`
  marker last (crash-consistent).
- **resharding load:** load a checkpoint saved at dp_shard=N onto dp_shard=M.
  v0: rank 0 reassembles full tensors and each rank slices what it needs
  (fine at ≤1B); v1: index-based reads of only the needed byte ranges.
- **full state:** model, optimizer (states reshard exactly like their
  params), scheduler (`last_epoch` — the known TODO in `_build_scheduler`),
  dataloader state per dp rank (StatefulDataLoader already provides
  `state_dict`), RNG states (cpu + cuda, per rank), step counter, config
  snapshot for provenance.
- **async save** (dump to pinned cpu, write in a background thread) once the
  sync path is trusted.
- decide and document the relationship to `torch.distributed.checkpoint`:
  same on-disk philosophy, own implementation (consistent with principle 1),
  but keep an `export_hf`/`export_full` path that produces a plain
  consolidated `state_dict` for interop.

**exit criteria:** the golden resumption test — train 20 steps, kill, resume
at step 10 on a *different* dp_shard, and the loss from steps 11–20 matches
the uninterrupted run exactly (fp32) / to bf16 noise. this test then runs for
every parallelism added later.

## phase 4: tensor parallel (+ sequence parallel)

first parallelism that puts collectives *inside* the model's forward/backward.

**4.1 autograd-aware collectives.** the collective.py docstring already
reserves this: same signatures, internals swapped to
`torch.distributed._functional_collectives` (compile-friendly) or minimal
`autograd.Function` pairs. the four needed:

| fwd | bwd |
|-----|-----|
| identity | all_reduce (colwise input) |
| all_reduce | identity (rowwise output) |
| all_gather(seq) | reduce_scatter(seq) (SP enter) |
| reduce_scatter(seq) | all_gather(seq) (SP exit) |

these must trace under per-block `torch.compile` — this is the phase that
proves the compile strategy survives distribution.

**4.2 the qwen3 plan.** in `parallelism/tensor_parallel.py` + a per-model
plan (see part 2):
- attention: q/k/v colwise sharded *by head* (q_norm/k_norm are per-head
  RMSNorms so they shard along for free), o_proj rowwise. constraint to
  assert: `num_kv_heads % tp == 0` — qwen3-0.6B has 8 kv heads, so tp ≤ 8
  before kv replication is needed (don't build kv replication until a config
  hits it).
- mlp: gate/up colwise, down rowwise. `ffn_dim = 2730` is not divisible by
  hardware-friendly tp degrees — round it up to a multiple of 64/tp at model
  construction when tp > 1 (config knob, matches what real qwen checkpoints
  do with intermediate sizes).
- embedding + lm_head: vocab-parallel (`Shard(0)` on the vocab dim,
  151936 = 1187·2⁷ so tp up to 128 divides). tied weight means one shard
  serves both.
- **loss parallel:** with a vocab-sharded head, cross-entropy needs the global
  logsumexp: local max → all_reduce(max) → local sum of exp → all_reduce(sum),
  and the target logit gathered from whichever rank owns it. this must be
  designed *together with* the chunked fused-linear-CE (item P-1) — the
  chunked structure already isolates the softmax math, so add the two
  all_reduces inside the per-chunk fp32 region. getting these to compose is
  the difference between TP saving lm_head memory or wasting it.

**4.3 sequence parallel.** norms and residual adds operate on replicated
activations under plain TP; SP shards them along seq between the attention/mlp
regions (all_gather on entry to attention/mlp, reduce_scatter on exit —
exactly the fwd/bwd pairs above). worth doing immediately after TP works: it's
a pure activation-memory win at zero extra comm volume.

**status (2026-11-10): landed.**
- `parallelism/tensor_parallel.py`: `TP(mesh, column, row, regions, shared,
  embeddings, heads, vocab, seq_local, sequence_parallel=...)`. the
  collectives are plain `autograd.Function` pairs behind
  `torch.compiler.disable`, not functional collectives: a compiled block
  splits into graphs around them. so exit criterion (d) is NOT met as
  written; each block is several graphs.
- `Qwen3.tp_plan(tp_size, vocab_parallel)` is the plan: q/k/v + gate/up
  column, o + down row, gqa and ffn the regions, q_norm/k_norm shared, the
  block norms `seq_local`. head counts in the attention reshapes are read off
  the tensor. default `ffn_dim` is already a multiple of 256, so no rounding
  knob was needed.
- **vocab parallel** (config `tp.vocab_parallel`, default on): the tied
  embedding / lm_head weight is `Shard(0)` over tp. lookup is masked per rank
  and summed. the loss is `fused_linear_cross_entropy(vocab_axis=...)`: per
  chunk, all_reduce(max) then all_reduce(sum) of per-row scalars, and one
  all_reduce of grad_hidden at the end. full logits are never built; calling
  `lm_head` as a module still returns them (all_gather), for eval.
- **sequence parallel** (config `tp.sequence_parallel`, default on):
  activations between regions are sharded along seq; region entry is
  all_gather / reduce_scatter, exit is reduce_scatter / all_gather. the block
  norms then get partial grads and are all_reduced with the shared params.
  needs `seq_len % tp == 0`.
- **fsdp x tp**: tp cuts first, fsdp shards what tp left on the rank
  (`mesh: {"dp_shard": 2, "tp": 2}`, `parallelism: "fsdp"`,
  `configs/qwen3_dense_climbmix_tp_h100.json`). grads: fsdp's reduce-scatter,
  then `tp.sync()`. `clip_grad_norm(shard_dims_of=...)` sums each grad over
  exactly the axes it is sharded on.
- **init**: with tp on, the model is always built on meta. tp rewrites
  shapes, fsdp (or `core.meta.materialize`) allocates this rank's shards,
  init is seeded per (dp_shard, tp) cell, then `fsdp.finish_init()` and
  `tp.finish_init(model)` broadcast what is replicated. no rank holds the
  full weights.
- **checkpointing**: `ShardLayout` is a grid of shard axes with per-param
  `splits`; load copies box overlaps, so tp x fsdp checkpoints reshard to any
  other grid or to unsharded. old single-axis metadata still loads.
- verified on cpu (gloo, `tests/tensor_parallel.py`): equivalence with one
  process holding the full model for ddp and fsdp (incl. padded shards) x
  tp, with and without vocab / sequence parallel: logits, grads, activation
  checkpointing, 3 clipped adamw steps with accumulation, checkpoint round
  trip, and meta init (replicas agree, shards differ, the assembled model
  matches a full one). `tests/sharded_checkpoint.py` crosses 8 tp layouts.
- verified on gpu (compile + bf16, tiny model): every combination trains;
  fsdp=2 x tp=2 with activation checkpointing gives the identical loss to
  without; SIGTERM -> checkpoint -> resume ends on the same loss as an
  uninterrupted run.
- measured 11/12 on idle 4×H100 NVL (TP_H100.md): fsdp4 beats every tp
  layout at 0.6B and 4B; best tp layout (fsdp 2×tp2, sp_dim batch) is −12%
  at 0.6B, −7% at 4B. tp 4 crosses the pcie hop between nvlink pairs (−58%).
- **sp_dim** (config `tp.sp_dim`, "seq" default | "batch"): shard sp along
  the batch dim so gathers/scatters need no layout copies. +6-7% across
  layouts; needs micro_batch % tp == 0.
- **comm overlap** (config `tp.overlap`, "none" default | "backward" |
  "collective_matmul", `parallelism/tp_overlap.py`): fused column (gather +
  matmuls) and row (matmul + scatter) autograd ops; backward overlaps dX's
  reduce_scatter with dW, collective_matmul rings every collective against
  chunked matmuls. measured −1-5% and +~5 GiB on nvlink; off by default.
  collective_matmul hangs at 4B fsdp×tp (see correctness debt).
- not built: hsdp x tp is untested (should follow from fsdp x tp);
  tp-replicated params are never re-synced (see correctness debt).

**exit criteria:** (a) tp=2 forward logits match single-gpu to fp32 tolerance
on a tiny model, loss trajectory matches at 0.6B bf16; (b) fsdp2(dp_shard) ×
tp 2d run trains correctly (first real 2d mesh test); (c) memory: lm_head +
activation savings measured with/without SP; (d) per-block compile still
capturing one graph.

## phase 5: context parallel (ring attention)

the numerically hairiest phase; budget time for the softmax accounting, not
the comms.

- **sharding:** zigzag/load-balanced layout for causal attention — with cp=g,
  rank i owns seq chunks (i, 2g−1−i) so every rank does equal work despite
  causality. `seq_len % (2·cp) == 0` asserted. rope must use *global*
  position_ids for the local chunks (the cacheable-arange fast path needs a
  per-cp-rank variant).
- **ring attention:** K/V shards circulate via `ring_send_recv` (this is why
  it exists); each step computes partial attention and merges via online
  softmax (running max + rescaled accumulator + lse). problem: `F.sdpa`
  doesn't expose lse — options, in preference order: (1) call
  `torch.ops.aten._scaled_dot_product_flash_attention` directly (returns
  lse), (2) flex_attention with lse output, (3) hand-written blockwise
  attention for the tiny-model correctness path. backward does the reverse
  ring pass. overlap the next send/recv with the current chunk's compute
  (async_op — second place the handle contract pays off).
- **plumbing:** all cp ranks of a dp group consume the *same* batch, each
  keeping its seq shards (mesh-coord dataloader from 0.2 does this); labels
  shard identically; loss is summed over local tokens then
  all_reduced("sum") over cp with the token count.

**status (2026-12-04): landed, cpu only.**
- `parallelism/context_parallel.py`: `CP(mesh, attention, positions, causal,
  windows, doc_eos, layout)`. the model's `scaled_self_attention` is replaced
  by the ring; K/V circulate with `ring_send_recv` (async, the next hop
  flies while the current block computes), partial outputs merge by their
  lse, backward turns the ring the other way.
- **kernel**: option (3) of the list above, hand-written blockwise attention
  with fp32 scores, for every model size. flash returns the lse as a
  non-differentiable output, so using it needs a hand-written backward; not
  built. this stores an (S_local x S_local) score matrix per head per ring
  step, so a long-context run needs activation checkpointing and will be
  slow.
- **layouts**: zigzag for causal (default), contiguous for bidirectional
  (the masked diffusion objective), `cp.layout` in the config.
- **loss / grads**: cp ranks are data parallel over tokens. grads sync over
  the `dp_cp` mesh axis, each rank's loss is scaled so the average over that
  axis is the full-batch mean, fsdp's replicate axis is `dp_replicate_cp`.
- **sliding windows** (olmo3) and **document masking** (`doc_mask: true`)
  are applied by the ring on global positions; documents are found on the
  full row, which every cp rank reads.
- **models**: qwen3, llama3, looped qwen3, olmo3. kimi can't (kda is a recurrence
  along the sequence, not attention over a set a ring can visit in any
  order); the vlm doesn't yet (a rank holding part of a row can't tell
  which image features its placeholders take).
- verified on cpu (gloo, `tests/context_parallel.py`): hidden states, loss,
  grads, activation checkpointing and 3 clipped adamw steps against one
  process, for ddp and fsdp (incl. padded shards) x cp 2 and 4, bidirectional,
  x tp with vocab / sequence parallel, and the three models; through the
  trainer in `tests/trainer.py`.
- exit criteria: (a) ✅ on cpu. (c) ✅ on cpu, engine and trainer level.
  (b) **open**: needs gpus. `configs/qwen3_dense_climbmix_cp_h100.json` is
  the run to try (fsdp 2 x cp 2, seq 16384, activation checkpointing on); it
  has never been launched.
- cp with pp ✅ on cpu, through the trainer (pp x ddp / fsdp x cp x tp).
- not built: cp with ep (no moe model has a cp plan).

**exit criteria:** (a) cp=2 matches single-gpu loss on identical data (fp32
tiny model near-exact — this is the test that catches lse bugs); (b)
demonstrated long-context run: seq_len ≥ 16k at 0.6B on 2×A40 that OOMs
without cp; (c) composes with fsdp2 (dp_shard × cp).

## phase 6: MoE + expert parallel

gated on the qwen3-moe model existing (part 2, M4). ep is a *model-specific*
parallelism — build it against the moe arch, not in the abstract.

- **single-gpu moe first:** router (softmax top-k, k=2-ish), N expert SwiGLUs,
  dropless (no capacity factor) v0 with a grouped-GEMM path (torch ≥2.10 has
  `torch._grouped_mm`; fall back to a bmm/loop for correctness), load-balance
  aux loss + router z-loss, logging of per-expert token counts (dead-expert
  detection). validate loss goes down before any distribution.
- **ep:** experts sharded across the "ep" mesh dim; token dispatch =
  `all_to_all` with **uneven splits** — this is the anticipated extension to
  `collective.all_to_all(input_splits/output_splits)`, added now that its
  consumer exists (the docstring's rule). combine on the way back reverses
  the permutation. non-expert params (attention, norms, embeddings) stay on
  the dense path (fsdp over dp), expert params get fsdp over the (dp/ep)
  complement — this param-group split is the fiddly part of composing ep with
  fsdp2, design it on paper first.
- overlap dispatch/combine with shared-expert or attention compute later;
  correctness first.

**exit criteria:** (a) ep=2 matches single-gpu moe loss on identical data;
(b) aux losses logged and balanced (no expert <5% of uniform share after
warmup); (c) fsdp2 × ep composes; (d) scaling table dense-equivalent vs moe
tps.

## phase 7: pipeline parallel

deliberately last: highest scheduling complexity, least value on single-node
gpu counts where fsdp2×tp already fits everything this repo trains. build it
for completeness of the composition story (and because the repo's point is to
build these things).

- **stage split:** `model.blocks` is already the unit; stage 0 takes embed +
  blocks[:k], last stage takes blocks[k:] + norm + head. tied embeddings
  across stages: either untie for pp (llama3 path makes this natural) or
  all_reduce the shared grad between first/last stage — decide per model
  plan.
- **p2p activations:** send/recv between stage neighbors (generalize
  `ring_send_recv` to directed `send_recv(dst/src)`); fixed (shape, dtype)
  protocol per microbatch, asserted at init.
- **schedules:** GPipe fill-drain v0 (simple, correct, memory-hungry) →
  1F1B v1 (the real one) → interleaved/virtual stages only if multi-node ever
  happens. microbatch count = config, must divide global batch.
- loss/metrics live on the last stage; broadcast scalars to rank 0 for
  logging.

**status (2026-12-04): landed, cpu only.**
- `parallelism/pipeline_parallel.py`: `PP(mesh, model, blocks, first, last,
  hidden_dim, costs, schedule)`. what a stage doesn't hold becomes an
  `nn.Identity` in place, so a stage's state_dict is a subset of the full
  model's. gpipe and 1f1b (`pp.schedule`, default 1f1b); the microbatches
  are the step's accumulation microbatches.
- **tied embedding / head**: kept on both end stages, the two half grads
  swapped and added in `pp.sync()`; counted once in the global grad norm.
- **p2p**: `collective.send_recv`, one batched send + recv per exchange (two
  blocking calls would deadlock in 1f1b's steady state).
- **stage cut**: even by block count, or by cost when the plan gives
  `costs` (the looped model: its core is one block that runs several times).
- **models**: qwen3, llama3, olmo3 (untied), looped, vlm (vision tower and
  projector on stage 0). kimi doesn't yet: with attn_res a block reads every earlier
  block group's output, so a stage boundary would carry a list of
  activations.
- **checkpoints**: one set of files per stage (`pp{stage}_`). a stage's
  state_dict is a subset of the full model's, so a checkpoint loads onto
  any stage count or none; optimizer state is matched by param name.
- **with fsdp**: `FSDP.prepare_backward()` before every backward (the root
  unit, resharded by the previous backward, is gathered again). **with tp /
  cp**: each stage builds its own tp / cp over the modules it holds, and the
  wire carries the residual stream as they shard it.
- **eval**: `PP.evaluate`, forward only.
- verified on cpu (gloo, `tests/pipeline_parallel.py`): stage contents,
  loss and grads of one step, activation checkpointing, 3 clipped adamw
  steps and meta init against one process, for both schedules, pp 2 / 3 / 4,
  fewer microbatches than stages, x ddp, with document masking, and the
  models; through the trainer in `tests/trainer.py`, where pp x ddp / fsdp
  x tp x cp layouts (up to 16 ranks) resume a ddp checkpoint and must log
  its loss curve, and a pp checkpoint resumes onto ddp.
- exit criteria: pp=2 gpipe + 1f1b matching one process ✅ on cpu; pp x dp
  ✅ on cpu. the bubble is **open**: `tests/pipeline_parallel.py --bubble`
  prints measured vs theory on cpu, but no number is recorded and none
  exists for a gpu. `configs/qwen3_dense_climbmix_pp_h100.json` is the run.
- not built: pp with ep (kimi has no pp plan), any objective but AR,
  interleaved / virtual stages. pp x tp / cp / fsdp have no engine-level
  (grad by grad) test, only the trainer's loss-curve one.

**exit criteria:** pp=2 (GPipe then 1F1B) matches single-gpu loss;
bubble-fraction measured and matching theory ((p−1)/(m+p−1)); pp × dp
composes.

## phase 8: full composition + config schema

**status (2026-12-04): partly done.**
- the config keeps `mesh` + `parallelism` rather than one `"parallelism"`
  block, and the trainer applies the engines in the fixed order pp -> tp ->
  cp -> ep -> fsdp / ddp -> compile (`Trainer._build_model`).
- `config.validate` holds the divisibility and composition rules. what it
  still refuses: cp or pp with ep (kimi, the one moe model, has neither
  plan), and pp with a non-AR objective. everything else composes: ddp /
  fsdp x tp x cp x pp, and ddp / fsdp x tp x ep.
- **golden 3d test** ✅ on cpu, at both levels: `tests/context_parallel.py`
  (engines) and `tests/trainer.py` (the real entrypoint: fsdp dp_shard=2 x
  cp=2 x tp=2 on 8 gloo ranks resumes a 2-rank ddp checkpoint and logs its
  loss curve, with activation checkpointing and with document masking).
  not run on 8 gpus.
- the full 4d mesh, pp=2 x fsdp dp_shard=2 x cp=2 x tp=2 with document
  masking on 16 gloo ranks, passes the same trainer test.
- open: the compositions the validator refuses, and any of this on gpus.

mostly integration and validation once phases 0–7 exist:

- config gains a `"parallelism"` block:
  `{"dp_replicate": 1, "dp_shard": 4, "tp": 2, "cp": 1, "ep": 1, "pp": 1}`;
  trainer's `_parallelize` becomes a single call:
  `parallelize(model, mesh, plan, cfg)` applying, in order: pp split → tp/sp
  shard → cp wrap → moe/ep → fsdp2 → compile → activation checkpointing.
  (order matters and is a doc-worthy invariant: fsdp wraps last so it shards
  whatever the others left local.)
- a `validate(cfg, model_cfg, world_size)` pass that turns every divisibility
  and sizing rule accumulated above (heads % tp, kv_heads % tp, seq % 2cp,
  vocab % tp, product of dims == world_size, global_batch = micro × accum ×
  dp) into loud errors at startup instead of NCCL hangs at step 0.
- golden 3d test: dp_shard=2 × tp=2 × cp=2 on 8 gpus (or gloo/cpu tiny model)
  reproducing the 1-gpu curve. this test is the repo's crown jewel; wire it
  first, then debug until green.

---

# part 2 — model architectures

runs as a parallel track; each item unblocks or exercises a parallelism phase.

**M1 — model contract (before llama3).** small ABC or protocol, enforced by
`models/builder.py`:
- `init_weights()` (residual-scaled, as qwen3 does now);
- `blocks: nn.ModuleList` — the compile/FSDP/AC/PP unit (principle 4);
- `forward(input_ids, attention_mask=None, return_final_hidden=False)` —
  the final-hidden path is what the fused-CE objective consumes, and it keeps
  `lm_head` intact for eval/generation;
- a config dataclass per model (json still the surface format);
- `parallel_plan()` or a registry entry in `torchure/parallelism/plans/`
  mapping module names → tp styles (colwise/rowwise/vocab), fsdp units, pp
  cut points, moe modules. plans live *next to the parallelism code*, keyed
  by model name — models stay parallelism-agnostic, plans stay model-aware.

**M2 — llama3.** landed 12/04 (`models/llama3/llama3.py`): self-contained,
tp / cp / pp plans, doc mask, `tie_embeddings` for the 3.2 shapes. the
trainer and the engines needed no change for it. cpu-tested only. original
plan: structurally qwen3 minus qk-norm, plus
untied embeddings and different ffn sizing/rope base. its real job is proving
M1 isn't qwen-shaped: no code in trainer/parallelism may mention a concrete
model class. cheap once M1 exists.

**M3 — HF checkpoint import.** state-dict key mapping for qwen3/llama3 →
load real pretrained weights. two payoffs: (a) the strongest correctness test
available — logits vs `transformers` on the same inputs to bf16 tolerance,
catching rope/norm/gqa bugs that random-init training hides; (b) unlocks
finetuning/SFT as a supported workflow, which is what makes the repo useful
beyond pretraining toys. inverse direction (`export_hf`) comes with phase 3's
consolidated export.

**M4 — qwen3-moe.** dense qwen3 + router/experts per phase 6. keep the dense
block class shared; only the mlp swaps.

**M5 — generation + eval.** needed by M3 verification, DLLM sampling, and
any real finetune: KV cache in the attention module (the padded/mask path
already exists), greedy/top-p sampler, a small eval loop (held-out val loss
per N steps, rank-0 only at first, dp-sharded later). deliberately minimal —
no serving ambitions. **12/04:** the eval loop landed (`eval.every /
batches / source`, dp-sharded from the start, every layout but pp). the KV
cache and a sampler beyond `inference/chat.py` have not.

**M6 — masked-diffusion LM (DLLM).** **landed on `claude/experimental-arch`
(11/19)**: `causal` flag, `objectives/masked_diffusion.py`, weighted fused
loss, llada sampler. see EXPERIMENTAL_ARCHS.md. diffusion eval, 12/04: the
objective's nll bound on held-out data, in training (`eval`) and in
`inference/eval_ppl.py`; one noise level per row per pass, so it is a noisy
estimate, not an average over t. original plan: the objective abstraction in
`torchure/objectives/` was built for this moment:
- model: needs bidirectional attention — `is_causal=False` path through sdpa
  (the mask plumbing exists; add a `causal: bool` to the model config);
- objective: sample masking ratio t per sequence, mask tokens, CE on masked
  positions only, loss reweighted by 1/t (LLaDA-style). lands as
  `objectives/masked_diffusion.py` behind the existing builder — trainer
  unchanged, which is the test of the abstraction;
- dataloader: same packing machinery, no label shifting; masking happens in
  the objective (gpu-side) so the loader stays objective-agnostic;
- sampling: iterative unmasking loop (uses M5's machinery);
- parallelism note: everything except cp works unchanged; cp's causal zigzag
  balancing becomes plain contiguous sharding for bidirectional attention.

**M8 — looped transformer.** landed on `claude/experimental-arch` (11/19):
prelude / shared core x num_loops / coda, core = one fsdp unit + one compile
graph. passes the full tp suite. no random-depth training yet.

**M9 — vlm (qwen3 + siglip).** landed on `claude/experimental-arch` (11/19):
llava-style projector with pixel shuffle, image-caption rows from the main
loader (`image_field` in `data.source`, uint8 pixels). no tp, no pretrained weights, no packing. see
EXPERIMENTAL_ARCHS.md open problems.

**M7 — continuous-diffusion LM (stretch/research).** embedding-space
diffusion. keep as an explicit maybe: it stresses the objective abstraction
(loss in embedding space, model predicts noise/x0) but has no parallelism
implications beyond M6. don't design for it until M6 works.

---

# part 3 — trainer hardening (parallel track)

**T1 — real `train()` loop.** replace `train_n_step_test`: configured
total_steps, grad accumulation (interacts with 1.3), grad clipping, wsd
scheduler already there, rank-0 structured logging (jsonl file + stdout;
wandb strictly optional), tps + **MFU** (flops model for dense + moe — the
DEV_LOG "mfu so low :(" deserves a real number), grad-norm/param-norm/lr
logged every step, loss-spike flagging.

**T2 — resumption end-to-end.** wire phase 3's checkpointer into the loop
(save every N steps, `--resume` path), including scheduler `last_epoch`,
dataloader state, RNG. the golden test from phase 3 runs in CI-mode (gloo,
tiny model) forever after.

**T3 — launch + ops hygiene.** `scripts/` gets torchrun launchers
(single-node first, rendezvous-based multi-node later), NCCL env defaults,
process-group timeout + `TORCH_NCCL_TRACE_BUFFER` notes for debugging hangs,
graceful SIGTERM checkpoint-and-exit (preemptible-friendly).

**T4 — config validation.** phase 8's validate pass, plus schema defaults so
configs stay short. keep json.

---

# part 4 — performance backlog (ongoing, CHANGES.md-driven)

- **P-1: re-land chunked fused-linear-CE.** the round-2 CHANGES.md entry
  documents the design and results (+3.5% tps, −20% peak mem) and the test
  exists, but the implementation isn't in the tree. re-land behind
  `fused_linear_ce: true`, then keep it in mind through phase 4 (loss
  parallel must compose with the chunked path).
- **P-2: document-masked attention.** packing currently lets tokens attend
  across document boundaries (mask removed in the Jun-18 devlog for speed).
  fix with flex_attention block-causal-with-doc-ids or varlen flash — also
  the natural vehicle for cp's lse needs (phase 5) and DLLM masking (M6).
  measure quality effect at 0.6B before making it default.
- **P-3: comm/compute overlap audits.** after each parallelism phase, a
  profiler trace goes in CHANGES.md with exposed-comm %. targets: DDP <5%
  exposed, fsdp2 prefetch hiding all-gathers, ep dispatch overlapped.
- **P-4: fp8 (torchao) — stretch.** optional dep, per-block compile
  composes; only after bf16 distributed is boring.
- **P-5: benchmark suite.** `scripts/bench.sh` producing the README table:
  {1,2,4,8}×{A40,H100} × {ddp, fsdp2, +tp, +cp} at fixed global batch.
  fills the empty H100 row while it's at it.

---

# sequencing

```
phase 0 (foundations)
  ├─► phase 1 (DDP) ─► phase 2 (FSDP2) ─► phase 3 (dist ckpt) ─► phase 4 (TP/SP) ─► phase 5 (CP)
  │                                                                    │
  │        M1 (contract) ─► M2 (llama3) ─► M3 (HF import) ─► M5 (gen/eval)
  │                                            M4 (qwen3-moe) ─► phase 6 (EP)
  │                                                                    │
  │        T1 (train loop) ─► T2 (resume)                    M6 (DLLM)─┘
  │
  └─────────────────────────────► phase 7 (PP) ─► phase 8 (composition)
```

rough waves, each ending in a CHANGES.md entry with parity + scaling numbers:

1. **wave 1:** phase 0 + T1 + M1 — collectives green, mesh, real train loop.
2. **wave 2:** phase 1 + phase 2 — DDP then FSDP2; first multi-gpu numbers.
3. **wave 3:** phase 3 + T2 + M2 + M3 — durable runs, second architecture,
   HF-verified correctness.
4. **wave 4:** phase 4 + P-1 + P-2 — TP/SP with loss parallel over fused CE.
5. **wave 5:** phase 5 + M5 — CP + long context; generation/eval.
6. **wave 6:** M4 + phase 6 — MoE + EP.
7. **wave 7:** M6 — DLLM training through the same trainer.
8. **wave 8:** phase 7 + phase 8 — PP and the full n-d composition test.

hardware reality: waves 1–4 are testable on gloo/cpu + 2 gpus; waves 5–6 want
4–8 gpus for meaningful numbers (correctness still fine on 2/gloo); wave 8's
8-gpu golden test can run tiny-model-on-cpu until hardware shows up.

# non-goals

- inference serving / deployment (generation exists only for eval + sampling);
- RL post-training (SFT via M3 is in scope; PPO/GRPO machinery is not, until
  the pretraining stack is done);
- framework generality: no plugin systems, no yaml DSLs, no HF Trainer
  compat — json config + registries only;
- uneven-shard padding, elastic world sizes, fault-tolerant collectives —
  assert loudly and keep moving;
- non-NVIDIA backends (gloo is for tests, not training).
