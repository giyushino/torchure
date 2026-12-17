# Optimization Changes

Tracking throughput optimizations to the training stack. Metric: **TPS**
(tokens/sec) reported by `uv run -m torchure.train.train --config <config>
--steps N` (steady-state, i.e. ignoring step 0 warmup). Rounds 1 and 2 ran it as
`uv run torchure/train/trainer.py`; that `__main__` was removed 7/27 (DEV_LOG.md). Config: `configs/qwen3_dense_climbmix.json`
(qwen3 0.6B dense, seq_len=4096, batch_size=2 => 8192 tok/step). GPU: A40.

Focus: single-GPU throughput now, but **prefer changes that also carry over to
distributed** (per-block compile, kernel-level wins, RoPE/norm fixes) over
single-GPU-only tricks.

## Results

| config | steady TPS | vs baseline |
|--------|-----------|-------------|
| baseline (eager) | ~8650 | — |
| **+ per-block compile (default)** | **~12720** | **+47%** |
| + `compile_mode=max-autotune-no-cudagraphs` | ~12940 | +50% |

Loss trajectory is unchanged (12.16 -> 9.22 over 10 steps, matches the eager
baseline's 12.20 -> 9.25), so the speedup is free of numerical regressions.

Baseline was ~0.95 s/step, ~28.0% [causal MFU](../README.md#performance).
Post-compile ~0.64 s/step, ~41.2% (4.854 GFLOP/token, A40 at 149.7 TFLOP/s).

Notable pre-existing issues spotted:
- RMSNorm dtype mismatch warning (bf16 input vs fp32 weight -> no fused kernel).
- `torch.compile` commented out in trainer.
- RoPE cos/sin recomputed in fp32 every forward though identical each step.
- No TF32 / matmul precision configured.

---

## Changes

### 1. TF32 + matmul precision (neutral, kept)
`torch.backends.cuda.matmul.allow_tf32`, cudnn tf32, `set_float32_matmul_precision("high")`.
No measurable change (~8650) because bf16 autocast already handles the big
matmuls; kept as good practice / helps the fp32 leftovers.

### 2. Per-block `torch.compile` (~8650 -> ~12750, +47%)
Re-enabled compile as `_compile()`, compiling each `Qwen3TransformerBlock`
individually instead of the whole model. Same granularity FSDP2 uses: one graph
captured and reused across all identical blocks (fast warmup), composes with
per-block FSDP/activation-checkpointing later. Gated by `config["compile"]`
(default on). Step-0 pays a one-time compile cost.

### 3. RoPE cos/sin caching (measured +0.26%, ~noise)
`Qwen3RotaryEmbedding.forward` now caches cos/sin per `(seq_len, device)` for
the packed/no-mask training path (position_ids == arange(seq_len), identical
every step). Padded/eval path (mask present) still recomputes. Loss unchanged.

Ablated properly (30 steady steps, 2 replicates each, cache on vs. forced
recompute):

| mode | mean TPS (2 runs) | mean step |
|------|-------------------|-----------|
| cache on  | ~12711 | 644.5 ms |
| cache off | ~12678 | 646.2 ms |

within-run std ~25-40 TPS. So it's a **real but negligible ~0.26% (~1.7 ms/step)**
-- cache-on won both replicate pairs (directionally consistent, not zero), but
the effect is a rounding error on throughput. Kept for cleanliness (removes
redundant per-step recompute + a fp32 `(B,1,S,head_dim)` alloc from the eager
region), NOT as a throughput optimization. Fine to drop with ~no cost.

### 4. `compile_mode` config knob (opt-in, ~+2%)
`_compile` reads `config["compile_mode"]` (default `"default"`).
`"max-autotune-no-cudagraphs"` autotunes the block GEMMs for ~12940 vs ~12720
TPS, but warmup is much longer and that cost multiplies once every rank
compiles in the distributed setting, so it's off by default.

---

## Investigated but NOT adopted

- **Whole-model compile** (single graph incl. embed + lm_head): ~12570 TPS,
  *slower* than per-block (~12720) and worse for distributed (a per-block graph
  composes with FSDP2 wrapping / activation checkpointing; one giant graph does
  not). Rejected.
- **Fusing lm_head + cross-entropy into the compiled region**: the head GEMM
  (1024x151936) and the softmax reduction don't fuse into one kernel anyway, and
  the whole-model-compile test already included the head with no gain. A real
  win here needs a *chunked* fused-linear-CE (Liger-style) that avoids
  materializing the full logits — noted as future work, deliberately skipped for
  now as a mostly single-GPU-memory optimization.
- **TF32 flags**: no throughput change (bf16 autocast already owns the big
  matmuls) but kept as correct-by-default hygiene.

## Profile snapshot (post-compile, per step ~0.64s)

Where the time goes now (from `torch.profiler`):
- compiled transformer blocks: fwd ~146 ms + bwd ~316 ms (~72%) — real compute,
  flash-attn kernels, already compiled.
- lm_head (tied, uncompiled) fwd ~47 ms + bwd ~37 ms (~13%).
- fused AdamW over ~0.57B params: ~44 ms (~7%) — already fused/foreach.

The remaining headroom is mostly in the transformer matmuls themselves (compute-
bound, good kernels) and the large-vocab head — i.e. it now needs either bigger
per-GPU batch (higher GEMM efficiency; a config/scale decision) or a chunked
fused-linear-CE, both better evaluated alongside the distributed work.

---

# Round 2 (2026-07-02)

Both "future work" items from round 1 done: chunked fused-linear-CE and the
batch-size scan it unlocks. Same setup (A40, qwen3 0.6B, seq_len=4096,
`configs/qwen3_dense_climbmix.json`), steady-state TPS from the same
benchmark command as round 1.

## Results

| config (batch_size=2 unless noted) | steady TPS | peak mem | vs round-1 best |
|--------|-----------|----------|-----------------|
| round-1 best (per-block compile, unfused CE) | ~12730 | 29.7 GiB | — |
| + fused linear CE, chunk=1024 (fp32 chunk grad_W) | ~12100 | 20.5 GiB | −5.0% |
| + fused linear CE, chunk=1024 (bf16 chunk grad_W) | ~12460 | 20.2 GiB | −2.1% |
| + fused linear CE, chunk=2048 | ~12960 | 21.4 GiB | +1.8% |
| **+ fused linear CE, chunk=4096 (adopted)** | **~13180** | **23.7 GiB** | **+3.5%** |
| + fused linear CE, chunk=8192 (single chunk) | ~13230 | 28.1 GiB | +3.9% |
| + compiled final norm (adopted, on top of chunk=4096) | ~13180 | 23.7 GiB | +3.5% |
| chunk=4096 @ batch_size=4 (measured, not adopted) | ~14150 | 34.5 GiB | +11% |

Loss trajectory unchanged (~12.1 -> ~9.3 over 10 steps in every configuration;
differences are bf16 noise). Net adopted: **~12730 -> ~13180 TPS (+3.5%) and
29.7 -> 23.7 GiB peak (−20%)** at identical training semantics.

## Changes

### 5. Chunked fused linear + cross-entropy (+3.5% TPS, −20% peak mem)
`torchure/loss/fused_linear_ce.py`, wired through `ARObjective`
(`fused_linear_ce: true`, `ce_chunk_size: 4096` in the objective config;
fallback to the old logits path with `fused_linear_ce: false`).

The old path materialized full logits (B,S,151936) in bf16 (2.5 GB), upcast
them to fp32 inside `F.cross_entropy` (5 GB), and saved logits-sized state for
backward. The new path flattens to N=B*S rows and, per chunk: computes the
chunk's logits GEMM, its loss contribution (fp32 logsumexp), and — because
d(loss)/d(logits) = softmax − onehot is closed-form — the grads w.r.t. hidden
and lm_head.weight *in the forward pass* (Liger-style). Backward just rescales
the stashed grads. Same GEMM count as the unfused path (3), so it's not slower,
and nothing logits-sized outlives one chunk. Per-chunk softmax math is
`torch.compile`d (one graph, all chunks same shape).

Correctness: `tests/fused_linear_ce.py` checks loss + both grads against
lm_head + `F.cross_entropy` (fp32 reference), incl. ignore_index, uneven
chunks, and the real (2,4096,1024,151936) shape. Loss matches to 6 decimals;
grads within bf16 tolerance. Tied-embedding grad accumulation (token_emb +
lm_head share the weight) is exercised by the real training run: loss curve
matches the unfused path.

Tuning notes (why the table looks like that):
- chunk grad_W in bf16, accumulated into an fp32 buffer, instead of casting
  each chunk's grad_W to fp32 first: the explicit cast burned a full (V,D)
  fp32 read+write per chunk (~+360 TPS from this alone).
- chunk=4096 over 1024/2048: fewer passes over the 622 MB fp32 grad_W
  accumulator dominate the tradeoff; 8192 (no chunking) buys only +0.4% more
  for +4.4 GiB, so 4096 is the knee. chunk_size keeps loss-side memory
  *constant in batch size*, which is the property that matters under FSDP.

Distributed relevance: this is primarily a per-GPU activation-memory win
(-6 GiB), i.e. microbatch headroom under FSDP2, and it removes the largest
uncompiled eager region. It composes with per-block compile and does not touch
parallelism-facing structure (model still exposes plain `lm_head` for eval /
generation; the fused path is objective-side only, via
`model(..., return_final_hidden=True)`).

### 6. Compile the final RMSNorm (neutral TPS, fixes eager fallback)
`model.norm.compile()` alongside the per-block compile in `_compile`. Kills the
round-1 "RMSNorm dtype mismatch (bf16 input, fp32 weight -> no fused kernel)"
warning; TPS-neutral within noise. Kept: free, block-granular, composes with
FSDP2.

### 7. Measurement fixes (no perf effect)
- `train_n_step_test` computed TPS with a hardcoded batch size of 2; now reads
  `data.batch_size` from config.
- prints `torch.cuda.max_memory_allocated()` at the end of the run, since the
  fused-CE work is as much a memory optimization as a speed one.

## Measured but deliberately NOT adopted

- **batch_size=4**: ~14150 TPS (+11%), 34.5 GiB, fits comfortably now that the
  logits are gone. Not adopted because global batch is a training
  hyperparameter, not a free throughput knob — but this is the per-GPU
  microbatch headroom available when the distributed work picks a batch plan.
  batch_size=6+ would exceed the A40 at seq_len=4096 without activation
  checkpointing.
- **ce_chunk_size=8192** (i.e. unchunked): +0.4% TPS for +4.4 GiB. Wrong side
  of the memory/speed tradeoff, and the advantage shrinks as batch grows.

## Where the time goes now (step ~620 ms @ bs=2)

- compiled transformer blocks fwd+bwd: ~460 ms (~74%) — compute-bound flash +
  GEMM kernels.
- fused linear-CE region: ~125 ms (~20%) — 3 head GEMMs (2.55 TFLOP each) +
  softmax passes; already within ~2x of A40 bf16 peak on the GEMMs.
- fused AdamW: ~44 ms (~7%).

Everything is accounted for; further single-GPU gains are kernel-level
(max-autotune already gives ~+2% as an opt-in) or batch-size scaling. The
sensible next lever is the distributed work itself.

---

# Methodology: throughput decays over a run (power cap) — 2026-07-30

**Every TPS number above is effectively a boost-clock number.** Rounds 1–2 were
measured with 10–30 step runs, short enough that the GPU never leaves its boost
state. A longer run of the *same code* is 2–3% slower, for reasons that have
nothing to do with the code. Comparing a long run against these tables reads as
a regression that isn't one.

Found while checking whether the new grad-norm clip had cost throughput: a
75-step run reported ~13.9k TPS around step 70 vs ~14.2k at step 5, same
config, same process.

## What is actually happening

Sampling `nvidia-smi` during a run (RTX A6000, 300 W cap, 1 GPU,
`configs/qwen3_dense_climbmix.json`):

| clock | temp | power | throttle reason |
|-------|------|-------|-----------------|
| 1665 MHz | 70 °C | 294.6 W | `SwPowerCap` |
| 1665 MHz | 71 °C | 296.4 W | `SwPowerCap` |
| 1620 MHz | 73 °C | 295.7 W | `SwPowerCap` |
| 1605 MHz | 74 °C | 297.0 W | `SwPowerCap` |
| 1590 MHz | 79 °C | 295.5 W | `SwPowerCap` |
| 1875 MHz | 75 °C | 108.2 W | none *(idle, after the run)* |

`clocks_throttle_reasons.active = 0x4` (`SwPowerCap`) is set from the first step
onward: the card sits at its 300 W limit for the entire run. As the die heats
70 → 79 °C it needs more voltage to hold a given clock, so the clock sustainable
inside 300 W falls 1665 → 1590 MHz (−4.5%), which is the observed −2.8% TPS.
Thermal slowdown (`0x20`/`0x40`) never trips — this is the power cap doing its
job, not a cooling problem, and there is nothing to "fix".

## Drift, measured

75 steps, steady-state TPS averaged over three windows, with and without the
grad-norm clip:

| step window | clip on | clip off |
|-------------|---------|----------|
| 3–12   | 14197 | 14235 |
| 33–42  | 14038 | 14098 |
| 61–72  | 13828 | 13984 |
| **drift, first 10 → last 10** | **−2.77%** | **−1.80%** |

Both configurations decay. The two runs were back-to-back, so the second
(clip off) started on an already-warm card and therefore shows *less* remaining
drift — which is itself an illustration of the problem: **sequential A/B runs
are confounded by the thermal state the previous run left behind.**

For reference, the grad clip itself costs ~10.3 ms on a ~570 ms step (~1.8%),
measured in isolation: `_foreach_norm` + `stack` + `vector_norm` = 3.36 ms
(reads 2.14 GiB of fp32 grads, ~640 GB/s) and `_foreach_mul_` = 6.88 ms
(reads+writes 4.28 GiB, ~620 GB/s). Both are at the card's memory-bandwidth
limit, and the whole function matches `torch.nn.utils.clip_grad_norm_` to
within 0.03 ms — so that ~1.8% is a floor, not something to optimize. The
window deltas above (−0.3% to −1.1%) are consistent with it once clock drift is
accounted for.

## Consequences for the benchmark discipline

1. **Compare like windows.** A number from steps 3–12 and a number from steps
   61–72 are not comparable even for identical code. Pick a fixed window
   (steps 30–50 is a reasonable compromise: past compile warmup, partway into
   the decay) and record which window a table used.
2. **Don't cross-compare across boxes.** Rounds 1–2 are A40 numbers; everything
   from 2026-07-30 on is RTX A6000. The A40 has its own cap and cooling
   behaviour, so the two sets are not on the same scale in either direction.
3. **Interleave, or warm up, for A/B.** Back-to-back runs inherit each other's
   thermal state. Either discard the first N steps until the clock settles, or
   alternate A/B/A/B rather than running all of A then all of B.
4. **This will contaminate the DDP scaling tables.** With 8 of these cards at
   300 W each in one chassis, every GPU is power-capped harder than a single
   one is, and inlet temperatures rise across the run. Some of the per-GPU TPS
   loss at 8 GPUs is thermal, not comm efficiency — measure a 1-GPU run of the
   same duration under the same box load before attributing the gap to
   all-reduce.


---

# Round 3 (2026-11-21): written without gpus, NOT yet measured

Everything here passed the cpu suite; none of it has a tps number. A/B each
on the h100 box with `--steps 60` (it now prints `steady tps`, the mean past
`--warmup-steps`, default 20), interleaved.

## On by default

- **bf16 residual stream under ddp** (`layers.to_compute_dtype`, every
  model). nn.Embedding isn't autocast, so with fp32 weights the embedding
  output, the residual stream, the block norms and everything saved for
  backward ran in fp32 under ddp, and in bf16 under fsdp (bf16 gathered
  weights). The embedding output is now cast to the autocast dtype, so both
  train the same numerics. Expect less elementwise time and less activation
  memory on ddp / single gpu; fsdp is unchanged. ddp loss curves will differ
  slightly from older ddp runs.
- **fused CE without the fp32 (chunk, V) probs buffer**
  (`loss/fused_linear_ce.py`, dense and vocab-parallel). The softmax is
  written straight in the activation dtype; only the target entry is
  computed in fp32 and rounded once, as before. One (chunk, V) write and one
  cast pass fewer per chunk; expect ~2.3 GiB less peak at chunk 4096.
  `tests/fused_linear_ce.py` needs cuda and was not run.
- **`doc_mask: true`** in the four `qwen3_dense_climbmix_{ddp,fsdp,hsdp,tp}_h100`
  configs (measured 11/19: +11-12% at 0.6B, TORCHTITAN_COMPARE.md). Loss is
  not comparable with the causal runs; `_ddp_h100_continue` keeps plain
  causal because it resumes one.
- `data.workers` defaults to 8 processes for image sources, 0 for text.
- **torch 2.10+cu130 -> 2.14.1+cu132** (11/23), because b300s need cuda
  13.1+ and torch 2.10 has no cuda 13.2 build. on the h100 box 2.14.1+cu132
  was level with 2.10+cu130 (237.8k vs 238.9k, TORCHTITAN_COMPARE.md). the
  cpu suite passed on it 12/04 (round 4); `tests/fused_linear_ce.py` has not
  been run on it yet.

## Opt-in (defaults unchanged)

- `fsdp.reshard_after_forward: false`: units stay gathered from forward to
  backward, one all_gather per param per microbatch instead of two, for one
  gathered (param_dtype) copy of the model in memory. Try it at 0.6B first.
- kimi `model.config.checkpoint_kda: true` with `activation_checkpointing:
  false`: only the kda scans are recomputed in backward, not the mla / moe
  sublayers. Memory is unknown: block checkpointing was what made micro 8
  fit, so start at a small micro batch.

## Not done

- skipping `_foreach_mul_` in `clip_grad_norm` when nothing is clipped
  (~1.2% of a step): it needs the norm on the host every step, and that sync
  can cost more than it saves on a single gpu.
- moving the alloc-conf / tf32 setup out of `trainer.py`'s import: two
  entrypoints rely on it, and getting the order wrong costs memory or tps.


---

# Round 4 (2026-12-04): cp / pp landing, written without gpus, NOT yet measured

Context parallel (`parallelism/context_parallel.py`) and pipeline parallel
(`parallelism/pipeline_parallel.py`) are in the trainer and the config
validator. Everything below passed the cpu suite on torch 2.14.1 (gloo);
nothing here has run on a gpu, so there is no tps, memory or bubble number
yet. Owed, in ROADMAP order: a seq >= 16k cp run that OOMs without cp
(`configs/qwen3_dense_climbmix_cp_h100.json`), and pp's measured bubble
against (p-1)/(m+p-1) (`configs/qwen3_dense_climbmix_pp_h100.json`;
`tests/pipeline_parallel.py --bubble` is the cpu version).

## New

- **The trainer runs on cpu** when there is no cuda: fp32, no autocast, gloo.
  It is a test path, not a way to train. `tests/trainer.py` uses it to run
  every layout through `torchure.train.train`: each one resumes a 2-rank ddp
  run's checkpoint on its own mesh and must log the same losses, up to the
  roadmap's golden fsdp dp_shard=2 x cp=2 x tp=2 on 8 ranks, and pp x fsdp
  x cp x tp on 16.
  `tests/sigterm.py` runs on it too, so both are in ci.
  `data.tokenizer` may be a local `tokenizer.json`.
- **`doc_mask` under cp and pp.** Under cp the ring masks each K/V block by
  document and rope gets per-document positions, both from the full row
  (`CP.set_documents`); the model's own mask stays off. Under pp it only
  needed the validator to stop refusing it.
- **cp / pp plans beyond qwen3.** olmo3: cp (the ring applies each layer's
  sliding window on global positions) and pp. looped qwen3: cp, and pp with
  stages cut by cost (the core is one block that runs several times). vlm:
  pp, with the vision tower and projector on stage 0. kimi (cp, pp) and the
  vlm under cp refuse with the reason instead of training something else:
  before this the vlm inherited qwen3's `cp_plan` and would have spliced the
  wrong image features in silently.
- **`eval`: held-out loss during training** (`eval.every`, `eval.batches`,
  `eval.source`; off by default). The same batches every time, the rng
  seeded for the pass and put back, so training is bit-for-bit what it would
  be without it (checked for AR and masked diffusion). For masked diffusion
  it is the objective's nll bound; `inference/eval_ppl.py` now reports that
  bound too instead of a causal perplexity that meant nothing. Not under pp.
- **tp replicas are re-synced at every checkpoint** (`TP.resync`): params,
  buffers and adam state replicated over tp are overwritten with tp
  coordinate 0's, which is the copy a checkpoint keeps, and any drift is
  printed.
- A resume may change the mesh and still restore the dataloader, as long as
  the number of data ranks is the same (ddp <-> fsdp, adding tp or cp).
- **pp composes with fsdp, tp and cp**, in any mix up to pp x fsdp x cp x
  tp. What it took: fsdp gathers its kept-gathered units again before a
  backward that doesn't follow its own forward (`FSDP.prepare_backward`,
  called by the pipeline before every backward) and no longer prefetches a
  unit the running backward is done with; the wire between stages carries
  the residual stream as cp / sequence parallel shard it; a stage's tp plan
  drops the modules it doesn't hold.
- **pp checkpoints reshard**: saved with any stage count, loaded onto any
  other or onto none. Optimizer state is found by param name, so it needs a
  checkpoint written from now on (`param_names` in the optimizer file); an
  older pp checkpoint still resumes onto its own stage count.
- **eval under pp** (a forward-only pass, `PP.evaluate`).
- **tp with ep** needed nothing but the validator's permission (kimi's tp
  plan only shards the vocab). `tests/trainer.py` now also covers ep and
  fsdp x ep through the trainer.
- **llama3** (`models/llama3`, registry `llama3`, roadmap M2): pre-norm,
  no qk-norm, untied head by default (`tie_embeddings` for the 3.2 shapes),
  8.03B params at its defaults. It has tp, cp and pp plans and document
  masking, and passes the same suites as qwen3. No pretrained weights:
  checkpoint import (M3) is not built. `configs/llama3_1b_climbmix.json`.

## Checkpoint bug fixes (2026-12-04)

- **Saving over a complete step now raises `FileExistsError`.** Previously,
  rewriting a sharded step as unsharded left the old shard index beside the
  new `model.pt`. Loading succeeded but returned the *old weights*. Resume
  the latest step to continue in place. To branch from an older step, copy
  that step into a new run directory. The fix prevents new overwrites; it
  does not repair checkpoints already affected.
- **Retrying an interrupted step cannot mix attempts.** A retry used to
  reuse the incomplete directory: even if it wrote the new `model.pt`, stale
  shard metadata could select old weights, or old rank markers could make
  the new save appear complete too soon. Each save now writes its files and
  markers into `<step>/.attempt-<uuid>/`. Once all current ranks finish,
  that directory is atomically renamed to `<step>/published/`. Readers ignore
  abandoned attempts; failed saves do not delete them. Completed flat-format
  checkpoints remain readable.
- **Export and inference can read pipeline checkpoints.** They used to
  look for `model.pt` even when the weights were saved as `pp0_model.pt`,
  `pp1_model.pt`, etc. The checkpointer now discovers the saved stages and
  assembles the full model. `tests/checkpointer.py` covers both the rejected
  overwrite and reconstruction from two stages.
- **A reshuffled data stream can be resumed exactly.** With
  `resume_dataloader: false`, the stream starts fresh but the mix schedule
  continues at the resumed optimizer step. New checkpoints save the effective
  shuffle seed so the next exact resume reproduces the same batches
  (`tests/mixture_loader.py`). Older checkpoints fall back to the config seed.

## Changed defaults

None. `doc_mask`, `eval` and the cp / pp axes are all opt-in.

## Checked on cpu, torch 2.14.1

The whole ci list, plus `tests/placement.py` and `tests/dtensor.py`.
`tests/fused_linear_ce.py` still needs cuda and was not run; the dense fused
loss now has a cpu path (the trainer test goes through it), but the test
itself builds bf16 cuda tensors.

## Not done

- cp or pp with ep: kimi, the only moe model, has neither plan (below).
  pp with an objective other than AR. the validator refuses each.
- kimi under cp or pp, the vlm under cp or tp.
- a pp x tp / cp / fsdp engine-level test: those compositions are covered
  through the trainer only (`tests/trainer.py`), against the ddp loss curve
  to 4 decimals, not grad by grad.
- cp's attention kernel is still plain matmul + softmax with an fp32
  (S_local x S_local) score matrix per head per ring step: at seq 16k it
  needs `activation_checkpointing`, and it will not be fast.

---

# Round 4 follow-up (2026-12-08): cp / pp first run on gpus (correctness only)

cp and pp had only ever run on cpu / gloo. First gpu runs: 2x H100 NVL, nccl,
bf16 autocast, torch 2.14.1 (cu132). One of the two gpus was shared with
another job, so nothing here is a throughput number.

## Bug: every p2p op failed on nccl

`train.py` called `dist.init_process_group(None)`. On torch 2.14.1
`dist.get_backend(group)` then returns `"undefined"`, and `collective.py`
picks two paths by backend name:

- `_host_p2p` (`!= "nccl"`) copied p2p tensors to cpu, and
  `batch_isend_irecv` raised `No backend type associated with device type
  cpu`. Hit at startup in `PP.finish_init` (`send_recv`); the cp ring
  (`ring_send_recv`) goes through the same check.
- `all_reduce` / `reduce_scatter` with `"avg"` took the gloo emulation
  (divide, then sum) on nccl. Harmless, but every earlier ddp / fsdp gpu
  number used it.

Fix: `train.py` names the backend (`nccl` with cuda, else `gloo`; `--backend`
still overrides). `"avg"` on nccl is now the native `ReduceOp.AVG`. Reproduced
and verified with a 4-layer, 128-wide qwen3: it is a comm error, so model size
doesn't matter.

## Checked

Same tiny qwen3 (seq 1024, micro batch 4 x 2 accumulated, ClimbMix):

| run | result |
|---|---|
| pp=2 (1f1b), 30 steps | runs; loss 11.81 -> 10.49 |
| pp=2 (gpipe), 30 steps | runs; same losses as 1f1b |
| dp=1 x cp=2 (zigzag) + activation checkpointing, 30 steps | runs; loss 11.78 -> 10.44 |
| the same at seq 16384, micro batch 1 | runs; 8.2 GiB peak |
| pp=2 resumed from a single-gpu step-10 checkpoint, steps 11..30 | single-gpu losses to 1e-4 (the 4 logged decimals), grad norm to 1e-3 |
| dp=1 x cp=2 resumed the same way | same: 1e-4 / 1e-3 |

The last two rows are the trainer test's method (tests/trainer.py) on gpus:
the reference's weights, adam state and data stream, on another mesh. So
bf16 through the ring's fp32 score matrix, the async ring hop and pp's p2p
pairs all reproduce single-gpu training over nccl.

One warning, pp only, on the first backward: `Attempting to run cuBLAS, but
there was no current CUDA context` (autograd's worker thread; torch sets the
context and carries on).

## Not done

- The real configs (`qwen3_dense_climbmix_pp_h100.json`,
  `qwen3_dense_climbmix_cp_h100.json` at 0.6B): needs two free gpus. No
  throughput, pp bubble or ring overlap number exists yet.
- cp or pp together with dp > 1, fsdp or tp on gpus (cpu / gloo only).
