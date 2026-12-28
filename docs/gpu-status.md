# What has run on GPUs

A plain statement of which features, compositions and models have actually
run on GPUs, which have only run on CPU over gloo, and which have never run.
Compiled on 2026-12-18 from the notes cited in each row and from
`.github/workflows/ci.yml` at `a18e5e7`. Nothing here was re-run for this
page.

How to read it:

- **CPU / gloo (CI)** means the named test script runs in CI: one process
  per rank over gloo, fp32, no autocast. It establishes that the math and
  the collective ordering are right. It says nothing about bf16, NCCL,
  real concurrency, memory or speed.
- **GPU, measured** means a throughput or memory number exists.
- **GPU, correctness only** means it ran and matched a reference, with no
  usable throughput number.
- **Never** means no record of a GPU run was found in `notes/`. Absence of
  a record is what is being reported.
- Hardware is as the source note names it. "4x H100 NVL" is the dev box
  (NVLink pairs 0-1 and 2-3, PCIe between pairs). From December on only
  GPUs 2 and 3 of that box were free, which is why later runs are 2-GPU.
- Most GPU numbers are short `--steps N` benchmarks (15 to 100 steps).
  Where a number came from a non-interleaved A/B or a shared GPU, the
  source note says so and the caveat is repeated here.

CI is CPU-only. Three test scripts need CUDA and are **not** in CI:
`tests/fused_linear_ce.py`, `tests/triton_kernels.py` (added 2026-12-20, not
yet run on a GPU) and `tests/flex_cp.py` (two CUDA devices and
NCCL). `tests/bench_*.py` are benchmarks, also excluded
(`.github/workflows/ci.yml:3-10`).

## Longest training runs on record

| run | hardware | date | length | outcome | source |
|---|---|---|---|---|---|
| Qwen3 0.6B DDP, `climbmix_long_test_run_ddp_h100` | 4x H100 NVL | 2026-07-30 to 07-31 | 42,000 steps, 5.5B tokens, 8h11m | finished; loss ~2.5-2.6; no held-out split (in-distribution ppl ~14) | [H100_DDP.md](../notes/H100_DDP.md) |
| Qwen3 0.6B DDP, `climbmix_long_test_run_ddp_a6000` | 8x RTX A6000 | 2026-07-30 to 07-31 | 16,000 steps, 2.10B tokens, 6.7h | finished; final loss 2.836 | [A6000_DDP.md](../notes/A6000_DDP.md) |
| Qwen3 0.6B DDP, `qwen3_dense_reference_10bt` | 2x H100 NVL | 2026-12-16 | 2,860 of 38,147 steps, 750M tokens | stopped by SIGTERM; last checkpoint 2860; held-out loss at 2800: ClimbMix 3.596, FineWeb-Edu 3.625 | [NEXT_PHASE.md](../notes/NEXT_PHASE.md), [ROADMAP_2027.md](../notes/ROADMAP_2027.md) |
| Kimi K3.1 4B FSDP | 4x H100 NVL | 2026-11-18 | 300 steps, with a SIGTERM and resume at 150-160 | finished | [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md) |
| Qwen3 DiT 203M | 1x H100 NVL (shared) | by 2026-12-08 | 2,000 steps, ~9 minutes | loss 1.29 -> 0.170 | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md) |

The two July runs predate FSDP, TP, the current loader, the current
checkpoint format, held-out evaluation and run records; their code is not
the code at HEAD. The longest run with the current trainer, a held-out
split and a run record is the 2,860-step one, which reached 7.5% of its
schedule. No run of any model other than Qwen3 0.6B has gone past 300
steps (2,000 for the small DiT).

The ordering study ([ORDERING_STUDY.md](../notes/ORDERING_STUDY.md)) is 12
runs of 6,104 steps of a 297M Llama-3-shaped model on one GPU each, in a
standalone harness that uses torchure's model and fused loss but not its
trainer, loader or checkpointing.

## Parallelism engines

| engine | CPU / gloo (CI) | GPU status | hardware, date | what was measured | source |
|---|---|---|---|---|---|
| DDP | `tests/data_parallel.py`, `tests/missing_grads.py`, `tests/trainer.py` | **measured**, plus the long runs above | 8x A40 (2026-07); 8x A6000 (07-30); 4x H100 NVL (07-30, 11-19); 2x8 H100 SXM (numbers from the README of 2026-10-12); 2x H100 NVL (12-16); 8x B300 (README, 2026-11-23) | 0.6B: 242.8k tok/s on 4x H100 NVL, 989k on 16 SXM; 4B: 84k on 8 SXM | [DDP.md](../notes/DDP.md), [H100_DDP.md](../notes/H100_DDP.md), [TORCHTITAN_COMPARE.md](../notes/TORCHTITAN_COMPARE.md), [H100_SXM.md](../notes/H100_SXM.md), [NEXT_PHASE.md](../notes/NEXT_PHASE.md) |
| FSDP2 | `tests/fsdp2.py`, `tests/missing_grads.py`, `tests/trainer.py` | **measured** | 4x H100 NVL (note first committed 2026-10-09; 11-19); 8 and 16 H100 SXM; 8x B300; 2x H100 NVL (12-16) | 0.57B to 14B model-size sweep with peak memory; 0.6B 245.5k tok/s, 4B 50.2k on 4x NVL; 16-GPU scaling | [FSDP2_H100.md](../notes/FSDP2_H100.md), [TORCHTITAN_COMPARE.md](../notes/TORCHTITAN_COMPARE.md), [H100_SXM.md](../notes/H100_SXM.md) |
| HSDP (`dp_replicate` x `dp_shard`) | `tests/fsdp2.py`, `tests/sharded_checkpoint.py` | **measured**, multi-node only | 2 nodes x 8 H100 SXM | 0.6B and 4B throughput at 16 GPUs (shard within node, replicate across) | [H100_SXM.md](../notes/H100_SXM.md) |
| TP + sequence parallel | `tests/tensor_parallel.py`, `tests/trainer.py` | **measured**, single node, one run per config, not interleaved | 4x H100 NVL, 2026-11-12 | 0.6B and 4B: tp4, DDP 2 x TP 2, FSDP 2 x TP 2, `sp_dim` seq vs batch, sp off; step-50 losses agree across modes | [TP_H100.md](../notes/TP_H100.md) |
| TP overlap (`backward`, `collective_matmul`) | `tests/tensor_parallel.py` (fp32) | **measured at 0.6B; OOM or hang at 4B** (see open issues) | 4x H100 NVL, 2026-11-12 | 1-5% slower than no overlap and ~5 GiB more at 0.6B | [TP_H100.md](../notes/TP_H100.md) |
| CP (ring attention), cp=2, dp=1 | `tests/context_parallel.py`, `tests/trainer.py` | **correctness** on a tiny model (12-08); **short throughput runs at 0.6B** (12-12) | 2x H100 NVL, 2026-12-08 and 12-12 | 12-08: 4-layer 128-wide Qwen3, 30 steps, and resume from a single-GPU checkpoint matching to 1e-4. 12-12: 0.6B, seq 4096: 7.8k tok/s; seq 16384: 2.3k tok/s, 39.6 GiB (10-16 step runs) | [CHANGES.md](../notes/CHANGES.md) (round 4 follow-up), [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |
| CP with `cp.flex` / `--flex-cp` | `tests/flex_cp.py` (CUDA, **not in CI**) | **measured**, short | 2x H100 NVL, 2026-12-12 | 0.6B cp=2: 23.2k tok/s at 4k (2.96x the reference kernel), 19.2k at 16k (8.3x), 11.9 GiB; loss delta <= 0.0002. Not a convergence test | [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |
| PP (GPipe, 1F1B), pp=2, dp=1 | `tests/pipeline_parallel.py`, `tests/trainer.py` | **correctness only, tiny model** | 2x H100 NVL, 2026-12-08 (one GPU shared) | 4-layer 128-wide Qwen3, 30 steps; both schedules give the same losses; resume from a single-GPU checkpoint matches to 1e-4. **No throughput, no bubble measurement, never at 0.6B** | [CHANGES.md](../notes/CHANGES.md) (round 4 follow-up) |
| EP | `tests/expert_parallel.py`, `tests/trainer.py` | **measured** | 4x H100 NVL, 2026-11-18; 2x H100 NVL, 2026-12-12 | Kimi 4B FSDP 2 x EP 2: 9.8k-13.0k tok/s (100 steps); Kimi and Inkling2 EP 2 short runs | [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md), [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |

## Compositions

| composition | CPU / gloo (CI) | GPU status | source |
|---|---|---|---|
| FSDP x TP (2 x 2) | `tests/tensor_parallel.py`, `tests/trainer.py` | measured, 4x H100 NVL, 0.6B and 4B | [TP_H100.md](../notes/TP_H100.md) |
| DDP x TP (2 x 2) | same | measured, 4x H100 NVL, 0.6B; 4B only with 2x accumulation | [TP_H100.md](../notes/TP_H100.md) |
| HSDP x TP | `tests/tensor_parallel.py` (has an hsdp x tp scenario at `a18e5e7`; ROADMAP.md still says untested) | **never** | [TP_H100.md](../notes/TP_H100.md) ("not run") |
| TP across nodes | - | **never** | [TP_H100.md](../notes/TP_H100.md) |
| FSDP x EP | `tests/expert_parallel.py`, `tests/trainer.py` | measured, 4x H100 NVL, Kimi 4B | [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md) |
| TP (vocab only) x EP, with or without FSDP | `tests/trainer.py` | **never** | - |
| CP with dp > 1 (DDP x CP, FSDP x CP) | `tests/context_parallel.py`, `tests/trainer.py` | **never**. `configs/examples/qwen3_dense_climbmix_cp_h100.json` (FSDP 2 x CP 2, seq 16384) has not been run | [CHANGES.md](../notes/CHANGES.md), [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |
| CP x TP, FSDP x CP x TP (the 8-rank "golden" layout) | `tests/context_parallel.py`, `tests/trainer.py` | **never** | same |
| PP with dp > 1 (PP x DDP, PP x FSDP) | `tests/pipeline_parallel.py`, `tests/trainer.py` | **never**. `configs/examples/qwen3_dense_climbmix_pp_h100.json` (PP 2 x DDP 2) has not been run | [CHANGES.md](../notes/CHANGES.md) |
| PP x TP, PP x CP, PP x FSDP, PP x FSDP x CP x TP (16 ranks) | `tests/pipeline_parallel.py` (gradient by gradient; its scenario list at `a18e5e7` includes these, although CHANGES round 4 and ROADMAP_2027 section 4 still say only the trainer covers them), `tests/trainer.py` | **never** | [CHANGES.md](../notes/CHANGES.md) (round 4) |
| Document masking under CP or PP | `tests/context_parallel.py`, `tests/trainer.py` | the FlexAttention kernel with document and window masks passed `tests/flex_cp.py` on 2x H100; no trainer run recorded | [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |

Both the 4-GPU CP config and the 4-GPU PP config need four idle GPUs; the
dev box has had two.

## Trainer features

| feature | CPU / gloo (CI) | GPU status | source |
|---|---|---|---|
| bf16 autocast, per-block `torch.compile`, fused linear + CE | fused loss has a CPU path through `tests/trainer.py`; `tests/fused_linear_ce.py` is CUDA-only, **not in CI** | every GPU run above | [CHANGES.md](../notes/CHANGES.md) |
| Activation checkpointing | `tests/models.py`, `tests/trainer.py` | measured: 0.6B FSDP (4x H100 NVL), Kimi, CP runs | [TORCHTITAN_COMPARE.md](../notes/TORCHTITAN_COMPARE.md), [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md) |
| Document masking (`doc_mask`) | `tests/doc_mask.py` | measured on 4x H100 NVL, 2026-11-19: 0.6B DDP / FSDP, 4B FSDP, FSDP 2 x TP 2, OLMo 3 7B; 8x B300 (README only) | [TORCHTITAN_COMPARE.md](../notes/TORCHTITAN_COMPARE.md), [README](../README.md#performance) |
| Sharded async checkpoints, resharding resume | `tests/checkpointer.py`, `tests/sharded_checkpoint.py`, `tests/trainer.py` | DDP 2 -> FSDP 2 resume of the real step-400 pilot checkpoint, 2x H100 (loss differs by 3.8e-7 over 10 steps); single GPU -> PP 2 and -> CP 2 on a tiny model. **Never on a shared filesystem across nodes** | [NEXT_PHASE.md](../notes/NEXT_PHASE.md), [CHANGES.md](../notes/CHANGES.md) |
| SIGTERM checkpoint and resume | `tests/sigterm.py` | once: Kimi 4B FSDP, 4x H100 NVL, one worker signalled, all ranks saved step 160, resumed. The 12-16 reference run was stopped by SIGTERM and left a checkpoint at 2860 | [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md), [ROADMAP_2027.md](../notes/ROADMAP_2027.md) |
| Held-out eval during training, named sources | `tests/trainer.py` | the 12-16 pilots, 2x H100 | [NEXT_PHASE.md](../notes/NEXT_PHASE.md) |
| Run records (manifest + JSONL metrics) | `tests/trainer.py` | the 12-16 pilots | [NEXT_PHASE.md](../notes/NEXT_PHASE.md) |
| Streaming loader, single source | `tests/mixture_loader.py`, `tests/data_sources.py` | every text run since 11-19 | [DATA_LOADING.md](../notes/DATA_LOADING.md) |
| Weighted mix with a schedule | `tests/mixture_loader.py`, `tests/trainer.py` | 60-step check with resume, 4x H100 NVL, 2026-11-19 | [DATA_MIXING.md](../notes/DATA_MIXING.md) |
| Rolling shuffle (`data.shuffle_buffer_rows`) | `tests/mixture_loader.py` | **never** (landed 2026-12-17; its example config is not in the repo at `a18e5e7`) | [DATA_LOADING.md](../notes/DATA_LOADING.md) |
| Fixed-token replay (`data.replay`) | `tests/data_sources.py`, `tests/trainer.py` | no run recorded in `notes/` ("No full 300M DCLM build or GPU training run yet"). The ordering study's 13M-parameter arm reuses packed rows from tiny replay runs made with the trainer at `66220d7`, which are not written up | [REPLAY.md](../notes/REPLAY.md), [ORDERING_STUDY.md](../notes/ORDERING_STUDY.md) |
| Conversation SFT, chat templates | `tests/data_sources.py`, `tests/trainer.py` | 2x H100 NVL, 2026-12-27: Qwen3-0.6B-Base on Dolci, 400 steps each under DDP and FSDP, held-out loss 1.424 -> 1.111. No benchmark score | [SFT_H100.md](../notes/SFT_H100.md) |
| `init_from` (checkpoint or HF Qwen3) | `tests/hf_import.py`, `tests/trainer.py` | weight init from a torchure checkpoint exercised on 2x H100; HF init of Qwen3-0.6B-Base under DDP 2 and FSDP 2, 2026-12-27 | [NEXT_PHASE.md](../notes/NEXT_PHASE.md), [SFT_H100.md](../notes/SFT_H100.md) |
| HF export, lm-eval adapter | `tests/hf_import.py` | a real step-200 checkpoint was exported and ran a 4-example ARC-Easy integration check on CPU. No benchmark score exists | [NEXT_PHASE.md](../notes/NEXT_PHASE.md) |
| KV-cache decoding | `tests/models.py` | **never**: CPU fp32 timings on 4-layer fixtures only | [DESIGN_LOG.md](../notes/DESIGN_LOG.md) |
| Comm/compute overlap profiler | - | DDP 2, 2x H100: 86.5% of NCCL time hidden behind compute | [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md) |

## Models

| model | CPU (CI) | GPU status | source |
|---|---|---|---|
| Qwen3 0.6B | all suites | the long runs; DDP, FSDP, HSDP, TP, CP at this size | above |
| Qwen3 1.7B to 14B (same architecture, larger shapes) | - | FSDP memory and throughput sweep, 4x H100 NVL; 4B also DDP, TP, and 8 / 16 SXM | [FSDP2_H100.md](../notes/FSDP2_H100.md), [H100_SXM.md](../notes/H100_SXM.md) |
| Llama 3 | `tests/models.py`, `tests/doc_mask.py`, CP / PP / trainer scenarios | **never through the trainer at real size.** The ordering study trained a 297M Llama-3-shaped model on one GPU in its own harness | [ROADMAP.md](../notes/ROADMAP.md) (M2: "cpu-tested only"), [ORDERING_STUDY.md](../notes/ORDERING_STUDY.md) |
| OLMo 3 7B | `tests/models.py`, `tests/doc_mask.py` | FSDP, micro 2, activation checkpointing, 4x H100 NVL, 2026-11-19: 22.0k-25.2k tok/s. Short benchmark only | [TORCHTITAN_COMPARE.md](../notes/TORCHTITAN_COMPARE.md) |
| Kimi K3.1 4B | `tests/models.py`, `tests/expert_parallel.py` | FSDP 4 and FSDP 2 x EP 2 on 4x H100 NVL (up to 19.3k tok/s, 300-step run); EP 2 on 2x H100 (3.3k-4.2k tok/s at seq 2048); a 20-step single-GPU run (3.96k tok/s) | [KIMI_MOE_H100.md](../notes/KIMI_MOE_H100.md), [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md), [ROADMAP_2027.md](../notes/ROADMAP_2027.md) |
| Inkling2 Mini 2B | `tests/models.py` | EP 2 on 2x H100, block compile off, 16-step runs (4.2k-4.5k tok/s); a 20-step single-GPU run (4.58k tok/s) | [H100_TRAINING_LOG.md](../notes/H100_TRAINING_LOG.md), [ROADMAP_2027.md](../notes/ROADMAP_2027.md) |
| LoopedQwen3 (275M) | `tests/experimental_archs.py` | 1x H100 (40 steps), 4x H100 NVL DDP (60 steps), 2x H100 DDP 400-step pilot (held-out 4.915 / 5.014) | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md), [ROADMAP_2027.md](../notes/ROADMAP_2027.md) |
| Masked-diffusion Qwen3 | `tests/experimental_archs.py` | 1x H100 (40 steps), 4x H100 NVL DDP (60 steps) | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md) |
| Qwen3 + SigLIP VLM | `tests/experimental_archs.py` | 1x H100 (60 steps), 4x and 2x H100 NVL DDP | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md), [DATA_LOADING.md](../notes/DATA_LOADING.md) |
| Qwen3 DiT | `tests/experimental_archs.py` | 1x H100, 2,000 steps. DDP only; FSDP untested | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md) |
| Any experimental model under FSDP or TP | 2-rank gloo FSDP for looped and VLM | **never** | [EXPERIMENTAL_ARCHS.md](../notes/EXPERIMENTAL_ARCHS.md) |

No model has a downstream benchmark score.

## Known open issues

**TP `collective_matmul` hangs at 4B under FSDP 2 x TP 2.** With
`tp.overlap: "collective_matmul"` and `tp.sp_dim: "seq"`, the 4B run on
4x H100 NVL hung twice with no error and was killed by a 15-minute timeout
(2026-11-12). 0.6B and DDP x TP were fine. The same overlap mode with
`sp_dim: "batch"`, and `overlap: "backward"` with either `sp_dim`, ran out
of memory at 4B instead. The note's unconfirmed guess is that the TP ring's
p2p ops and FSDP's prefetch all-gathers are enqueued in different orders on
different ranks. It was never debugged or revisited, and
**`config.validate` does not reject this combination** at `a18e5e7`.
`tp.overlap` defaults to `"none"` (`torchure/config.py:55`). Source:
[TP_H100.md](../notes/TP_H100.md), "open problems".

**The overlap ops are correctness-tested only in fp32 on CPU.** bf16 casting
and real concurrency were exercised by the GPU runs above (losses matched),
with no test enforcing it. Source: [TP_H100.md](../notes/TP_H100.md).

**The first NCCL run of CP and PP found a bug CPU tests could not.** Every
p2p op failed because the process-group backend was unnamed; fixed
2026-12-08 (`torchure/train/train.py:86-90`). Recorded here as evidence for
how much the "never" rows above should be trusted. Source:
[CHANGES.md](../notes/CHANGES.md), round 4 follow-up.

**TP replicas can drift.** Params replicated over tp are kept equal only by
deterministic kernels. `TP.resync` overwrites them from coordinate 0 at
every checkpoint and prints the drift
(`torchure/train/trainer.py:402-409`); it is not logged as a metric.

**SIGTERM check interval is in steps.** The stop check runs every
`stop_check_every` steps (default `log_every`). At about 60 s per step
(Kimi 4B on one GPU) the default interval is longer than a typical
preemption grace period. Source: [ROADMAP_2027.md](../notes/ROADMAP_2027.md)
section 4.

More gaps of this kind are tabulated in
[ROADMAP_2027.md](../notes/ROADMAP_2027.md) section 4.

## Refused by the validator

These fail at startup with a `ConfigError` (or an assertion in the engine),
before any weights are allocated. Read from `torchure/config.py` and
`torchure/core/mesh.py` at `a18e5e7`.

**Model does not support the axis** (`torchure/config.py:416-419`, from each
model's `parallel_axes`):

| model | refused axes |
|---|---|
| Kimi K3.1, Inkling2 | `cp`, `pp` |
| Qwen3-VL | `tp`, `cp`, `ep` |
| Qwen3 DiT | `tp`, `cp`, `pp`, `ep` |
| Qwen3, Llama 3, OLMo 3, LoopedQwen3 | `ep` |

**Axis combinations**

| refused | where | message says "yet" |
|---|---|---|
| `cp > 1` with `ep > 1` | `torchure/config.py:431`, `torchure/core/mesh.py:160` | yes |
| `pp > 1` with `ep > 1` | `torchure/config.py:442` | yes |
| `pp > 1` with an objective other than `AR` | `torchure/config.py:443-445` | no |
| `parallelism: "fsdp"` with `dp_shard == 1` | `torchure/config.py:429-430` | no: use `"ddp"` |
| `mesh.dp` together with `dp_replicate` or `dp_shard` | `torchure/config.py:410-411` | no |
| product of mesh sizes != number of ranks launched | `torchure/config.py:423-425` | no |

**Shape rules**

| refused | where |
|---|---|
| `cp`: `seq_len` not divisible by `2 x cp` (zigzag) or `cp` (contiguous) | `torchure/config.py:433-439` |
| `pp` greater than `model.config.num_layers` | `torchure/config.py:446-448` |
| `global_batch_size` not divisible by `micro_batch_size x data ranks` | `torchure/config.py:450-455` |
| sequence parallel: `seq_len / cp` not divisible by `tp` (`sp_dim: "seq"`) or `micro_batch_size` not divisible by `tp` (`sp_dim: "batch"`) | `torchure/config.py:456-463` |
| `ep` not dividing `model.config.num_experts` | `torchure/config.py:464-467` |

**Feature rules**

| refused | where |
|---|---|
| `doc_mask` with a model that lacks `supports_doc_mask` (Kimi, Inkling2), or with `causal: false` | `torchure/config.py:420-422` |
| `cp.flex` without `mesh.cp > 1` (config), or without CUDA (trainer) | `torchure/config.py:284-285`, `torchure/train/trainer.py:86-88` |
| `data.shuffle_buffer_rows` with `data.replay` | `torchure/config.py:349-350` |
| `data.replay` with a mix, an image source or a conversation source | `torchure/config.py:357-360` |
| token-budgeted eval (`eval.tokens`) on an image or conversation source | `torchure/config.py:337-338` |
| `init_from.hf` for any model but `qwen3_dense` | `torchure/config.py:297-300` |
| `tp.overlap` other than `"none"` without sequence parallel | assertion, `torchure/parallelism/tensor_parallel.py:258` (the trainer passes `"none"` when sp is off, `torchure/train/parallelize.py:244`) |
| context parallel with `objective.config.fused_linear_ce: false` | assertion, `torchure/objectives/autoregressive.py:107` |
| changing the scheduler class on resume with `resume_scheduler: true` | `torchure/train/trainer.py:504-508` |
| resuming the loader onto a different number of data ranks (streaming loader) | `torchure/train/trainer.py:520-524` |

Some of these messages say "not supported yet" (CP + EP and PP + EP in
`config.py`; the plan methods of Kimi and Inkling2 for PP, and of the VLM
and DiT). No implementation of any of them exists at `a18e5e7`.
