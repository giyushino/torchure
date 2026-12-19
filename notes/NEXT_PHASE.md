> **Superseded (2026-12-18):** the current roadmap is [ROADMAP_2027.md](ROADMAP_2027.md). This file is kept as the dated record and is no longer updated.

# Reproducible training and architecture experiments

Authorized December 16, 2026. Development uses GPUs 2 and 3, both H100 NVL
96 GB; GPUs 0 and 1 are occupied. Recheck availability before each launch.
Branch: `research/reproducible-experiments`.

Planning estimate: 2–4 days to the first useful milestone, 2–4 weeks for the
full program, including sustained runs and research iterations. These are
estimates, not measured delivery times. At the previously measured 122k
aggregate tokens/s, 10B tokens alone takes 22.8 hours. Evaluation, compilation,
checkpoints, different batch sizes and architectures add time.

## First milestone

1. Record each launch's resolved configuration, code and software identity,
   tokenizer contents, source manifests, parent checkpoint and effective
   execution options. Keep structured local metrics independently of wandb.
2. Version loader replay metadata; reject changed retained-source geometry
   or identity before restoring cursors. Preserve legacy checkpoint loading.
   Explicitly reject scheduler-class changes during scheduler resume.
3. Support multiple named validation sources, preserving existing single-source
   configs and evaluation RNG isolation. Evaluation must not contaminate
   per-source training-loss statistics.
4. Exercise checkpoint recovery and the recommended two-GPU layouts on NCCL.
5. Run a dense pilot with disjoint training and validation files, then select
   the sustained-run token budget from measured end-to-end throughput.

Exit: validated code, persistent manifests and metrics, a resumable pilot
checkpoint, and a report of actual throughput, validation loss and overhead.

## Following milestones

- Connect pretrained initialization to distributed model layouts; support
  initialization from an existing torchure checkpoint with a fresh optimizer,
  schedule and data stream.
- Add conversation SFT with assistant-token labels and test packing boundaries.
- Export compatible HF weights, model config and tokenizer for supported
  architectures; use an optional external evaluator for downstream tasks.
- Establish a several-billion-token dense reference recipe. Include an
  interruption/resume exercise; report quality versus tokens and GPU-hours.
- Compare dense and looped Qwen with the same tokenizer, data and evaluation.
  Separate fixed-token from fixed-compute comparisons. Investigate variable
  depth and state injection before claiming inference-time scaling benefits.
- Profile the workloads used by these experiments. Measure long-context
  FlexAttention convergence, selective MoE recomputation and memory costs.
  Broader composition needs more than two devices; record that coverage gap.
- Evaluate optional FP8 or optimizer changes against the established quality
  baseline. Adoption requires measured time-to-quality improvement.

## Resource and data constraints

The existing local `smoke_climbmix` corpus contains only about 31M tokens.
It can support system checks but is not a several-billion-token training
corpus. Sustained experiments must use larger sources and record repetition.
Validation must use disjoint files; a different shuffle of the training
source is not a held-out split.

The four existing untracked configuration files and `notes/AUDIT_PROMPT.md`
belong to the workspace owner.

## Development results, December 16

Implemented:

- Per-attempt launch manifests and JSONL metrics with wall-clock timing.
- Configured `cp.flex`, with the existing CLI flag retained as an alias.
- Versioned source replay metadata and tokenizer fingerprints; legacy loading
  remains supported with an explicit limitation notice.
- Dataset and tokenizer revision pinning.
- Scheduler-class resume guard and fresh weight initialization from torchure
  checkpoints or HF Qwen3, including sharded parameter layouts.
- Named held-out evaluation sources and bounded `--stop-after` training.
- Text ChatML SFT rows with assistant-only labels, packing and padding.
- Portable causal-Qwen3 HF export and an optional lm-eval adapter.
- Dense and looped two-H100 recipes with pinned training/validation sources.

Validated so far:

- Two-H100 NCCL CP layout smoke: maximum printed loss difference 0.0008.
  GPipe/1F1B smoke: identical printed losses. These are tiny correctness runs.
- Two-H100 FlexAttention checks: causal/contiguous/zigzag, document/window
  masks and noncausal output/gradient comparisons passed.
- Experiment lifecycle on both CPU and two H100s: named evaluation, local
  records, exact resume, fresh weight initialization and scheduler guard.
- Loader suites: retained-source geometry and same-size file changes rejected;
  legacy replay still reproduces batches; JSONL and Parquet SFT token/label
  expectations passed.
- Local HF import/export: uneven initialization shards match full weights;
  exported weights reproduce the transformers reference logits.
- End-to-end CPU smoke: HF initialization exactly restored a tiny model,
  started with an empty optimizer, trained packed ChatML rows with document
  masking, evaluated, checkpointed and exported trained weights.
  The same HF/SFT run on two pipeline stages matched the single-stage losses.
  This also verifies loading the tied HF embedding into the last stage's head.
- Optional lm-eval adapter executed ARC-Easy on four examples with a tiny
  random model and the pinned Qwen tokenizer. The result is an integration
  check, not a model-quality measurement.

The sustained pilot exposed an existing HTTP header bug before training:
`Reader.get` converted case-insensitive response headers to a plain dict,
so a CDN's lowercase `content-range` broke single-file size discovery.
Preserve the response's header mapping. The local HTTP regression uses a
lowercase header, and the real pinned ClimbMix held-out file now resolves
to 15,968,000,675 bytes.

The first launch was stopped during validation-source initialization to
replace a whole-repository file listing with direct file URLs. The second
failed on the header issue above. Neither produced a checkpoint or logged
a training window.
Pilot logs are in `checkpoints/research-dev/`; research results remain
pending until the corresponding runs finish.

The reference's ClimbMix training files exclude the held-out ClimbMix file.
FineWeb-Edu is an additional evaluation corpus; no text-level cross-corpus
deduplication has been performed.

## Dense pilot

`configs/qwen3_dense_reference_2xh100.json`, `--stop-after 400`, GPUs 2/3.
574,029,824 parameters (the existing approximate 0.6B scratch shape, FFN 2816),
global batch 64, microbatch 8 per GPU, sequence length 4096, bf16 DDP,
plain causal attention. 104,857,600 training positions.

- Elapsed Trainer initialization through final checkpoint: **907.4 s**.
- Median logged throughput over windows ending at steps 30–400:
  **126,002 tokens/s**. Rank-zero peak allocated memory: **55.30 GiB**.
- ClimbMix validation loss: **5.7659 at step 200 → 4.9953 at step 400**.
- FineWeb-Edu validation loss: **6.0287 → 5.1357**.
- A real step-200 checkpoint exported to HF and completed the four-example
  ARC-Easy integration check on CPU. Limited scores are not quality evidence.

This demonstrates learning and the experiment lifecycle, not convergence.
The short run projects about 22 hours of steady training for 10B positions;
budget 24–30 hours with overhead and throughput variation.
Manifest and metrics:
`checkpoints/qwen3_dense_reference_10bt/attempts/81f4f44e7b18476fbf9eeeee466c9d7b/`.
The looped recipe uses the same 28 layer applications, data and token budget;
its quality and actual wall-clock cost still need measurement.

## MFU and throughput check (2026-12-16)

Use 835 TFLOP/s dense BF16 per H100 NVL and aggregate tokens/s. Both
pilots execute the equivalent of 574,029,824 dense parameters (tied head
once, repeated blocks once per application). For this shape the causal
estimate from the [README](../README.md#performance) is
`6 * (574029824 + 28 * 4097 * 2048)` = 4.854 GFLOP/token.
The old full-square formula credited masked pairs, overstating MFU by
about 29% relative on this shape without changing measured throughput.

| DDP2 run | Median tok/s | Causal MFU |
|---|---:|---:|
| Dense pilot | 126,002 | 36.6% |
| Dense continuation | 125,705 | 36.5% |
| Looped pilot | 127,995 | 37.2% |

Drop the first two train windows per attempt. The continuation (attempt
`186623fdcb8644269a1d0cd0f05afe5d`, windows ending at 440-2860) has
243 windows. Total positions / logged training time is 123,921 tok/s.
28 of 31 windows below 120k end within 10 steps of an `epoch/data`
change. Outside those boundary neighborhoods the time-weighted rate is
125,550 tok/s. Check per-rank loader wait times before attributing
causality; eliminating this entire gap would recover only about 1.3%.
The earlier DDP2 result in `H100_TRAINING_LOG.md` was 122,619 tok/s
(micro 4, no accumulation, local data), not a matched A/B.

GPU 2 was occupied. On GPU 3 alone, using `qwen3_dense_climbmix.json`
with local `data/smoke_climbmix`, global batch 32, micro 8 (same four
microbatches per rank), log every 2, `--steps 18 --warmup-steps 6`:
69,328 tok/s, 40.3% causal MFU. Last 80 busy samples at 250 ms intervals:
395 W mean, 1179 MHz mean SM clock, software power cap active in all,
hardware thermal slowdown in none. This is not telemetry from the pilots.
In a separate compiled synthetic microbatch profile, cuDNN attention
backward and forward main kernels took 111 and 36 ms respectively.
Benchmark attention forward **and backward** first; compare full training
steps and gradient parity before changing backends. The single-GPU result
cannot isolate DDP overhead from input, clock or device differences.

## Validation coverage

All 32 CPU trainer scenarios have passed across the full matrix run and
the targeted pipeline rerun, including 16-rank composition. The first
matrix run exposed two test helpers that assumed every run-directory
entry was a numeric checkpoint; they now skip the new `attempts` directory.
The targeted rerun exercised all pipeline scenarios and both same-stage
and pipeline-to-DDP resume. Checkpointer, sharded checkpoint, SIGTERM,
config, loader, HF import/export and experimental-architecture suites passed.
The SIGTERM test resumed with a maximum printed loss difference of 0.0000.

The real pilot's step-400 checkpoint also resumed on both DDP2 and FSDP2
for the same ten steps, with the saved optimizer, schedule and data cursor.
Mean training loss differed by **3.8e-7**; validation losses differed by at
most **6.9e-5**. FSDP peak allocated memory was **49.55 GiB** versus DDP's
55.30 GiB. These ten-step launches include compilation and do not establish
a throughput comparison.

The matched looped model has **275,139,584 parameters**, with 2 prelude,
4 shared core layers applied six times, and 2 coda layers. Both models
therefore execute 28 layer applications per token.

## Queued continuation

After the above checks, a sequential GPU job was launched on devices 2/3:

1. Looped reference, `--stop-after 400`, fresh initialization.
2. Dense reference, resume from step 410 through the configured 10B-position
   budget (step 38147), conditional on the looped pilot exiting successfully.

Logs: `checkpoints/research-dev/looped-pilot.log` and
`checkpoints/research-dev/dense-10bt.log`. The shell process is `f4a628`
in the development session. The looped attempt is
`dd2a3d4ae6f548a2819fae5ac182bbe4`, built from commit `5424068`.
It completed its first ten training steps; later results remain pending.
Check the running processes before starting another job on these GPUs.

All three default evaluator tasks (HellaSwag, PIQA and ARC-Easy) also
completed four-example integration checks with the tiny exported model.
These results are not benchmark scores.
