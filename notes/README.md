# notes/

The dated lab notebook: work logs, benchmark write-ups and plans, in the
order they happened. These files record what was true and what was measured
when they were written. Many contain status blocks that later work made
stale, and they are not edited to keep up.

For current documentation use [`docs/`](../docs/README.md). Where a note and
the code disagree, the code is right.

Conventions from 2026-12-18 on: add new dated entries or new files; do not
rewrite old entries in place; when a note is replaced, add a one-line banner
at its top pointing to the replacement and a "superseded by" entry here.

"Dates" below are the first and last commit that touched the file, with the
date the content itself states where that is more precise.

## Plans and roadmaps

| file | dates | what it is | superseded by |
|---|---|---|---|
| [ROADMAP_2027.md](ROADMAP_2027.md) | 2026-12-18 | the current roadmap: state of the tree at `a18e5e7`, tracks A to E, order of work | current |
| [ROADMAP.md](ROADMAP.md) | 2026-07-14 to 12-16 | the original phase 0-8 roadmap with layered status updates; its "current state (2026-11-09)" table sits above December entries | [ROADMAP_2027.md](ROADMAP_2027.md) |
| [NEXT_PHASE.md](NEXT_PHASE.md) | 2026-12-16 | the December 16 experiment program: run records, SFT, export, the 2x H100 dense and looped pilots and their numbers | [ROADMAP_2027.md](ROADMAP_2027.md) for the plan; still the source for the pilot results |
| [FSDP2_SCOPE.md](FSDP2_SCOPE.md) | 2026-08-06 | pre-implementation checklist for FSDP2 (roadmap phase 2); no code existed yet | `torchure/parallelism/fsdp2.py` docstring, [docs/architecture.md](../docs/architecture.md), [FSDP2_H100.md](FSDP2_H100.md) |

## Code walkthroughs and reviews

| file | dates | what it is | superseded by |
|---|---|---|---|
| [DEEP_DIVE.md](DEEP_DIVE.md) | 2026-11-21 to 12-11 | 2,800-line walk through the whole codebase as of `0fe628d` (11-21). Predates context and pipeline parallel, `train/parallelize.py`, `models/dense.py`, replay and run records; a banner at its top lists what moved | [docs/architecture.md](../docs/architecture.md) for the overview; still the most detailed account of the loader, Kimi and the fused loss |
| [torchure_deep_dive.html](torchure_deep_dive.html) | 2026-12-04 to 12-16 | illustrated HTML version of the deep dive | - |
| [quiz.html](quiz.html) | 2026-12-05 to 12-16 | self-test questions on the codebase (HTML) | - |
| [fused_linear_ce.html](fused_linear_ce.html) | 2026-12-04 | illustrated explanation of the fused linear + cross-entropy loss (HTML) | - |
| [AUDIT.md](AUDIT.md) | 2026-12-11 | correctness audit from `5c4d486`: ten fixed issues and five open findings (A to E). Findings A to D have since been addressed in code, and the leads under E were followed up in DESIGN_LOG and H100_TRAINING_LOG | [DESIGN_LOG.md](DESIGN_LOG.md) for the follow-up |
| [AUDIT_PROMPT.md](AUDIT_PROMPT.md) | 2026-12-16 | a standing prompt for auditing the repo | - |
| [DESIGN_LOG.md](DESIGN_LOG.md) | 2026-12-11 | follow-up to the audit: `parallelize.py`, shared `DenseDecoder`, checkpoint layout extraction, selective shard loading, KV cache, `tests/bench_train.py`. CPU measurements only | - |
| [CI_ROUNDING.md](CI_ROUNDING.md) | 2026-12-28 | why `looped_depth`, `context_parallel` and `pipeline_parallel` failed only on CI: CPU rounding amplified by Adam's eps; the eps sweep with deliberate sync bugs | current |

## Change logs

| file | dates | what it is | superseded by |
|---|---|---|---|
| [CHANGES.md](CHANGES.md) | 2026-07-14 to 12-16 | optimization log by round (1 and 2 in July, the 07-30 benchmark-methodology entry on power-cap drift, round 3 on 11-21, round 4 on 12-04, the 12-08 first GPU run of CP and PP). The source for benchmark discipline | appended to, not superseded; root `CHANGELOG.md` for release-level changes |
| [DEV_LOG.md](DEV_LOG.md) | 2026-07-14 to 07-27 | short dated entries from June and July (single-GPU bring-up) | [CHANGES.md](CHANGES.md) from late July |
| [OLD_README.md](OLD_README.md) | 2026-06-13 to 07-30 | the README as of July, with the full early throughput tables (A40, A6000) | [README.md](../README.md) |

## GPU measurements

What these add up to is tabulated in
[docs/gpu-status.md](../docs/gpu-status.md).

| file | dates | what it is | superseded by |
|---|---|---|---|
| [DDP.md](DDP.md) | 2026-07-26 to 07-30 | DDP work log on 8x A40 (no NVLink): bucketing, `NCCL_P2P_LEVEL`, 1/2/4/8-GPU scaling. Carries its own "stale" banner about a removed `overlap` knob | `torchure/parallelism/data_parallel.py` docstring for the design |
| [A6000_DDP.md](A6000_DDP.md) | 2026-07-31 to 12-16 | the first full run: 16,000 steps, 2.10B tokens on 8x A6000 (07-30 to 07-31) | - |
| [H100_DDP.md](H100_DDP.md) | 2026-07-31 | the 42,000-step, 5.5B-token DDP run on 4x H100 NVL (07-30 to 07-31). Its remark that `train()` has no save at the end is no longer true | - |
| [FSDP2_H100.md](FSDP2_H100.md) | 2026-10-09 to 12-16 | FSDP2 against DDP on 4x H100 NVL and the model-size ceiling (0.57B to 14B), torch 2.10 + CUDA 12.8. Its "what would move the ceiling" list predates meta-device init and FSDP under activation checkpointing, both since built | throughput numbers by [TORCHTITAN_COMPARE.md](TORCHTITAN_COMPARE.md) (CUDA 13); the memory analysis stands |
| [TP_H100.md](TP_H100.md) | 2026-11-19 to 12-16 (runs 11-12) | tensor parallel on 4x H100 NVL: layouts, `sp_dim`, overlap modes, and the open `collective_matmul` hang | - |
| [KIMI_MOE_H100.md](KIMI_MOE_H100.md) | 2026-11-19 (runs 11-18) | Kimi K3.1 4B on 4x H100 NVL: KDA optimization, FSDP x EP, router balancing, SIGTERM and resume | Kimi throughput partly by [H100_TRAINING_LOG.md](H100_TRAINING_LOG.md) |
| [TORCHTITAN_COMPARE.md](TORCHTITAN_COMPARE.md) | 2026-11-19 to 12-16 | comparison with torchtitan on 4x H100 NVL, the CUDA 12 vs 13 finding, document-masking throughput. The README's headline table comes from here | - |
| [H100_SXM.md](H100_SXM.md) | 2026-12-16 (numbers from the README of 10-12) | DDP / FSDP / HSDP scaling on 8 and 16 H100 SXM with recomputed MFU | - |
| [H100_TRAINING_LOG.md](H100_TRAINING_LOG.md) | 2026-12-12 | hot-path work on 2x H100 NVL: `--flex-cp`, Kimi scan backward, EP dispatch (reverted), DDP profile | - |
| [EXPERIMENTAL_ARCHS.md](EXPERIMENTAL_ARCHS.md) | 2026-11-19 to 12-08 | masked diffusion, looped, VLM and DiT: design, CPU checks, 1- and 4-GPU smoke numbers. Two "open problems" are stale: `eval_ppl` now reports the diffusion bound, and CP exists | - |

## Data loading

| file | dates | what it is | superseded by |
|---|---|---|---|
| [DATA_LOADING.md](DATA_LOADING.md) | 2026-10-09 to 12-17 | the streaming loader's design, the rolling shuffle (12-17), loader throughput | [docs/data.md](../docs/data.md) for usage |
| [DATA_MIXING.md](DATA_MIXING.md) | 2026-11-19 to 12-08 | weighted mixes: the per-step plan, credit rounding, GPU check | [docs/data.md](../docs/data.md) for usage |
| [DATALOADER_BENCHMARK.md](DATALOADER_BENCHMARK.md) | 2026-11-22 | loader-only throughput against torch DataLoader, grain and zephon (CPU) | - |
| [SFT_H100.md](SFT_H100.md) | 2026-12-27 | Qwen3-0.6B-Base SFT on Dolci, 2x H100 NVL: DDP vs FSDP loss and throughput, loader stall fixed with `data.workers` | current |
| [EVAL_INPUT_BENCHMARK.md](EVAL_INPUT_BENCHMARK.md) | 2026-12-04 | A/B of eval and packed-text input staging | - |
| [REPLAY.md](REPLAY.md) | 2026-12-17 | fixed-token replay: semantics, multi-shard sampling, validation split, verification | [docs/data.md](../docs/data.md) for usage |
| [FABLE_REPLAY_DISCUSSION.md](FABLE_REPLAY_DISCUSSION.md) | 2026-12-17 | a design exchange on small-pool replay; nothing in it was implemented or measured | [REPLAY.md](REPLAY.md) for what was built |
| [ORDERING_STUDY.md](ORDERING_STUDY.md), [ordering_study/](ordering_study/) | 2026-12-18 | the row-ordering study (12 runs at 297M, 36 at 13M, 3 seeds per arm) with its scripts, plots and result tables | current |
