# Roadmap, from 2026-12-18

Successor to [ROADMAP.md](ROADMAP.md) (phases 0-8, now historical) and
[NEXT_PHASE.md](NEXT_PHASE.md) (the December 16 experiment program). Written
from a survey of the tree at `a18e5e7` plus the uncommitted work on `main`.

Where a claim below was checked directly on 12/18 it says **(checked)**.
Everything else is carried over from the notes it cites and was not re-run.

The short version: the parallelism engines, checkpointing and loader are
built and CPU-tested in every composition. What is missing is not features.
It is (1) one finished training run that proves the stack end to end,
(2) GPU evidence for about half of what the README lists, (3) a handful of
measured performance leads nobody has had idle hardware to chase, and
(4) the packaging and documentation that would let someone other than the
author use it. The tracks below are in that order on purpose.

## 0. Where things stand

**Built and CPU-verified (CI, gloo):** mesh and collectives, DDP, FSDP2 /
HSDP, TP + SP, CP (ring), EP, PP (GPipe, 1F1B), the 16-rank 4D composition
through the real trainer, sharded async checkpoints with resharding resume,
SIGTERM checkpointing, streaming / mixture / replay / rolling-shuffle
loader, SFT with chat templates, HF import and export (Qwen3 only), KV cache,
lm-eval adapter, run manifests and JSONL metrics.

**Measured on GPUs:** DDP, FSDP, HSDP and TP throughput on 4x H100 NVL and
2x8 H100 SXM; 35-42% causal MFU for dense Qwen3; ahead of torchtitan by
8-14% on the three matched cells in the README. CP and PP: tiny-model
correctness on 2 GPUs only.

**State of runs and the working tree (checked 12/18):**

| item | state |
|---|---|
| dense reference, `qwen3_dense_reference_10bt` | stopped at step 2860 of 38147 (7.5%). torchrun received SIGTERM 12/16 22:56; last checkpoint 2860. eval at 2800: ClimbMix 3.596, FineWeb-Edu 3.625 |
| looped reference, `looped_qwen3_reference_10bt` | 400-step pilot only (4.915 / 5.014) |
| `kimi_k31_4b_1p25bt_h100`, `inkling2_mini_2b_1p25bt_h100` | 20 logged steps each, no checkpoint. 3.96k and 4.58k tok/s on one GPU (57-66 s/step). At that rate 1.25B tokens is 76-88 hours per run |
| ordering study, `checkpoints/ordering-9h/RESULTS.md` | complete (12 large, 36 small runs). Not written up in `notes/`; lives only under `checkpoints/`, which is gitignored |
| Muon (`optimizer/muon.py`, `tests/muon.py`, builder + trainer + CI edits) | uncommitted. `tests/muon.py` passes on CPU, ruff clean |
| `core/collective.py`, `checkpoint/layout.py` | uncommitted edits that appeared during this survey: async uneven `all_to_all` and a `ShardLayout.axes` field (looks like EP overlap work, see B6). Untested as far as this document knows |
| `optimizer/hyperball.py` | uncommitted empty stub (`__init__` is `pass`) |
| 5 configs (`inkling2_..._1p25bt`, `kimi_..._1p25bt`, `..._a6000_rolling`, `..._replay_eval`, `..._replay_mixed_25m`) | untracked, although the README already links three of them |
| GPUs | 0 and 1 busy (~80 GiB each), 2 and 3 idle |

## 1. Before anything else (hours, not days)

These protect work that already exists.

1. **Commit Muon.** It is tested and wired into CI; only `git add` is
   missing. Leave `hyperball.py` out of that commit or delete it: an
   importable optimizer whose constructor does nothing is a trap.
2. **Commit the five configs**, or remove the README links to them. Today
   a fresh clone has a README pointing at files that are not in the repo.
3. **Move the ordering study into `notes/`.** `RESULTS.md`, the plots and
   the scripts that made them. It is the only completed multi-seed
   experiment in the repo and it informs loader defaults (within-shard
   shuffle beat original order by 0.077 nats at half-budget dev and beat
   global shuffle by 0.103 on final test across 3 seeds; rolling was 0.011
   worse than within). State what default follows from it, or that none does.
4. **Prune `checkpoints/`.** 70+ run directories, mostly `bench_*` and
   `dbg_*` from November. Decide what is evidence (keep the manifest and
   metrics, drop weights) and what is scratch. Needs a human decision per
   directory; nothing here should be deleted blind.
5. **Add `AGENTS.md`** with the facts every session rediscovers: use
   `uv run --no-sync`, hide CUDA for CPU suites, check `nvidia-smi` before
   launching, the CI list is the test list, ruff is pinned at 0.14.0.
6. **Delete merged branches.** 12 local, 8 remote; most are landed.

## 2. Track A: one finished run

Nothing else on this list matters as much. The repo's claim is "trains
0.6B-7B models"; the longest run on record is 7.5% of a 0.6B schedule.
A stack that has never run to completion has unknown failure modes at
hour 10, at the final decay step, and at the last checkpoint.

**A1. Finish the dense 10B-token reference.** Resume from 2860 on GPUs 2/3
(`resume: "auto"` is already set). About 20 hours at 126k tok/s.
- Run it under something that survives the session (tmux alone was not
  enough last time; find out what sent the SIGTERM first).
- Exit: reaches step 38147, final checkpoint loads, loss curve has no
  discontinuity at 2860 or at any later resume, `metrics.jsonl` is complete.

**A2. Force a mid-run failure deliberately.** Kill one rank with SIGKILL
(not SIGTERM) once, and resume on FSDP instead of DDP once. The 10-step
probes in NEXT_PHASE show this works at step 400; do it at step 20k with a
warm optimizer and a rolled-over data epoch.

**A3. Evaluate the result against a known number.** Export to HF, run the
full HellaSwag / PIQA / ARC-Easy suites (so far only 4-example integration
checks), and compare validation loss with a published 0.6B-class model
trained on a similar budget. Without an external anchor there is no way to
tell a correct trainer from one that is subtly 5% worse.
- Also load `Qwen/Qwen3-0.6B` through `hf_import` and run the same eval, to
  calibrate the evaluator itself.

**A4. Looped vs dense, finished.** Same budget, same data, both to
completion. Report fixed-token and fixed-wall-clock separately. This was
the stated research question on 12/16 and has a 400-step answer.

**A5. Kimi and Inkling2 at 1.25B tokens, after B3.** Do not launch these at
4k tok/s. See Track B.

**A6. One SFT run with a measured outcome.** `qwen3_sft_dolci.json` from
pretrained Qwen3-0.6B, evaluated before and after on a held-out tool-use or
instruction set. The pipeline is tested for token and label correctness;
no run shows it improves a model.

Exit for the track: a table in the README with model, tokens, GPU-hours,
final validation loss, three downstream scores, and the commit that produced
it. That table is what makes the repo credible.

## 3. Track B: faster

Ordered by expected payoff per unit of work. Each needs an interleaved A/B
on idle GPUs (`tests/bench_train.py --compare`, 5 repeats), per the
power-cap methodology in CHANGES.md. Sequential single runs have misled
this project before.

**B1. Attention backward.** In the 12/16 dense DDP profile the cuDNN
attention backward kernel is 55.4 ms and forward 19.5 ms of a 261 ms step:
29% of the step in two kernels. Disabling cuDNN SDPA was neutral. Untried:
- FlexAttention with a causal block mask for the plain-causal path (it is
  already the doc-mask path, and doc masking was +11-12% at 0.6B, which
  suggests the plain path is the slow one);
- treating `doc_mask: true` as the default for packed short-document data
  and saying so, since it is both faster and arguably more correct.
- Exit: either a >3% steady-state win with gradient parity, or a note that
  closes the question with numbers.

**B2. MFU ceiling at 0.6B.** 35% at 0.6B versus 42% at 4B says the small
model is overhead-bound, not kernel-bound. Candidates, none measured:
CUDA graphs for dense DDP (needs stable input storage from the prefetcher,
per DESIGN_LOG), larger micro batch with the fused CE chunk retuned,
`compile_mode` beyond default (+2% opt-in since round 1, never revisited on
H100). Round 3's bf16 residual stream and fp32-probs-free fused CE are on
by default and still have no A/B number. Get those two numbers first.

**B3. Kimi and Inkling2 throughput.** The 1.25bt configs run `compile:
false` with micro batch 4 on one GPU and get ~4k tok/s. The November Kimi
work reached 19.3k on 4 GPUs (4.8k/GPU) with compiled `_kda_intra`, so
single-GPU 4k may be near the current ceiling, which is 3x below dense 4B
per GPU. Profile both models again at the configs actually being launched,
find out why compile is off (if it is a compile failure, that is the bug),
and measure selective recomputation (`checkpoint_kda`) memory, which is
still listed as unknown.
- Exit: a per-component time table for each model and either a 1.5x win or
  a written reason these architectures cost what they cost.

**B4. FSDP small-batch communication.** At 16 GPUs FSDP micro 1 on 4B is
18.4% MFU versus 38.1% at micro 4, and HSDP trails FSDP at every size.
This is the per-parameter collective count (~11 per block). The flat
per-unit buffer has been deferred three times pending a profile on an idle
multi-node box. `fsdp.reshard_after_forward: false` is implemented and
unmeasured; measure it first since it is free.

**B5. CP kernel.** `--flex-cp` ships fused ring blocks. Missing: any
throughput number at the 0.6B / seq 16384 config, long-context convergence
against the reference kernel, and FSDP+CP or PP+CP on GPUs at all.

**B6. EP host syncs.** Two `.tolist()` calls and an unsized
`repeat_interleave` per dispatch. One attempt was reverted
(H100_TRAINING_LOG). Low priority unless B3's profile points here.

**B7. FP8 / torchao.** Listed as a stretch since July. Only worth starting
after A1 gives a quality baseline to hold it against.

**B8. Startup time.** 80 s from launch to step 0 in the reference run
(checked in `metrics.jsonl`). Hub listing and parquet footers are read per
rank; `new_group` builds 68 groups where 52 are distinct on the 4D mesh. A
shared metadata cache would fix the first; the second needs NCCL timing.
Matters for iteration speed more than for long runs.

**B9. A benchmark that regenerates the README tables.** Roadmap item P-5
from July, still open. Every performance table in the README was produced
by hand on hardware that is no longer attached (SXM, B300; the Modal
launcher is not in the checkout). One script, one JSON output, one commit
hash per table.

## 4. Track C: GPU evidence and correctness debt

CI is CPU-only and fp32. That is the right default, and it means bf16,
NCCL ordering and real concurrency are covered only by whatever was run by
hand. Known gaps:

| gap | source | what closes it |
|---|---|---|
| TP `collective_matmul` hangs at 4B under FSDP 2 x TP 2, `sp_dim: seq` | TP_H100.md, reproduced twice 11/12, never revisited | reproduce with `TORCH_NCCL_TRACE_BUFFER`; either fix the enqueue order or have `config.validate` reject the combination |
| CP and PP at real model size | CHANGES round 4 follow-up | run the two `_cp_h100` / `_pp_h100` configs; record throughput, PP bubble, ring overlap |
| CP or PP with dp > 1, FSDP or TP, on GPUs | same | the 2-GPU box cannot; needs 4 idle GPUs |
| `tests/fused_linear_ce.py` and `tests/flex_cp.py` are not in CI | ci.yml | a self-hosted GPU runner, or a `make gpu-check` that runs both plus `bench_train.py --smoke` and is required before a perf commit |
| experimental archs under FSDP / TP on GPUs | EXPERIMENTAL_ARCHS.md | one 20-step run each |
| sharded checkpoints on a shared filesystem across nodes | ROADMAP debt list | one multi-node save and reshard; measure the all-shard mmap cost noted in AUDIT E |
| PP x TP / CP / FSDP at the engine level | CHANGES round 4 | grad-by-grad tests; today only the trainer's 4-decimal loss check covers them |
| TP replicas drift between checkpoints | ROADMAP 12/04 | `TP.resync` prints drift at checkpoints; log it as a metric and alarm on nonzero |
| SIGTERM grace versus `log_every` x step time | ROADMAP debt list | with 60 s steps (Kimi) the default check interval exceeds torchrun's grace period. Make the check interval time-based |
| spawn data workers ignore SIGTERM | ROADMAP 11/19 | verify no orphans after a preempted VLM run |

Also worth one pass: the validator still refuses CP+EP, PP+EP and PP with a
non-AR objective. Either implement or document as permanent; "not supported
yet" in an error message is a promise.

## 5. Track D: usable by someone else

**D1. Installation.** `requires-python = "==3.14.*"`, `torch==2.14.1` from
the cu132 index, driver >= 580. Each is defensible and together they
exclude most machines. Find the real floor (3.12 is likely fine: check for
3.13+/3.14-only syntax), relax the torch pin to a tested range, and make
the CUDA index an extra or a documented one-liner rather than a block the
user must delete from `pyproject.toml`.

**D2. Entry points.** Everything is `uv run -m torchure.x.y --config ...`.
Add `[project.scripts]`: `torchure train | eval | chat | export | import`.
Small, and it is the difference between a library and a directory.

**D3. Config reference.** Configs are JSON with inheritance and a 467-line
validator, and the only documentation is prose in the README plus reading
`config.py`. Generate a reference (key, type, default, meaning) from the
defaults in `config.py` so it cannot drift. Add `torchure config --resolve`
to print the merged config and the derived values (accumulation steps,
tokens per step, total tokens, mesh).

**D4. Fewer configs.** 43 files, many hardware-specific
(`_h100`, `_a6000`). Split into `configs/examples/` (the 8-10 the README
table names, each known to run) and `configs/experiments/`. Add a CI step
that validates every config file against the validator, so examples cannot
rot.

**D5. Model coverage of the import/export path.** `init_from.hf` and HF
export are Qwen3-only (checked: no other model appears in `hf_import.py` or
`hf_export.py`). Llama 3 has no pretrained loading at all, so it has never
been logit-checked against `transformers`. Add Llama 3.2 1B import: it is
the strongest available correctness test for that model and makes "fine-tune
a model you already have" real for two families.

**D6. Inference.** `chat.py` is temperature + top-k text continuation; the
KV cache is unsharded causal Qwen3 / Llama 3 only. Non-goals say no
serving, which is right. What is still needed for evaluation: chat-template
generation for SFT checkpoints, top-p, batched generation, a stop-token
list. Otherwise people will export to HF for every sample.

**D7. Launching.** There is no `scripts/` directory; ROADMAP T3 (torchrun
launchers, NCCL env defaults, multi-node rendezvous, hang debugging notes)
never landed, and the Modal launcher behind the B300 numbers is not in the
repo. Add a single-node launcher, a two-node example, and a Slurm template.
Document the SIGTERM contract for preemptible queues.

**D8. Errors and observability.**
- a preflight (`--dry-run`) that builds the mesh and model on meta, opens
  the data sources, prints memory and throughput estimates, and exits;
- loss-spike and NaN detection with an automatic checkpoint (T1, open);
- MFU in the training log, now that the FLOP formula is settled;
- replace `@debug_time` with a real profiler wrapper (the TODO at the top
  of `trainer.py`).

**D9. Tests as a suite.** Standalone scripts are a reasonable choice here
(each spawns its own process group). Add one runner that executes the CI
list locally with distinct ports and prints a summary, so "run the tests"
is one command instead of reading `ci.yml`. The trainer suite takes ~15
minutes; mark a 2-minute subset for pre-commit use.

**D10. Versioning.** `0.1.0`, no tags, no changelog a user could read
(CHANGES.md is an optimization log). Checkpoint and loader-state formats
are versioned internally; write down the compatibility promise, tag a
release after A1, and state which legacy formats still load.

## 6. Track E: data

1. **Mesh-independent loader position.** Resuming on a different dp size
   needs `resume_dataloader: false`, which reseeds and can repeat data.
   Replay already has topology-independent positions; streaming does not.
   A global row counter over a rank-independent block order closes it. This
   is the last piece that keeps "resume on a different number of GPUs" from
   being exact for the default loader.
2. **Shared startup metadata.** Hub listing and parquet footers are fetched
   by every rank at every start (see B8). Rank 0 fetches, writes a manifest,
   others read it.
3. **Replay and token-budgeted eval for conversation sources.** Both are
   plain-text only today, so SFT has no fixed-budget data-efficiency path.
4. **Compressed JSONL is one block per file.** Resume refetches up to a
   whole file; a window holds whole files. Indexed zstd frames or a
   documented recommendation to re-shard.
5. **Offline tokenize + global shuffle,** as an option, for corpora that
   fit on disk. DATA_LOADING already names this as the fix for
   window-boundary distribution shift; the ordering study gives the
   motivation.
6. **Per-rank loader wait time in metrics.** 28 of 31 slow windows in the
   continuation sit within 10 steps of an epoch boundary; the cause was
   never attributed because the metric does not exist.
7. **VLM data:** one image per row with ~45% padding. Pack captions.
8. **Dedup between train and eval corpora.** The reference config evaluates
   on FineWeb-Edu with no text-level check against ClimbMix.

## 7. Track F: models

Lower priority than A-E. The experimental architectures are breadth; what
the repo lacks is depth on any one of them.

- **Pick which experimental models stay.** Masked diffusion, looped, VLM,
  DiT, Kimi, Inkling2: six architectures, none trained to a result. Each
  costs maintenance in every engine (`tp_plan` / `cp_plan` / `pp_plan`, six
  `NotImplementedError` sites today). Keep the ones with a planned
  experiment; move the rest to a branch.
- **Looped:** random-depth training and state injection, without which
  more loops at inference is not expected to help (EXPERIMENTAL_ARCHS).
- **VLM:** pretrained SigLIP and Qwen3 loading; the shuffled-image control
  that would show the model uses the image; vision blocks as FSDP units.
- **Diffusion LM:** bidirectional document masking, Monte Carlo ELBO over
  t for eval (currently one noise level per row), CP with contiguous layout.
- **Muon:** tested on CPU DDP only, and it refuses FSDP and TP by design
  (a shard of a matrix cannot be orthogonalized). A quality A/B against
  AdamW on the A1 recipe decides whether an FSDP-compatible version
  (gather, orthogonalize, re-shard, per unit) is worth building.
- **Kimi / Inkling2 under CP and PP:** refused today for structural
  reasons. Leave refused unless a run needs them.

## 8. Documentation

`notes/` is 8,700 lines in 26 files, and much of it is dated status blocks
layered on older text; ROADMAP.md's state table says "current state
(2026-11-09)" above entries from December. It is a good lab notebook and a
poor manual.

- `docs/`: architecture overview (distilled from DEEP_DIVE), config
  reference (D3), "add a model" guide (the `blocks` contract and the three
  plan methods), "add a parallelism" guide, operations (launch, resume,
  preemption, debugging hangs).
- `notes/`: keep as the dated log; add an index with one line per file and
  a "superseded by" pointer where applicable. Stop editing old entries in
  place.
- README: 427 lines. Move SFT, run records and the replay paragraphs to
  docs; keep quick start, the feature table, one results table (from A),
  one performance table.
- A page that says plainly what has run on GPUs and what has not. Half of
  it is the table in section 4.

## 9. Order of work

```
now      1 (housekeeping) ──► A1 dense run (20 h, GPUs 2/3, unattended)
                                   │
while A1 runs (CPU only)           ├─ D1 D2 D3 D4 D9   packaging, config reference, runner
                                   ├─ E1 E2            loader position, metadata cache
                                   └─ 8                docs skeleton
A1 done  A2 A3 ──► tag v0.2 ──► A4 looped
idle GPUs, short jobs              B1 B2 (dense kernels) ─► B3 (Kimi / Inkling) ─► A5
                                   C: TP hang, CP/PP real configs, GPU check script
4+ idle GPUs                       B4 B5, C compositions, B9 benchmark regeneration
later                              A6 SFT result, D5 Llama import, F, B7 FP8
```

Rough sizing, not estimates of delivery: section 1 is an afternoon; the
CPU-only block is one to two weeks; Track A is bounded by GPU-hours
(~20 h dense, ~20 h looped, 3+ days each for Kimi and Inkling2 at today's
speed); B and C are bounded by access to idle hardware, which has been the
binding constraint since November.

## 10. What I would not do

- More architectures or more parallelism modes before A1 and A3 are done.
- Flat-buffer FSDP, EP sync removal or CUDA graphs without a profile that
  names them. All three have been considered and deferred on evidence; the
  evidence has not changed.
- Op-dispatching DTensor, elastic world sizes, fault-tolerant collectives,
  serving. The original non-goals still hold.
- Rewriting the notes. Index them and write new docs beside them.

## 11. Open questions for the owner

1. What sent SIGTERM to the dense run on 12/16 22:56? If it was a person
   freeing GPUs, A1 needs an agreed reservation.
2. Is the audience learners or people training models? It changes D: for
   learners, docs and the deep dive matter most; for users, D1, D5 and A3.
3. Which hardware will be attached? Everything multi-node in the README
   came from machines that are gone, and B4 / B9 cannot be done on 2 GPUs.
4. Is Hyperball planned? If so it needs a design note; if not, remove the
   stub.
