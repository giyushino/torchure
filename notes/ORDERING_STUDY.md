# Ordering study: how training rows are shuffled across repeated passes

Run 2026-12-18 (08:42 to 13:30 UTC), written up the same day. The study was
run from the gitignored `checkpoints/ordering-9h/` directory; this note and
[`ordering_study/`](ordering_study/) bring its scripts, plots and result
tables into the repo. The original machine-generated report is
[`ordering_study/RESULTS.md`](ordering_study/RESULTS.md) and the original
method notes are
[`ordering_study/ORIGINAL_README.md`](ordering_study/ORIGINAL_README.md).
Everything in this write-up was re-derived from those files, the scripts and
the per-run `result.json` / `events.json` files; where a number is not in
`RESULTS.md` it says so.

It is the only completed multi-seed experiment in the repo.

## Summary

A 297M-parameter model was trained for 8 passes over the same 50M tokens
under four row orders, 3 seeds each.

- Every arm overfit: full-dev loss bottomed out at pass 4 to 6 and rose
  afterwards. Which order "wins" depends on where you stop.
- **Stopping at the best dev pass**, shuffling rows within each pass was
  best: test loss 3.521, against 3.550 for document-order rows, 3.552 for a
  rolling buffer and 3.651 for rows permuted across all passes.
- **At the end of the fixed 8-pass schedule**, document order was best
  (3.599) and within-pass shuffling was 0.051 worse (3.649).
- Permuting rows **across** passes was worst on every metric: 0.09 to 0.10
  behind the next-worst arm on best dev and on both test numbers.
- All paired differences quoted below have the same sign in all three
  seeds. Three seeds is still three seeds.

What follows for the loader: **no default changes.** The study supports
keeping epoch boundaries intact (both loaders already do) and does not
answer the question `data.shuffle_buffer_rows` exists for. See
[Implications](#what-this-implies-for-loader-defaults).

## Question

When a fixed pool of text is replayed for several passes, how much does the
order of the packed training rows matter, and which of the orders the
loader can produce is best? Three sub-questions:

1. Is shuffling whole documents and then serving packed rows in order
   enough, or should rows be shuffled too?
2. Should the shuffle respect pass boundaries, or mix rows from all passes?
3. Is a bounded rolling buffer as good as a full within-pass shuffle?

## Method

Scripts are in [`ordering_study/`](ordering_study/). Two model sizes were
run; they differ in much more than size (sequence length, token budget,
schedule, batch size), so they are two experiments, not a size ablation.

### 297M arm (`large/run_large.py`, on top of `large/starved/run.py`)

| | |
|---|---|
| model | `torchure.models.llama3.Llama3`: 18 layers, width 1024, 16 heads (no GQA), FFN 2816, vocab 32,000, RoPE base 10,000. 296,784,896 parameters (asserted in the script) |
| data | 50,000,000 tokens of DCLM-baseline (revision `a3b142c`), Llama-2 tokenizer, 12.5M tokens from each of 4 randomly chosen shards, exact-duplicate documents dropped; 36,418 documents. Dev and test: 1,048,577 tokens each (256 rows), each from its own separate shard. Recipe: `large/starved/prepare.py` |
| rows | each pass, documents are shuffled with `default_rng(seed + pass)` and packed into 12,208 rows of 4,096 tokens. The last row of a pass is partly padding with ignored labels |
| schedule | 8 passes, 6,104 optimizer steps, 400M token positions. Batch 16 rows (65,536 tokens), 2 microbatches of 8 |
| optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1, peak LR 1e-3, 1% linear warmup then cosine to zero over all 8 passes, grad clip 1.0, bf16 autocast, fused linear + cross-entropy |
| evaluation | full dev after every pass (763 steps); full test at the end and at the best-dev checkpoint. Loss is nats per token |
| seeds | 42, 43, 44. Within a seed every arm has the same initial weights (the script checks the SHA-256 of the init) and the same eight document permutations |
| cost | about 45.6 minutes per run on one GPU; 12 runs on GPUs 2 and 3 of the dev box |

This harness is **not** the torchure trainer. It uses torchure's Llama 3
model and fused loss from a frozen copy of the code (`81c36d3`) with its own
loop, schedule, data handling and checkpoints. Nothing in it exercises
`MixtureLoader`, `ReplayLoader`, DDP or the checkpointer.

The four orders (`schedule()` in `large/run_large.py`), all over the same
97,664 rows (8 passes x 12,208):

| arm | plot label | order |
|---|---|---|
| `original` | Documents only | rows in packed order. Documents are shuffled per pass, but consecutive rows are consecutive text, so a long document fills adjacent rows of a batch |
| `within` | Sequences within epochs | rows permuted separately inside each pass |
| `global` | Sequences across epochs | all 97,664 rows permuted together, so a batch mixes rows from all 8 passes |
| `rolling` | Rolling 1,526 | a 1,526-row buffer (1/8 of a pass) over the `original` stream: each incoming row replaces a random slot and the evicted row is emitted; the buffer is drained in random order at the very end. It runs across pass boundaries |

Every arm sees every row exactly once; only the order differs. `original`
and `within` keep each pass's rows inside that pass (asserted).

### 13M arm (`small/study.py`)

| | |
|---|---|
| model | Llama 3, 6 layers, width 256, 4 heads, FFN 704, tied embeddings: 13,012,224 parameters |
| data | 1,048,576 tokens of DCLM, as 16,384 saved packed rows of 512 tokens (8 passes of 2,048 rows) from replay runs made with the torchure trainer at `66220d7` with `shuffle_documents: true` |
| schedule | 1,024 steps of 16 x 512, AdamW LR 1.5e-3, constant after 3% warmup, weight decay 0.1, clip 1.0 unless stated |
| evaluation | a 16K-position validation subset every 16 steps; a 262K-position held-out set at the end |
| seeds | 67, 68, 69 |

Six orders. `original` is the saved (document) order. `epoch` shuffles rows
within each pass. A and B freeze the `original` rows into their batches and
permute the *batches*, within passes (A) or across all passes (B). C and D
do the same to the `epoch` batches. So A vs B and C vs D hold batch
membership fixed and change only when each batch is seen; `original` vs A
changes only batch order within a pass; C vs A changes batch composition.
`original` and `epoch` were also run with clipping at 0.5, 2.0 and off.

### Exposure probe (`exposure()` in `small/study.py`)

From checkpoints of the seed-67 `original` 13M run at steps 256, 512 and
896: take one optimizer update on (a) the target passage itself, (b) the
preceding 512-token passage of the same document, or (c) a passage from a
different document, then continue the shared training stream and score the
target after 0 to 128 further steps. 32 batches of 16 targets per
checkpoint. One base seed; the same targets are reused at each checkpoint.

### Diagnostics (`measure.py`, `grams.cpp`)

For every arm and seed, per batch: number of distinct documents, the
largest single-document share, the effective number of documents (inverse
Herfindahl), and the fraction of 5-grams that also occurred in the previous
64 steps or the previous half pass. `report.py` cross-checks the measured
orders against the orders actually trained on.

## Results: 297M

Per-run numbers are in `RESULTS.md` and
[`ordering_study/large_results.csv`](ordering_study/large_results.csv)
(derived for this note from each run's `result.json`, `events.json` and
batch trace). Means over 3 seeds, with the sample standard deviation:

| order | dev @ pass 4 | best dev (pass) | test @ best dev | test @ pass 8 | steps clipped |
|---|---|---|---|---|---|
| original | 3.721 ± 0.015 | 3.640 ± 0.009 (6) | 3.550 ± 0.009 | **3.599 ± 0.010** | 2.4% |
| within | **3.644 ± 0.008** | **3.608 ± 0.005** (5) | **3.521 ± 0.005** | 3.649 ± 0.009 | 1.5% |
| rolling | 3.663 ± 0.012 | 3.640 ± 0.005 (5) | 3.552 ± 0.004 | 3.660 ± 0.010 | 1.6% |
| global | 3.735 ± 0.004 | 3.735 ± 0.004 (4) | 3.651 ± 0.004 | 3.753 ± 0.012 | 1.6% |

The best pass was the same in all three seeds of each arm.

Mean full-dev loss after each pass (not in `RESULTS.md`; from
`events.json`):

| order | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| original | 4.595 | 4.089 | 3.850 | 3.721 | 3.655 | **3.640** | 3.666 | 3.690 |
| within | 4.383 | 3.917 | 3.737 | 3.644 | **3.608** | 3.634 | 3.699 | 3.741 |
| rolling | 4.381 | 3.925 | 3.751 | 3.663 | **3.641** | 3.676 | 3.730 | 3.755 |
| global | 4.392 | 3.948 | 3.796 | **3.735** | 3.743 | 3.789 | 3.837 | 3.847 |

![Validation loss by pass, 297M](ordering_study/replication-297m.png)

(`ordering_study/repl-dark.png` is the same plot on a dark background;
`ordering_study/test-table.png` is the test-loss table as an image.)

Document order learns more slowly early (0.21 behind after one pass) and
overfits later and less. The shuffled arms learn faster and turn upward a
pass or two sooner.

### Paired differences

Each difference is first minus second within a seed (same init, same
document permutations); negative favours the first. The three marked
`RESULTS.md` are the contrasts `report.py` computes. The rest were computed
for this note from the same per-run table.

| first - second | metric | mean | seeds 42, 43, 44 | from |
|---|---|---|---|---|
| within - original | dev @ pass 4 | **-0.077** | -0.059, -0.096, -0.077 | `RESULTS.md` |
| within - original | best dev | -0.032 | -0.022, -0.043, -0.032 | this note |
| within - original | test @ best dev | -0.030 | -0.019, -0.041, -0.029 | this note |
| within - original | test @ pass 8 | **+0.051** | +0.065, +0.056, +0.032 | this note |
| within - global | test @ pass 8 | **-0.103** | -0.104, -0.083, -0.123 | `RESULTS.md` |
| within - global | test @ best dev | -0.130 | -0.135, -0.134, -0.122 | this note |
| original - global | test @ pass 8 | -0.154 | -0.168, -0.139, -0.155 | this note |
| rolling - within | test @ pass 8 | **+0.011** | +0.013, +0.010, +0.010 | `RESULTS.md` |
| rolling - within | test @ best dev | +0.031 | +0.028, +0.035, +0.031 | this note |
| rolling - within | dev @ pass 4 | +0.020 | +0.015, +0.018, +0.026 | this note |
| rolling - original | test @ best dev | +0.001 | +0.009, -0.007, +0.002 | this note |
| rolling - original | test @ pass 8 | +0.062 | +0.077, +0.067, +0.042 | this note |

Reading these honestly:

- The headline "within beat original by 0.077" is the half-budget dev
  number. It is real and consistent, and it is also the most favourable
  point on the curve for `within`. At its best checkpoint the advantage is
  0.03. At the end of the schedule it reverses to a 0.05 **deficit**.
- `rolling` is indistinguishable from `original` at the best checkpoint
  (the sign flips across seeds) and worse than `within` by 0.03 there.
- `global` is clearly worst. On best dev and both test metrics it is behind
  every other arm in every seed, by 0.07 to 0.17. The one close comparison
  is dev @ pass 4 against `original` (+0.014 mean; +0.036, +0.001, +0.004),
  where `original` had not yet caught up.

### What differs between the arms' batches

Means over all 6,104 batches (3 seeds agree to the third decimal):

| order | distinct documents per batch | effective documents | largest document share | 5-grams seen in previous 64 steps | in previous half pass |
|---|---|---|---|---|---|
| original | 48.7 | 17.8 | 19.8% | 6.5% | 21.1% |
| within | 63.7 | 31.8 | 6.3% | 6.7% | 21.9% |
| rolling | 63.6 | 31.6 | 6.5% | 7.6% | 22.9% |
| global | 63.7 | 31.8 | 6.3% | 12.9% | 42.7% |

Two separate things change. Shuffling rows at all makes batches more
diverse: in document order one document supplies a fifth of an average
batch. Mixing across passes doubles how much of each batch the model has
seen recently, because repeats of the same text are no longer a full pass
apart. `rolling`, whose buffer straddles pass boundaries, has a little of
the second effect. These are descriptions of the arms, not a demonstrated
mechanism: the study did not vary diversity and recency independently at
this size.

## Results: 13M

Means over 3 seeds (`RESULTS.md`;
[`ordering_study/small_results.csv`](ordering_study/small_results.csv) has
the per-seed values). "Held" is the 262K-position held-out set after all
1,024 steps.

| order | clip | val @ step 128 | val @ step 512 | held @ 1024 | steps clipped | documents per batch |
|---|---|---|---|---|---|---|
| original | 1.0 | 6.414 | 5.708 | 5.408 | 8.7% | 7.8 |
| epoch | 1.0 | 6.285 | 5.463 | 5.378 | 3.5% | 22.3 |
| A (original batches, reordered within passes) | 1.0 | 6.439 | 5.628 | 5.403 | 8.9% | 7.8 |
| B (original batches, reordered across passes) | 1.0 | 6.418 | 5.694 | 5.477 | 9.7% | 7.8 |
| C (epoch batches, reordered within passes) | 1.0 | 6.284 | 5.462 | 5.371 | 4.3% | 22.3 |
| D (epoch batches, reordered across passes) | 1.0 | 6.324 | 5.518 | 5.497 | 4.0% | 22.3 |
| original | off | 6.755 | 5.958 | 5.595 | - | 7.8 |
| epoch | off | 6.371 | 5.473 | 5.369 | - | 22.3 |

(Clip 0.5 and 2.0 rows are in `RESULTS.md`; they sit between these.)

Paired differences on the final held-out loss, per seed (67, 68, 69):

| first - second | clip | mean | per seed | what it isolates |
|---|---|---|---|---|
| epoch - original | 1.0 | -0.030 | -0.028, -0.041, -0.022 | row shuffle within a pass |
| C - A | 1.0 | -0.032 | -0.019, -0.045, -0.032 | batch composition, batch timing matched |
| original - A | 1.0 | +0.005 | +0.011, +0.001, +0.004 | order of batches within a pass |
| A - B | 1.0 | -0.074 | -0.100, -0.075, -0.046 | keeping batches inside their pass (document-order batches) |
| C - D | 1.0 | -0.126 | -0.140, -0.141, -0.095 | the same, for shuffled batches |
| epoch - original | off | -0.226 | -0.285, -0.341, -0.052 | row shuffle, no clipping |

- The benefit of row shuffling comes from **what is in a batch**, not from
  the order batches arrive in: reordering document-order batches within a
  pass changes nothing (+0.005), while changing their composition gives the
  whole `epoch` gain (-0.032 against -0.030).
- Moving batches **across** passes hurts (0.07 to 0.13), with membership
  held fixed. This is the 13M counterpart of the 297M `global` result and
  it has the same sign.
- Document-order batches depend on gradient clipping: with clipping off the
  `original` arm is 0.19 worse than with clip 1.0 and its seed-to-seed
  spread is large (the per-seed gaps are -0.29, -0.34, -0.05), while
  `epoch` barely moves. At clip 1.0, document order is clipped on 8.7% of
  steps against 3.5%.
- The mid-training gap is much larger than the final one (-0.245 at step
  512 against -0.030 at the end), the same pattern as at 297M.

## Results: exposure probe

Reduction in loss on a target passage, relative to the control arm that
took its extra update on a different document (`RESULTS.md` has all 27
rows):

| checkpoint | intervening steps | after an update on the same document's previous passage | after an update on the target itself |
|---|---|---|---|
| 256 | 0 | 0.012 | 0.051 |
| 256 | 16 | 0.053 | 0.262 |
| 256 | 128 | 0.025 | 0.112 |
| 896 | 0 | 0.021 | 0.097 |
| 896 | 16 | 0.091 | 0.538 |
| 896 | 128 | 0.049 | 0.291 |

![Loss reduction after one update, by delay](ordering_study/exposure.png)

A single update keeps helping for more than a hundred steps, peaks around 16
steps later rather than immediately, and an update on neighbouring text of
the same document carries about a fifth of the effect. This is consistent
with recently seen text being easier, which is what the 5-gram overlap
columns measure. It is one base trajectory of a 13M model with shared
targets across checkpoints, so it is an illustration, not an estimate.

## Limits

- **Three seeds per arm.** No significance test was run and none is claimed.
  The quoted contrasts are consistent in sign across seeds and are several
  times the seed-to-seed standard deviation (0.004 to 0.015), except where
  noted. Within a seed the arms share initial weights and document
  permutations, so the paired differences remove that variance but not
  everything.
- **One regime: a small pool replayed until it overfits.** 50M tokens for a
  297M model, 8 passes, dev loss rising from pass 5 or 6. Ordinary
  pretraining in this repo is a single pass over a stream far larger than
  the model can memorise. Nothing here measures that.
- **One model size that matters (297M), one dataset, one tokenizer, one
  sequence length, one batch size, one learning-rate schedule.** The cosine
  schedule spans all 8 passes, so "pass 4" is also "half the LR decay"; the
  crossover between `within` and `original` may move with the schedule.
- **The training pool comes from 4 DCLM shards** and dev and test from one
  shard each. Topic coverage is whatever those shards hold.
- **The 297M arm did not use the torchure trainer or either loader.** Its
  arms are defined by index permutations in a script. Mapping them onto
  loader options is an argument, made below, not something that was run.
- **Selection.** "Test @ best dev" selects the checkpoint on dev at pass
  granularity only.
- **The three contrasts in `RESULTS.md` were the ones the report script was
  written to print.** They are each arm's most favourable comparison. The
  fuller table above was computed afterwards from the same runs.
- **Not reproducible from the repo alone.** The token arrays
  (`web.npy`, `dev.npy`, `test.npy`), the frozen code copies, the 13M arm's
  saved rows and the model checkpoints live outside the repo
  (`/home/allanz/torchure-transfer/starved/out`,
  `checkpoints/loss-smoke-66220d7`, `checkpoints/ordering-9h`). The scripts
  here contain those absolute paths as they were run. `prepare.py` rebuilds
  the token arrays from pinned Hub revisions.

## What this implies for loader defaults

How the arms map onto what the loaders do at `a18e5e7`:

| study arm | nearest loader behaviour | how close |
|---|---|---|
| `original` | `ReplayLoader` with `data.replay.shuffle_documents: true`: documents permuted per epoch, re-packed, rows served in order (`torchure/dataloader/replay.py:293-336`) | the same procedure. The 13M arm's rows came from exactly this mode |
| `within` | `ReplayLoader` default (`shuffle_documents` false): the fixed packed rows permuted per epoch | close but not the same. The loader packs once, at cache build; the study re-packed with a new document order every pass and then permuted rows. The loader has no mode that does both |
| `global` | none | neither loader permutes across epochs |
| `rolling` | `MixtureLoader` with `data.shuffle_buffer_rows > 0` (`torchure/dataloader/mixture.py:257-294`) | the same replace-a-random-slot algorithm, but in the loader the buffer is per source per rank, sits on top of an already window-shuffled stream, and is **drained at every epoch end**; in the study it ran across all passes over document-order rows. `shuffle_buffer_rows` is rejected together with `data.replay` (`torchure/config.py:349-350`) |

**`data.shuffle_buffer_rows` (default 0): no change follows.** The study
compared a rolling buffer against a *full* within-pass shuffle, which
streaming cannot do, and found the buffer slightly worse (0.01 to 0.03).
The decision the option exists for is rolling buffer against
window-only shuffling on a single-pass stream. That comparison, the
`qwen3_dense_climbmix_ddp_a6000_rolling.json` against `_mixed.json` pair
described in [DATA_LOADING.md](DATA_LOADING.md#rolling-shuffle), has not
been run. The study gives no reason to turn the buffer on by default and no
reason to remove it.

**Keep epoch boundaries intact: supported.** Mixing rows or batches across
passes was the one clearly harmful thing, at both sizes (mean gaps of 0.09
to 0.15 on best-dev and test loss at 297M, 0.07 to 0.13 at 13M). Both loaders already respect epochs. The
streaming rolling buffer drains before it starts the next epoch
(`torchure/dataloader/mixture.py:201-208`), which this result says is the
right behaviour; a change that let the buffer carry rows across an epoch
boundary would be moving toward the `rolling` and `global` arms.

**Replay row shuffle versus `shuffle_documents`: no default change, one
open decision.** The replay default (row shuffle) corresponds to the arm
that reached the lowest dev and test loss when stopped at its best pass.
The two replay example configs the README points to for data-efficiency
comparisons (`configs/qwen3_dense_dclm_replay_mixed.json` and its 25M
variant) set `shuffle_documents: true`, which corresponds to `original`:
slower early, 0.03 worse at its best checkpoint, 0.05 better at the end of
a fixed 8-pass schedule, and more dependent on gradient clipping at 13M.
Neither is wrong. For a run that evaluates during training and keeps its
best checkpoint, row shuffle did better here; for a run that trains a fixed
number of passes and takes the last checkpoint, document order did. Whoever
uses those configs should pick knowing that, and should not read a
half-budget dev number as the final ranking. The combination the study's
`within` arm actually used (reshuffle documents *and* rows each pass) is not
available in `ReplayLoader`; adding it would be a small change if a rerun
through the real loader confirms the result.

**What it does not imply.**

- Nothing about single-pass streaming pretraining, where no text repeats
  and the "recently seen" effect has nothing to act on.
- Nothing about `window_blocks`, `block_mb` or mix weights.
- Nothing about models at 0.6B and above, or about data pools large enough
  not to overfit.
- Not that global shuffling of a corpus is bad. The `global` arm permutes
  across *repeated passes*, which changes how far apart repeats of the same
  text are. A global shuffle of unique data before sharding is a different
  operation and was not tested.

## What would settle the open points

1. Rerun `original` and `within` through `ReplayLoader` itself
   (`shuffle_documents` true and false) on the 50M pool with the trainer, so
   the mapping above is measured instead of argued.
2. Run the streaming pair (`shuffle_buffer_rows` 0 against 2,048) on a
   single pass with fixed held-out evaluation.
3. Repeat the 297M arms with a schedule that does not overfit (fewer
   passes, or a larger pool) to see whether the `within` advantage at the
   best checkpoint survives when there is no late reversal to trade against.

## Files

In [`ordering_study/`](ordering_study/):

| file | what it is |
|---|---|
| `RESULTS.md` | the report as generated by `report.py` at 2026-12-18 13:30 UTC, unedited |
| `ORIGINAL_README.md` | the method and restart notes written when the study was launched |
| `large/run_large.py` | the 297M arms: `schedule()` defines the four orders |
| `large/starved/run.py` | the base harness it imports (model shape, loss, evaluation, `windows()` packing) |
| `large/starved/prepare.py` | builds the token arrays from pinned DCLM shards. Copied from `/home/allanz/torchure-transfer/starved/`, not from the study directory |
| `small/study.py` | the 13M arms and the exposure probe |
| `measure.py`, `grams.cpp` | per-batch document and 5-gram diagnostics (`grams.cpp` builds `grams.so`) |
| `report.py` | generates `RESULTS.md`, with consistency assertions |
| `article.py` | makes the plots (it also writes CSV and SVG to a path outside the repo) |
| `worker.sh` | the per-GPU job queue |
| `large_results.csv`, `small_results.csv` | per-run summaries extracted for this note from the raw result files |
| `exposure.png`, `replication-297m.png`, `repl-dark.png`, `test-table.png` | plots |

The scripts are as run, with absolute paths, and are an archive rather than
maintained code. `measure.py` and `small/study.py` each gained one
`# ruff: noqa` first line so the repo's lint passes; nothing else was
changed. Not copied: `grams.so`, logs, lock files, the frozen copies of the
torchure package, per-run `events.json` (0.7 MB each), batch traces
(0.5 MB each), order arrays and all checkpoints (54 GB in total).
