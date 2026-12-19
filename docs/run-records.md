# Run records and evaluation

What a training launch leaves on disk besides checkpoints, how metrics are
logged, bounded pilots, and held-out evaluation during training. Moved here
from the README; each statement was checked against the code at `a18e5e7`.

## What a launch writes

Every non-benchmark launch creates one **attempt** under its run directory,
on rank 0, independently of wandb (`torchure/train/record.py:43-95`,
`torchure/train/trainer.py:192-195`):

```
<checkpointing.dir or repo/checkpoints>/<run_name>/
  attempts/<attempt id>/
    manifest.json     written once, never modified
    metrics.jsonl     appended to
  <step>/published/   checkpoints (see architecture.md)
```

A resumed run is a new launch and gets a new attempt directory. `--steps`
benchmark runs write no record.

`manifest.json` holds:

| key | contents |
|---|---|
| `attempt`, `created_at`, `start_step` | the attempt id (also stored in each checkpoint's `trainer.pt`), UTC time, the step this launch started from |
| `config` | the fully resolved config (after `base` inheritance and defaults) |
| `parent` | what this launch started from: the resumed checkpoint (path, step, its attempt id), or the `init_from` source (`kind: "weights"` or `"hf"` with the resolved revision), or null |
| `code` | git revision, dirty flag, `git status` lines, a SHA-256 of the diff against HEAD and a SHA-256 of every `torchure/**/*.py` |
| `software` | Python, torch, CUDA and platform versions; versions of numpy, tokenizers, huggingface-hub, pyarrow and, if installed, safetensors and lm-eval |
| `devices` | name, memory and UUID of each visible CUDA device |
| `launch` | `argv`, working directory, process-group backend, and the values of `CUDA_VISIBLE_DEVICES`, `OMP_NUM_THREADS`, `NCCL_P2P_LEVEL`, `RAYON_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `TORCHINDUCTOR_COMPILE_THREADS` if set |
| `tokenizer_sha256` | hash of the tokenizer's contents |
| `sources`, `mix_text`, `validation` | a fingerprint, location and kind for each training source; the mix script's text; the same for each evaluation source |

A source fingerprint is a hash of metadata: files, block layout, sequence
length, row-format options, and for local files their size and modification
time. It does not hash corpus bytes
(`torchure/dataloader/sources.py:239-245`).

## Metrics

`metrics.jsonl` has one JSON object per line with `event`, `step`,
`wall_seconds` and the metrics. Events are `start` (with
`startup_seconds`), `train`, `eval` and `end`.

- `wall_seconds` is measured from the start of `Trainer.__init__`, so it
  includes model build, compile and data startup. That lets end-to-end cost
  be separated from the steady-state `perf/tps`, which covers only the
  logging window and excludes evaluation and checkpoint time.
- **Every optimizer step gets a `train` line** with `train/loss`,
  `train/grad_norm`, `train/lr` (the rate used for that update) and
  `train/tokens` (`torchure/train/trainer.py:243-248`).
- `train/tokens` is `step x seq_len x global_batch_size`: it counts sequence
  positions, including padding in padded datasets.
- `log_every` (default 10) controls how often the buffered per-step values
  are moved off the device, written to JSONL and summarized on the console.
  It does not subsample. Evaluation, checkpoint, SIGTERM and final steps
  also flush (`torchure/train/trainer.py:827-836`).
- The last step of each window also carries the window's `perf/tps`,
  `perf/step_time`, `perf/peak_mem_gib`, `epoch/<source>`, and for a mix
  `mix/<source>` weights and per-source `loss/<source>`.
- An abrupt exit (SIGKILL, a crash) can lose the steps buffered since the
  last flush.

Console lines print window means; the JSONL has the per-step values.

## wandb, two ways

**Direct.** `"wandb": {"enabled": true, ...}` logs from rank 0 during
training and, on resume, reattaches to the W&B run id stored in the
checkpoint (`torchure/train/trainer.py:209-227`). Needs
`uv sync --extra wandb`.

**Independent sync.** Leave `wandb.enabled` false, set `wandb.project` and
`wandb.entity` as usual, and run this separately:

```bash
python -m torchure.train.sync_wandb path/to/run/attempts/ATTEMPT_ID --follow
```

It reads the attempt's manifest and metrics and uploads them, so the trainer
never talks to W&B. Omit `--follow` to backfill a stopped attempt; with it,
the uploader waits for new lines until the `end` event. The W&B run id is
the attempt id, so each launch is its own W&B run
(`torchure/train/sync_wandb.py:50-60`). This differs from direct logging,
where a resumed launch continues the same W&B run.

## Bounded pilots: `--stop-after`

```bash
CUDA_VISIBLE_DEVICES=2,3 uv run torchrun --standalone --nproc-per-node 2 \
    -m torchure.train.train --config configs/experiments/qwen3_dense_reference_2xh100.json \
    --stop-after 400
```

`--stop-after N` trains at most N more steps, saves a checkpoint and exits,
while keeping the **full configured learning-rate schedule**
(`torchure/train/train.py:55-58`, `torchure/train/trainer.py:914-919`). With
`checkpointing.resume: "auto"`, as in that config, the next launch continues
from the latest complete checkpoint.

This is not `--steps N`, which is the benchmark mode: no checkpoints, no run
record, no wandb, and it prints steady-state throughput. The two flags
cannot be combined.

`cp.flex: true` in the config records the FlexAttention context-parallel
kernel choice in the manifest; `--flex-cp` remains as a launch-flag alias
that sets the same key (`torchure/train/trainer.py:63-64`).

## Held-out evaluation during training

`eval.every` turns it on. The held-out batches are read once at startup, so
a bad source fails before training, and the same batches are used at every
evaluation. The RNG is seeded for the pass and restored afterwards, so
training is unaffected by whether evaluation runs
(`torchure/train/trainer.py:306-334`).

Three ways to name what to evaluate on:

| config | metric keys |
|---|---|
| `"eval": {"every": 500, "source": <a source>}` | `eval/loss` |
| `"eval": {"every": 500, "sources": {"web": "data/validation/web.jsonl", "code": "data/validation/code.jsonl"}}` | `eval/web/loss`, `eval/code/loss` |
| `data.replay.validation_tokens` (a disjoint document-level split of the replay source) | `eval/heldout/loss` and `gap/heldout` (held-out loss minus the window's mean training loss) |

`eval.source` and `eval.sources` are mutually exclusive; the replay split
can be combined with `eval.sources` ([example](../notes/REPLAY.md#validation)).
The name `heldout` is reserved for the replay split. `eval.every` requires
at least one of the three (`torchure/config.py:386-387`).

How much is evaluated:

- `eval.batches` (default 8): the first that many microbatches **per data
  rank** of a stream over the source (`torchure/train/trainer.py:284-304`).
- `eval.tokens`: a fixed **global** token budget, cached and split across
  ranks, so the evaluated text does not depend on the number of GPUs. Plain
  text sources only. A source object may override `tokens`, `seed` and
  `block_mb` for itself.

The reported loss is the objective's loss averaged over data ranks. For the
masked-diffusion objective that is its bound on the NLL, with fixed noise.

Standalone, on a saved checkpoint:

```bash
uv run -m torchure.inference.eval_ppl --config <config> --step <step> [--source web]
```

`--source` is required when the config names several.

## Pinning data and tokenizers

- Hub datasets accept `hf://datasets/org/name@revision[/path]`. A moving
  revision (a branch name, or none) is resolved to a commit hash once,
  before any file is listed or read (`torchure/dataloader/sources.py:170-183`).
- Tokenizers accept `org/name@revision`, or a path to a local
  `tokenizer.json` (`torchure/utils.py:16-26`).

On resume, a streaming-loader checkpoint is validated before any cursor is
restored (`torchure/dataloader/mixture.py:602-640`,
`torchure/dataloader/mixture.py:313-328`):

- the tokenizer's contents must be unchanged;
- for each source still in the mix: its fingerprint, `window_blocks` and, if
  used, `shuffle_buffer_rows` must match;
- `dp` size, global batch, microbatch and sequence length must match.

A mismatch is an error that names what changed; set
`checkpointing.resume_dataloader: false` to start a new data pass instead.
Checkpoints written before this metadata existed still load, with a warning
that nothing can be checked. Local file identity is size and modification
time; arbitrary HTTP sources need immutable URLs for exact replay.

## Benchmark records: `tests/bench_train.py`

For comparing two configs, `tests/bench_train.py` drives the same `--steps`
benchmark path repeatedly and saves a JSON record of what it ran:

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run tests/bench_train.py --smoke --out smoke.json
uv run tests/bench_train.py --config A.json --compare B.json \
    --steps 40 --warmup 20 --repeats 5 --out runs.json
```

- `--smoke` is a network-free two-rank check that compares context-parallel
  layouts and pipeline schedules within pairs. Select two idle GPUs, or hide
  CUDA to run it on CPU / gloo.
- `--compare` alternates the run order of A and B, starts every run fresh in
  a temporary directory, and records logged loss differences, steady
  throughput and rank-zero peak memory. Use configs with matching logging
  intervals and a new `--out` path each time. Defaults: 40 steps, 20 warmup,
  3 repeats.

This is the tool for throughput claims: a single sequential A-then-B pair
has misled this repo before (power-cap drift,
[notes/CHANGES.md](../notes/CHANGES.md), 2026-07-30). See
[notes/DESIGN_LOG.md](../notes/DESIGN_LOG.md) for its measurements and
their limits, and [testing.md](testing.md).

## Reading a record

The dense reference pilot of 2026-12-16 is a real example. Its last
attempt's `metrics.jsonl` ends:

```json
{"event": "train", "step": 2860, "wall_seconds": 5288.87, "train/loss": 3.1649, "train/grad_norm": 0.2245, "train/lr": 0.0003, "train/tokens": 749731840, "perf/tps": 125407.98, ...}
{"event": "end", "step": 2860, "wall_seconds": 5294.19}
```

(values rounded here). That run is described in
[notes/NEXT_PHASE.md](../notes/NEXT_PHASE.md); it is not a finished training
run.

See [operations.md](operations.md) for launching, resuming and preemption,
and [config.md](config.md) for every key mentioned here.
