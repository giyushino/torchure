# Testing

Tests are standalone scripts (each spawns its own ranks), not pytest. The
list CI runs, `.github/workflows/ci.yml`, is the test list.

## One command

```bash
uv run --no-sync tests/run_all.py            # everything CI runs, ~15-17 min
uv run --no-sync tests/run_all.py --quick    # pre-commit subset, ~1 min
uv run --no-sync tests/run_all.py --only fsdp2 --only trainer
uv run --no-sync tests/run_all.py --list     # what would run, and its port policy
```

In a git worktree without its own `.venv`, add `--project <main checkout>`
after `--no-sync` (a bare `uv run` there creates an empty venv), or run it
with the main checkout's `.venv/bin/python`.

`tests/run_all.py`:

- reads the list from `ci.yml`: every `run: uv run --no-sync tests/<x>.py
  [args]` line (and `scripts/<x>.py` self-checks), with its arguments. A
  step added to CI is run locally with no further change; keep that exact
  form. The CI lint job runs `tests/run_all.py --list`, so a line the
  runner cannot read fails there.
- runs each script with the interpreter that runs the runner, the repo root
  first on `PYTHONPATH`, `CUDA_VISIBLE_DEVICES=` (no GPU is touched),
  `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
- runs `--jobs` tests at a time (default 4), each in its own session so a
  timeout (`--timeout`, default 2400 s) kills the ranks it spawned too.
- prints one line per finished test, then a summary with wall times and the
  last `--tail` lines (default 30) of every failing log. Full logs stay in
  `--log-dir` (default a new temp directory). `--json` writes the statuses
  and timings. Exit code 0 only if everything passed.
- retries once a test whose log ends in an address-in-use or rendezvous
  error.

Options: `--quick`, `--only SUBSTR` (repeatable), `--jobs N`, `--timeout S`,
`--retries N`, `--python PATH`, `--log-dir DIR`, `--tail N`, `--json FILE`,
`--list`, `--ci FILE`.

## Ports

CPU tests rendezvous over gloo through a TCP store on `MASTER_PORT`. How a
test picks the port decides whether it can run beside another one. The
runner reads this from each test's source (`--list` shows it):

| policy | how the test picks its port | tests | what the runner does |
|---|---|---|---|
| env | `os.environ.setdefault("MASTER_PORT", <constant>)` | collective, dtensor, data_parallel, grad_helper, fsdp2, missing_grads, expert_parallel | exports a free port of its own per test (30300-30699, probed) |
| flag | `--port-base` | trainer | passes a block of 400 ports, all probed free (30700 and up) |
| fixed | computed inside the test: `29x00 + pid % 200`, plus one per scenario, or a constant | sharded_checkpoint (29700+), tensor_parallel (29900+), context_parallel (29300+), pipeline_parallel (29500+), sigterm (29100+), experimental_archs (29563) | cannot move it, so these run one at a time |
| none | no process group | the rest | nothing |

The fixed tests' ranges are 200 wide plus the scenario count, 200 apart, so
neighbours overlap at the edges, and `experimental_archs`'s constant 29563
sits inside `pipeline_parallel`'s range (it is also `expert_parallel`'s
default, which the runner moves). A collision needs the same port at the
same moment, so it is rare, but running them serially makes it impossible
within one runner. It costs no wall time: their serial sum (about 14
minutes) is below `tests/trainer.py` alone, which runs beside them.

What the runner cannot fix (these need changes in the tests, which were
left alone):

- the fixed tests can still collide with **another session's** run of the
  same suite (same range, a 1-in-200 pid residue apart). Making them honour
  `MASTER_PORT` / a `--port-base` like `tests/trainer.py` would let them
  run in parallel and close this.
- `tests/sigterm.py` writes `/tmp/sigterm_rank1.out` and
  `/tmp/sigterm_rank{0,1}.err`, fixed paths outside its temp directory: two
  concurrent runs on one box share them.
- `tests/trainer.py`: when one rank dies at rendezvous (port taken) the
  other ranks wait out the 600 s job timeout instead of being killed, and
  the scenario is reported as `TimeoutExpired`, which hides the cause (the
  address error is in the rank log, in a temp directory the test deletes).
  Seen once here, see below.
- ports 32000-32119 are held by another user's service on the dev box.
  The runner probes every port it hands out, which is how it avoids them.

On a shared box the remaining failure mode is other people: a rendezvous
error or ranks exiting with -15 (someone's `pkill`) is not a test result.
Rerun before concluding anything.

## Timings

Wall seconds per suite on the dev box (384 cores), CUDA hidden, one thread
per process, at commit `a18e5e7` plus this runner. The box was shared with
ten other agents running the same suites (load average 20-400 during these
runs), so read them as upper bounds; `ci.yml` records `tests/trainer.py` at
about 15 minutes on 4 cores.

| suite | ports | full, `--jobs 6` | full, `--jobs 4` | `--quick`, `--jobs 4` |
|---|---|---|---|---|
| `tests/config.py` | none | 3.8 | 3.4 | 4.0 |
| `tests/placement.py` | none | 1.4 | 1.6 | 1.6 |
| `tests/collective.py --world-size 4` | env | 6.2 | 8.4 | 8.2 |
| `tests/dtensor.py --world-size 4` | env | 7.8 | 8.4 | 8.2 |
| `tests/mixture_loader.py` | none | 6.0 | 5.4 | 8.0 |
| `tests/data_sources.py` | none | 14.4 | 12.2 | 12.6 |
| `tests/doc_mask.py` | none | 6.4 | 5.6 | 5.8 |
| `tests/checkpointer.py` | none | 4.8 | 5.8 | 6.4 |
| `tests/sharded_checkpoint.py` | fixed | 208.8 | 231.2 | not in quick |
| `tests/data_parallel.py --world-size 4` | env | 9.4 | 10.0 | 10.6 |
| `tests/grad_helper.py --world-size 2` | env | 8.8 | 9.0 | 9.8 |
| `tests/fsdp2.py --world-size 4` | env | 11.4 | 15.4 | 13.6 |
| `tests/tensor_parallel.py` | fixed | 126.7 | 126.3 | not in quick |
| `tests/missing_grads.py --world-size 4` | env | 6.6 | 10.6 | 8.4 |
| `tests/expert_parallel.py` | env | 36.8 | 37.0 | 37.6 |
| `tests/models.py` | none | 8.0 | 10.0 | 8.2 |
| `tests/experimental_archs.py` | fixed | 14.8 | 19.4 | 18.0 |
| `tests/hf_import.py --repo none` | none | 5.4 | 6.0 | 5.6 |
| `scripts/bench_readme.py --selftest` | none | (added later) | 3.8 | 3.8 |
| `tests/context_parallel.py` | fixed | 174.8 | 154.1 | not in quick |
| `tests/pipeline_parallel.py` | fixed | 319.4 | 269.2 | not in quick |
| `tests/sigterm.py` | fixed | 25.2 | 21.8 | 24.4 |
| `tests/trainer.py` | flag | 1035.9 | 889.2 (833.2 alone) | not in quick |
| **wall** | | **1036** | **889** | **66** |
| summed | | 2043 | 1864 | 195 |

Results of those runs:

- `--jobs 6`, 22 suites (before the `bench_readme.py` self-check was added
  to CI): 22/22 passed.
- `--jobs 4`, 23 suites: 22/23 passed in 889 s. `tests/trainer.py` passed 31
  of its 32 scenarios; in the other one all eight ranks exited with -15
  before writing a log line, that is, something on the box sent them
  SIGTERM (another session's cleanup). Rerun alone through the runner
  (`--only tests/trainer.py`): passed, 833 s.
- `--quick`: 18/18 passed in 66 s.
- One more full run in between failed in `tests/trainer.py` for a reason
  that is now handled: the runner had given it port block 31900-32599, and
  ports 32000+ belong to another service on the box, so every scenario from
  the fourteenth on lost its rendezvous. The runner now probes the whole
  block before handing it out.

## The quick subset

`--quick` is every suite that takes well under a minute: all of the above
except `sharded_checkpoint`, `tensor_parallel`, `context_parallel`,
`pipeline_parallel` and `trainer`. It covers config validation, mesh and
placement math, collectives, both loaders, the checkpointer roundtrip,
DDP / FSDP / expert-parallel gradients, model contracts, the experimental
architectures, the HF importer, and the SIGTERM path through the real
trainer on two ranks. It does not cover tensor, context or pipeline
parallelism, checkpoint resharding, or the trainer across layouts: run the
full list before merging changes to those.

The list is `QUICK` in `tests/run_all.py`. A new CI step is not quick until
it is added there, and the runner refuses to start if `QUICK` names a test
CI no longer runs.

## Adding a test

1. Write `tests/<name>.py` as a script that exits non-zero on failure.
2. Add a step to `ci.yml` next to the related ones:
   `run: uv run --no-sync tests/<name>.py [args]`. The lint job fails on a
   `tests/*.py` that `ci.yml` does not name, so a script that is not a CI
   test (a benchmark, something that needs CUDA) goes in the "deliberately
   excluded" comment at the top instead.
3. If it opens a process group, take the port from the environment
   (`os.environ.setdefault("MASTER_PORT", ...)`) or a `--port-base` flag, so
   the runner can run it beside the others.
4. If it is fast, add it to `QUICK`.

## What CI does not run

CI is CPU-only and fp32. On a machine with two idle GPUs:

```bash
uv run --no-sync scripts/gpu_check.py 2 3
```

runs `tests/fused_linear_ce.py` and `tests/triton_kernels.py` (the Triton
kernels against the PyTorch they replace; one GPU), `tests/flex_cp.py` (two GPUs
over NCCL) and `tests/bench_train.py --smoke` (the trainer on two ranks:
context-parallel layouts and pipeline schedules must agree on the loss). It
refuses to start on a GPU with memory in use. See `docs/operations.md`.

The throughput benchmarks (`tests/bench_train.py`, `tests/bench_compare.py`,
`tests/bench_dataloader.py`, `tests/bench_eval_input.py`) are run by hand;
`scripts/bench_readme.py` regenerates the README's tables from
`tests/bench_train.py`'s machinery.
