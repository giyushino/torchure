# AGENTS.md

Facts every session otherwise rediscovers. Longer versions: `docs/testing.md`,
`docs/operations.md`. Background: `README.md`, `notes/`.

## Environment

- uv project, Python >=3.12,<3.15 (dev on 3.14), torch from the CUDA 13.2 index. Run things with
  `uv run --no-sync <cmd>`. Do not `uv sync` casually: a plain `uv sync`
  drops the optional extras (wandb, vision, hf, ...).
- In a git worktree with no `.venv`, `uv run` silently creates an empty one
  there and every import of torch fails. Point uv at the main checkout
  instead (the worktree's code still wins because the runner and launchers
  put the repo root first on `PYTHONPATH`):
  `uv run --no-sync --project /path/to/main/checkout tests/run_all.py --quick`,
  or call the interpreter directly:
  `PYTHONPATH=$PWD /path/to/main/checkout/.venv/bin/python tests/<x>.py`.

## Tests and lint

- Tests are standalone scripts, not pytest. The CI list is the test list:
  `.github/workflows/ci.yml`.
- One command for all of it: `uv run --no-sync tests/run_all.py`
  (15-17 minutes; `tests/trainer.py` is the long pole).
  Before a commit: `uv run --no-sync tests/run_all.py --quick` (1-2 minutes).
  One suite: `uv run --no-sync tests/run_all.py --only fsdp2`.
  `--list` shows what would run. Logs of failures are printed and kept.
- Running a test by hand on a box with GPUs: hide CUDA and pin threads, or
  the worker processes land on someone's GPU and oversubscribe the cores:
  `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --no-sync tests/fsdp2.py --world-size 4`.
  The runner does both for you.
- Naming rule: the lint job fails on any `tests/*.py` that `ci.yml` does not
  name. A new test gets a step (`run: uv run --no-sync tests/<x>.py [args]`,
  that exact form: the runner parses it) or a line in the "deliberately
  excluded" comment at the top of `ci.yml`.
- CPU tests rendezvous over gloo on TCP ports 29100-30200. A failure that
  mentions an address in use or a rendezvous timeout is usually another
  session on the box: rerun before concluding anything. The runner gives
  tests their own ports where a test allows it and retries once.
- Lint: `uvx ruff@0.14.0 check .` (the version is pinned in CI; rules are in
  `pyproject.toml`).
- CI is CPU-only and fp32. bf16, NCCL and flex attention are covered only by
  the GPU checks below.

## GPUs

- Look before launching anything:
  `nvidia-smi --query-gpu=index,memory.used --format=csv`.
  Never start a job on a GPU that shows someone else's memory, and never
  kill a process you did not start. `scripts/gpu_check.py 2 3 --check-only`
  exits 2 if a named GPU has more than 500 MiB in use; `scripts/launch.sh`
  and `scripts/bench_readme.py` refuse on the same rule.
- Select GPUs with `CUDA_VISIBLE_DEVICES=2,3` (or `GPUS=2,3` for the
  launcher). torchrun gives rank i the i-th visible device.
- The CUDA-only checks CI cannot run (fused CE, Triton kernels, flex ring attention over
  NCCL, a two-rank trainer smoke): `uv run --no-sync scripts/gpu_check.py 2 3`.
  Run it after touching the loss, context parallel, pipeline parallel or
  the trainer's GPU path.

## Launching and run outputs

- `scripts/launch.sh <config> [train.py args]` reads the rank count from the
  config's mesh and wraps torchrun. `DRY_RUN=1` prints the command.
  `GPUS= scripts/launch.sh <tiny config>` runs on CPU over gloo.
  Two nodes: `scripts/launch_two_node.sh`. Slurm: `scripts/slurm_train.sbatch`.
- A run writes to `<checkpointing.dir>/<run_name>/`, by default
  `<repo>/checkpoints/<run_name>/`: `<step>/published/` holds a complete
  checkpoint, `attempts/<id>/manifest.json` and `metrics.jsonl` the run
  record. `checkpoints/`, `wandb/`, `data/` and `traces/` are gitignored.
- For scratch and test runs set `checkpointing.dir` to a temp directory.
  Do not add throwaway runs to `checkpoints/`, and do not delete anything
  there without the owner's say.
- `--steps N` is benchmark mode (no checkpoint, no SIGTERM handling).
  `--stop-after N` trains N more steps, saves, and keeps the LR schedule.
  SIGTERM checkpoints and exits; details in `docs/operations.md`.

## Benchmarks

- Compare with interleaved A/B and repeats, never one run after the other:
  throughput drifts over a session (power cap, temperature; `notes/CHANGES.md`,
  2026-07-30) and that has produced wrong conclusions here before.
  `uv run --no-sync tests/bench_train.py --config A.json --compare B.json --steps 40 --warmup 20 --repeats 5 --out new.json`
  (`--out` must not exist; the two configs need the same `log_every`).
- Report the steady window after warmup, the commit, and whether the other
  GPUs were busy. A change is adopted on measured evidence plus loss or
  gradient parity; a negative result is written up and the default stays.
- README tables: `scripts/bench_readme.py --plan` lists the cells and their
  settings; `--selftest` checks the MFU arithmetic. Causal MFU is
  `100 * tok/s * FLOPs/token / (GPUs * peak)`, with
  `FLOPs/token = 6N + 6 * layers * query_heads * head_dim * (seq_len + 1)`.

## Notes

- `notes/` is the dated log. Add entries; do not rewrite old ones. New
  user-facing documentation goes in `docs/`.
- Start with `notes/ROADMAP.md` (status table and "known correctness debt"),
  `notes/CHANGES.md` (optimization log and benchmark methodology),
  `notes/DEEP_DIVE.md` (how the code works), `notes/DESIGN_LOG.md` and
  `notes/AUDIT.md` (reviews, with the commands that were run).
- Per topic: `DATA_LOADING.md`, `DATA_MIXING.md`, `REPLAY.md` (data);
  `DDP.md`, `FSDP2_H100.md`, `TP_H100.md`, `H100_DDP.md`, `H100_SXM.md`,
  `A6000_DDP.md` (parallelism sweeps); `TORCHTITAN_COMPARE.md`,
  `KIMI_MOE_H100.md`, `H100_TRAINING_LOG.md` (performance);
  `EXPERIMENTAL_ARCHS.md` (diffusion, looped, VLM, DiT).

## Conventions

- Match the existing style: small modules, lowercase terse comments that say
  why, no new runtime dependencies (optional ones are pyproject extras).
- Triton kernels: keep the PyTorch reference, a parity test in
  `tests/triton_kernels.py`, the `triton_kernels` switch, and a gain of at
  least 3% or real memory (`docs/architecture.md`, "Triton kernels").
- Do not weaken or delete a test to make it pass. Legacy checkpoint and
  loader-state formats must keep loading.
- Say what was run and what was only written. Most multi-GPU claims in the
  README come from hardware that is no longer attached.
