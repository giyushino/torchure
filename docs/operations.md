# Operations: launch, resume, preemption, hangs

How to run the trainer as a job. Every statement here was checked against
the code at `a18e5e7`; the reference after it says where. "Verified" notes
say what was actually run, and on what. Nothing on this page was run on a
GPU or on more than one machine.

## Launch

The entrypoint is `python -m torchure.train.train --config <json>`. It reads
`RANK`, `LOCAL_RANK` and `WORLD_SIZE` from the environment torchrun sets,
defaults them to a single rank, selects GPU `LOCAL_RANK`, and uses NCCL when
CUDA is available and gloo otherwise (`torchure/train/train.py:65-90`).

The number of ranks must equal the product of the config's `mesh` sizes;
`validate` refuses anything else before a model is built
(`torchure/config.py:397-425`). The launcher reads that product, so the rank
count is never typed twice:

```bash
scripts/launch.sh configs/experiments/qwen3_dense_climbmix_ddp_h100.json      # 4 ranks, GPUs 0-3
GPUS=2,3 scripts/launch.sh my_2gpu.json --stop-after 2000         # choose the GPUs
DRY_RUN=1 scripts/launch.sh my.json                               # print the command only
GPUS= scripts/launch.sh tiny.json                                 # CPU, gloo, fp32
```

It runs `python -m torch.distributed.run --standalone --nproc-per-node N -m
torchure.train.train --config <json> <your args>` and passes everything
after the config through (`--stop-after`, `--steps`, `--warmup-steps`,
`--flex-cp`, `--backend`). Before that it:

- refuses if a GPU it would use already has more than 500 MiB in use
  (`scripts/gpu_check.py --check-only`; `ALLOW_BUSY=1` overrides, for
  schedulers that own the allocation);
- refuses if fewer GPUs are selected than the mesh needs;
- sets the environment below.

| variable | value | why |
|---|---|---|
| `OMP_NUM_THREADS` | 1 | one rank per GPU shares the cores; the measured runs use it (`notes/H100_TRAINING_LOG.md`) |
| `NCCL_P2P_LEVEL` | `SYS` | NCCL's default stopped P2P at the host bridge on an 8x A40 box: 8.4x all_reduce bandwidth with it (`notes/DDP.md`). `train.py:76` sets the same default |
| `TORCH_ELASTIC_SHUTDOWN_TIMEOUT` | 300 (`SHUTDOWN_TIMEOUT`) | torchrun SIGKILLs its workers 30 s after forwarding a signal unless told otherwise; see Preemption |

Not set, on purpose: `NCCL_PROTO`, `NCCL_MAX_NCHANNELS`, `NCCL_ALGO`
(measured as noise or worse: `notes/TORCHTITAN_COMPARE.md`, `notes/DDP.md`).
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `RAYON_NUM_THREADS`
are set by the trainer itself (`torchure/train/trainer.py:36-44`).

Verified: on CPU / gloo with a 2-rank tiny config (the one
`tests/trainer.py` builds), `launch.sh` trained, checkpointed and resumed;
the refusal paths were exercised against the box's real `nvidia-smi`.

### Two nodes

Run the same command on both nodes; each starts half the ranks and they
meet at torchrun's c10d rendezvous on the head node:

```bash
scripts/launch_two_node.sh node0:29400 configs/my_16gpu.json
```

Requirements, and the layout rule (the first mesh axis in the order `pp,
dp_replicate, dp_shard, cp, tp, ep` spans the nodes, `torchure/core/mesh.py:19-21`),
are in the script's header. `checkpointing.dir` must be on a filesystem both
nodes mount (`torchure/utils.py:34-44`).

Verified: two agents on one host over gloo reproduce the standalone run's
losses. Not run across real nodes or a shared filesystem (also listed as
open in `notes/ROADMAP.md`, "known correctness debt").

### Slurm

`scripts/slurm_train.sbatch` is a template: `CONFIG=<json> sbatch
scripts/slurm_train.sbatch`. It forwards SIGTERM to torchrun and explains
the `--signal` lead time; see Preemption. Verified by running the file with
bash and signalling it; never submitted to a Slurm cluster.

## Where a run writes

`<checkpointing.dir>/<run_name>/`, with `checkpointing.dir` defaulting to
`<repo>/checkpoints` (`torchure/utils.py:34-44`). The directory name has no
timestamp, so that a relaunch finds it (`trainer.py:155-160`).

- `<step>/published/`: one complete checkpoint. Ranks write into a hidden
  attempt directory, each leaves a `.done<rank>of<world>` marker, and the
  directory is renamed to `published` when the last marker lands, so a
  reader never sees a partial save (`torchure/checkpoint/checkpointer.py:268-282`).
- `attempts/<id>/manifest.json` and `metrics.jsonl`: the run record, one per
  launch (`torchure/train/record.py:44-97`). Not written in `--steps` mode.
- `checkpointing.keep_last_n` prunes older complete checkpoints;
  `async_save` (default on) writes in a background thread.

## Resume

`checkpointing.resume` (`trainer.py:471-489`):

| value | meaning |
|---|---|
| `null` | start fresh (or from `init_from`) |
| `"auto"` | the newest complete checkpoint in the run directory; fresh if there is none |
| `<step>` | that step, and fail if it is not a complete checkpoint |

Use `"auto"` for anything that can be interrupted: the same command then
starts a run and continues it. A resume restores model, optimizer,
scheduler, each data rank's loader position and held batch, RNG streams,
and the W&B run id (`trainer.py:491-560`). `init_from` only applies when
there is nothing to resume (`config.py:34`).

### `--stop-after` versus `--steps`

They are different modes and cannot be combined (`train.py:56-61`).

| | `--stop-after N` | `--steps N` |
|---|---|---|
| purpose | a bounded piece of a real run | throughput benchmark |
| steps run | `start_step+1 .. start_step+N`, capped at the schedule's end (`trainer.py:917-919`) | always `1 .. N` (`trainer.py:900`) |
| LR schedule | the full `total_steps` schedule, unchanged | not meaningful: a benchmark |
| checkpoint | at `save_steps` and at the last step (`trainer.py:828`) | none |
| SIGTERM | checkpoint and exit | default action: the process dies (the handler is installed in `train()` only, `trainer.py:920`) |
| run record | yes | no (`trainer.py:192-195`) |
| prints | step lines | step lines, peak memory, `steady tps` after `--warmup-steps` |

So a long run in pieces is `resume: "auto"` plus `--stop-after N` each time.
`--steps` with `resume` set still loads the checkpoint's weights but counts
from step 0 and saves nothing; benchmark with `resume: null`.

Verified on CPU: `--stop-after 5` twice then an unbounded launch produced
checkpoints at 5, 10 and the final step 12, with step numbering continuing.

### Changing the mesh on resume

Model and optimizer state reshard onto any mesh: DDP to FSDP, adding `tp`
or `cp`, a different number of pipeline stages (`trainer.py:508-530`). The
dataloader state is one file per data rank. When the number of data ranks
(`dp x dp_replicate x dp_shard x ep`) changes, the streaming loader deals
the rows the old ranks had not consumed to the new ranks
(`torchure/dataloader/remesh.py`, `docs/data.md`): every row of an
in-progress epoch is still read exactly once, in a new order. States it
cannot remesh (checkpoints from before this existed, changed geometry) are
refused with a `ValueError`.

With `checkpointing.resume_dataloader: false` the loader is instead reseeded
with `seed + step`: a fresh order that can repeat documents the run has
already seen. Runs on a `data.replay` loader keep a global position and
resume exactly on any number of data ranks.

Related switches: `resume_scheduler: false` to continue under a different
schedule (a different scheduler class is refused otherwise,
`trainer.py:502-508`); `--flex-cp` is a launch flag, not saved, so repeat it.

Verified on CPU from a `dp: 2` checkpoint: `dp_shard: 2, tp: 2` (FSDP)
resumed with the loader state; `dp: 4` with `resume_dataloader: false`
resumed. (That check predates the remesh path above, when `dp: 4` with
loader state was refused.)

## Preemption: the SIGTERM contract

What the trainer promises (`trainer.py:444-469`, `:829-883`, `:914-935`):

1. The first SIGTERM to any rank sets a flag. Nothing else happens yet.
2. Every `checkpointing.stop_check_every` steps (default `log_every`), and
   at every log and save point, the ranks vote in a collective. If any
   rank was signalled, all of them checkpoint that same step, rank 0
   prints `SIGTERM: checkpointed step N, exiting`, and they exit 0.
3. The wait before the save starts is therefore up to `stop_check_every`
   steps. The check costs a host sync, which is why it is not every step.
4. A second SIGTERM more than 5 s after the first restores the default
   action and kills the process at once, even mid-save. Within 5 s it is
   treated as the same request, because one kill usually arrives twice:
   directly, and again forwarded by torchrun.
5. Before `train()` starts (model build, compile, data startup) and in
   `--steps` mode there is no handler: SIGTERM kills the process.
6. `data.workers` processes ignore SIGTERM so that the trainer has batches
   until its checkpoint; they are killed when the loader closes
   (`torchure/dataloader/mixture.py:368-370`, `:642-650`).

What torchrun adds: on SIGTERM it forwards the signal to its workers, waits
`--shutdown-timeout` seconds (`TORCH_ELASTIC_SHUTDOWN_TIMEOUT`, default 30),
then SIGKILLs them. A large `stop_check_every` times the step time, or a
slow save, exceeds 30 s (`notes/ROADMAP.md`, "known correctness debt"),
which is why `launch.sh` raises it to 300. torchrun itself exits 1 with a
`SignalException` traceback even when every rank saved and exited cleanly:
the trainer's `SIGTERM: checkpointed step N` line is the success signal,
not the exit code.

Budget, for a scheduler's grace period or `sbatch --signal` lead time:

```
lead time >= stop_check_every x seconds per step      (until every rank sees it)
           + one checkpoint save                      (all ranks, to the shared disk)
           + margin
SHUTDOWN_TIMEOUT: above the first two terms, below the lead time
```

If the first term dominates, lower `stop_check_every`; do not raise the
lead time. When the grace period ends the scheduler signals again, and by
rule 4 that kills a save still in flight. The interrupted step directory
is then never published, and `resume: "auto"` falls back to the previous
complete checkpoint.

With `resume: "auto"` the requeued job continues from the SIGTERM
checkpoint. `tests/sigterm.py` (in CI) checks the whole path on two ranks:
one rank signalled, both save the same step, and the resumed run reproduces
the uninterrupted loss curve.

Multi-node: signal torchrun on every node. One is enough for the checkpoint
(the vote is a collective), but the agent that was not signalled then waits
out torchrun's 300 s exit barrier before exiting 0.

Verified on CPU / gloo: SIGTERM to `launch.sh`'s torchrun with `log_every:
200, stop_check_every: 5` checkpointed at a multiple of 5 within seconds
and torchrun exited 1; the same through `slurm_train.sbatch` run under
bash; the two-agent case above, including the 300 s wait.

## Debugging a hang

Check the cheap causes first:

- **Rank count or mesh mismatch.** `validate` turns these into errors at
  startup ("would otherwise surface as a hang or a shape error at step 0",
  `config.py:397-401`). What it cannot catch is a rank that never starts:
  the others block in `init_process_group` until its 10 minute timeout
  (`train.py:90`).
- **Rendezvous port.** A single-rank launch without torchrun uses
  `MASTER_PORT=29500` (`train.py:69`); two such jobs on one box collide.
  torchrun `--standalone` picks its own.
- **Startup, not a hang.** The first step compiles; loaders fill their
  look-ahead windows. `debug_time` lines (`_build_mesh took ...`) show how
  far startup got.
- **A known one.** TP `collective_matmul` hangs at 4B under FSDP 2 x TP 2
  with `sp_dim: seq`, reproduced twice with no error (`notes/TP_H100.md`).

Then collect evidence:

```bash
DEBUG=1 scripts/launch.sh my.json
```

sets `NCCL_DEBUG=INFO` (how the A40 topology problem was found,
`notes/DDP.md`) and torch's NCCL flight recorder
(`TORCH_NCCL_TRACE_BUFFER_SIZE=2000`, `TORCH_NCCL_DUMP_ON_TIMEOUT=1`,
dumps to `/tmp/torchure_nccl_trace_rank_<rank>`), which records each rank's
last collectives so mismatched ordering between ranks is visible. These
variables exist in the installed torch 2.14.1; the dump itself has not been
exercised here.

For Python stacks of a stuck rank, `py-spy dump --pid <rank pid>` works
without restarting (`uvx py-spy dump --pid ...`; not a project dependency).
On this box ptrace is restricted (`kernel.yama.ptrace_scope = 1`), so it
needs sudo. Nothing in the trainer installs `faulthandler` or a watchdog.

To narrow it down without GPUs: the same mesh usually runs on CPU over
gloo with a tiny model (`GPUS= scripts/launch.sh`, configs as in
`tests/trainer.py:write_inputs`). A hang that reproduces there is ordering
or logic; one that does not is NCCL, bf16 or real concurrency.

## GPU checks that CI does not run

```bash
uv run --no-sync scripts/gpu_check.py 2 3
```

runs `tests/fused_linear_ce.py`, `tests/triton_kernels.py`, `tests/flex_cp.py` under torchrun on two
ranks, and `tests/bench_train.py --smoke`, after confirming the named GPUs
are idle and again before each step. Verified: argument handling, the
refusal path against real `nvidia-smi`, `--dry-run` output, and
`bench_train.py --smoke` on CPU / gloo. The script has not been run on GPUs.
