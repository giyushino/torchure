# Observability: preflight, profile, MFU, non-finite stops, stop checks

What the trainer reports about a run besides its loss, and where each number
comes from. Code: `torchure/train/{trainer,preflight}.py`,
`torchure/profiling/{phases,flops}.py`, `torchure/dataloader/prefetcher.py`.
Tests: `tests/observability.py`, `tests/sigterm.py`,
`tests/data_workers_sigterm.py`.

## Config keys

Read by the trainer with defaults, so a config without them behaves as below.

| key | default | meaning |
|---|---|---|
| `perf.peak_tflops` | `null` | dense bf16 peak of ONE device, TFLOP/s (835 H100 NVL, 989 H100 SXM in the README's tables). `null`: no MFU |
| `perf.profile_sync` | `false` | `torch.cuda.synchronize()` at every phase boundary: exact per-phase times, slower run |
| `monitor.spike_factor` | `1.5` | flag a log window whose loss exceeds this x the running mean. `null`: off |
| `monitor.spike_ema` | `0.9` | decay of that running mean, per log window |
| `monitor.spike_warmup` | `5` | windows the mean must have seen before anything is flagged |
| `checkpointing.stop_check_seconds` | `10.0` | wall time between SIGTERM / non-finite checks. `null`: log points only (the old default) |
| `checkpointing.stop_check_every` | `null` | if set, a fixed step interval instead, as before |

## `--dry-run`

    uv run torchrun --nproc-per-node 8 -m torchure.train.train --config c.json --dry-run

Run it under the launcher and rank count of the real job. Every rank loads
and validates the config, builds the mesh, builds the model on the meta
device and cuts it the way the run would (pipeline stages, tensor and expert
parallel shapes, the context parallel plan; FSDP's shards are counted, not
allocated), opens the data source or mix and reads one batch, and opens and
reads the eval sources. One small collective then crosses every mesh axis.
Rank 0 prints parameters, accumulation steps, tokens per step, total tokens,
FLOPs per token (or why they are not counted), a throughput ceiling if
`perf.peak_tflops` is set, and per rank the bytes of parameters, gradients
and optimizer state. Exit status 0; no step, checkpoint, run record or W&B
run. A token-budget eval or replay source does build its token cache, which
the run then reuses.

The memory figure is parameters + gradients + optimizer state only (AdamW:
two more copies; an optimizer the table in `preflight.py` does not know is
printed as unknown). Activations, FSDP's gathered units and buffers are not
in it.

## Per-phase time and loader wait (`time/*`, `data_wait/*`)

At every log point the train event carries, in seconds per step over the
window:

- `time/data`, `time/forward_backward`, `time/grad_sync`, `time/optimizer`,
  `time/stop_check`, `time/logging`, `time/eval`, `time/checkpoint`,
  `time/other`: rank 0's wall time by phase. They add up to the wall time of
  the window. A save happens after its step is logged, so `time/checkpoint`
  appears in the following window.
- `data_wait/rank<r>`: the time rank r's training thread was blocked on its
  loader. `data_wait/worst` is the longest single wait of any rank in the
  window and `data_wait/worst_rank` whose it was.

On CUDA the phase times are host times unless `perf.profile_sync` is on:
kernels are queued, so GPU work started in one phase is paid for by the next
phase that blocks on the device. `data` and `data_wait/*` are exact either
way (the loader is CPU work), as are `logging`, `eval` and `checkpoint` from
their first host sync on; `forward_backward`, `grad_sync` and `optimizer`
are lower bounds. No synchronize is added by default. See
`profiling/phases.py`.

The startup stages (`startup/build_model`, `startup/compile`, ...) are in the
`start` event and printed by rank 0. They replace `@debug_time`.

## MFU (`perf/mfu`, `perf/tflops`)

`FLOPs/token = 6N + 6 * layers * query_heads * head_dim * (seq_len + 1)`,
the README's convention: N counts the head once, no embedding lookup, and a
looped block once per application. It is computed for `qwen3_dense`,
`looped_qwen3` and `llama3` with the AR objective, causal attention and no
`doc_mask`. For anything else (document masking, `causal: false`, masked
diffusion, olmo3's windows, the MoE models, the VLM, the DiT) nothing is
logged, and startup prints the reason. `perf/tflops` is achieved model
TFLOP/s; `perf/mfu` needs `perf.peak_tflops` and is
`100 * tok/s * FLOPs/token / (ranks * peak)`. The step line gains
`|| mfu=..%`. The README's numbers are reproduced in `tests/observability.py`
(574,029,824 parameters, 4.854 GFLOP/token, 242.8k tok/s on 4 x 835 = 35.3%).

## Stop checks: SIGTERM and non-finite values

A stop check (`Trainer._vote`) is one max-reduce of a small vector over each
mesh axis and one host sync. Every rank learns whether any rank got SIGTERM,
whether any loss or the grad norm since the last log point was non-finite
(and on which rank and step), each rank's loader wait, and when to check
next.

**When.** At every log and save point, as before. In between, rank 0 times
the steps since the last check and puts the number of steps until the next
one in the vote, so that a check comes about every `stop_check_seconds`.
Only rank 0's clock is read: ranks cannot disagree about when to vote (one
voting alone would hang). The first step of a run always checks. With fast
steps this adds one check (step 1); with steps slow enough that a log window
is longer than `stop_check_seconds` it adds at most one host sync per
`stop_check_seconds` or per step, whichever is longer. A single step longer
than the launcher's grace period (torchrun: 30 s) still cannot be
interrupted.

**Cost per step.** No device op, collective or host sync is added to a
step. The non-finite scan runs at the check, over the loss and grad-norm
tensors the loop already holds for logging. The vector is `3 + 3 x ranks`
float64. Not measured on GPUs (this work was CPU-only).

**Non-finite loss or grad norm.** Every save is preceded by a check that
covers every step up to it, so no checkpoint is written at or after a
non-finite step. All ranks stop at the check, rank 0 prints

    ABORT: non-finite loss on rank 1 and global grad norm at step 7; stopped
    every rank at step 8 without saving. the newest checkpoint is step 6, ...

an `abort` event goes to `metrics.jsonl`, and every rank exits with status 3.
The `--steps` benchmark loop has no vote; there the log point's reduced
values, equal on all ranks, stop it (the rank is then not named).

**Loss spikes.** `train/loss_spike` (the ratio) and a `WARNING` line when a
window's loss exceeds `monitor.spike_factor` x the running mean of earlier
windows. Nothing else changes. The mean restarts with the process.

## TP replica drift (`tp/replica_drift`)

At every save under tensor parallel the peers' replicated state is re-synced
from coordinate 0 (`TP.resync`). The largest difference found on any rank is
logged with the save's step, 0.0 included. Nonzero prints a `WARNING` on
rank 0 and a line per drifting rank on stderr.

## Data workers and SIGTERM

`tests/data_workers_sigterm.py` covers a job-wide SIGTERM with
`data.workers > 0`. Findings on main at a18e5e7:

1. If a worker dies (for one, a SIGTERM that lands while a spawned worker is
   still starting, before its init ignores the signal), the pool is broken:
   its manager thread sends the survivors SIGTERM, which they ignore, and
   joins them forever. The trainer checkpoints and then hangs at interpreter
   exit, because Python joins that thread before it runs the `atexit` hook
   that would have killed the workers. Reproduced in 4 of 6 runs.
   `Trainer.close()`, called by the entrypoint before exit, now kills the
   workers first; with it the ranks exit and nothing is left behind.
2. If the ranks are SIGKILLed, the workers and their resource trackers stay
   alive (4 workers and 2 trackers after 15 s). This needs the change below
   in `torchure/dataloader/mixture.py`; the test's hard-kill case fails
   until then and CI runs the test with `--skip-hard-kill`.

Proposed change to `mixture.py` (applied locally, all three cases passed
twice, then reverted: the file belongs to the data work):

```diff
 import multiprocessing
+import multiprocessing.connection
+import threading
@@ def _worker_init(sources: dict) -> None:
     signal.signal(signal.SIGTERM, signal.SIG_IGN)
+    # spawned with SIGTERM blocked (MixtureLoader._submit): one that arrived
+    # while this interpreter was starting is dropped here, not fatal
+    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
+    # a trainer that is SIGKILLed never runs close(): leave with it
+    parent = multiprocessing.parent_process()
+
+    def leave_with_parent() -> None:
+        multiprocessing.connection.wait([parent.sentinel])
+        os._exit(0)
+
+    threading.Thread(target=leave_with_parent, daemon=True).start()
@@ def submitter(name: str, src) -> Callable[[object], Future]:
             if self.workers is not None:
-                return lambda block: self.workers.submit(_worker_fetch, name, block)
+                return lambda block: self._submit(name, block)
@@
+    def _submit(self, name: str, block) -> Future:
+        # the pool spawns workers on demand, here. a child inherits the
+        # signal mask, so it starts with SIGTERM blocked until its init
+        # ignores it
+        old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
+        try:
+            return self.workers.submit(_worker_fetch, name, block)
+        finally:
+            signal.pthread_sigmask(signal.SIG_SETMASK, old)
+
     def close(self) -> None:
         self.pool.shutdown(wait=False, cancel_futures=True)
         if self.workers is not None:
-            # they ignore SIGTERM (see _worker_init), so kill them outright
+            # they ignore SIGTERM (see _worker_init), so kill them outright,
+            # and before shutdown(): a broken pool holds shutdown's lock
+            # while it waits for them to die
             processes = list((getattr(self.workers, "_processes", None) or {}).values())
-            self.workers.shutdown(wait=False, cancel_futures=True)
             for process in processes:
-                if process.is_alive():
-                    process.kill()
+                process.kill()
+            self.workers.shutdown(wait=False, cancel_futures=True)
```
