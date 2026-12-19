"""
where the wall time goes: startup stages once, step phases every log window.

    timer = PhaseTimer()
    timer.start()
    batch = next(prefetcher);  timer.lap("data")
    loss.backward();           timer.lap("forward_backward")
    ...
    seconds = timer.flush()    # {phase: seconds since the last flush}

`lap(phase)` charges the time since the previous lap (or start) to `phase`:
one clock read, no allocation, so it can sit on the hot path. the phases of
a window always add up to the window's wall time.

what the numbers mean on cuda. kernels are queued, not run, by the python
thread, so WITHOUT a synchronize a phase's number is the time the host spent
in it: launching its kernels, plus any wait it happened to block on. gpu work
queued in one phase is paid for by the first later phase that blocks on the
device (a collective that waits, an `.item()`, the log point's `.tolist()`).
so by default:

    data              exact: the host blocked on the loader (cpu work)
    forward_backward, the host's share only; a lower bound on each. their
    grad_sync,        gpu time surfaces in whichever phase blocks next,
    optimizer         often `logging` or `stop_check`
    logging, eval,    exact from their first host sync on
    checkpoint

that is still enough to see a starved loader, a slow log point or a slow
checkpoint, and it costs nothing. `sync=True` (config `perf.profile_sync`)
calls torch.cuda.synchronize() at every lap, which makes each phase's number
its true wall time and slows the run (the host can no longer queue ahead):
for a diagnosis run, not for training. on cpu every number is exact either way.
"""

import functools
import os
import time

import torch

# the step loop's phases, in the order they run
PHASES = (
    "data", "forward_backward", "grad_sync", "optimizer",
    "stop_check", "logging", "eval", "checkpoint",
)


class PhaseTimer:
    def __init__(self, sync: bool = False):
        # synchronize only where there is a device queue to drain
        self.sync = sync and torch.cuda.is_available()
        self.totals: dict[str, float] = {}
        self._last = time.perf_counter()

    def _now(self) -> float:
        if self.sync:
            torch.cuda.synchronize()
        return time.perf_counter()

    def start(self) -> None:
        """drop the time since the last lap (it belongs to no phase)."""
        self._last = self._now()

    def lap(self, phase: str) -> None:
        now = self._now()
        self.totals[phase] = self.totals.get(phase, 0.0) + now - self._last
        self._last = now

    def flush(self) -> dict[str, float]:
        """seconds per phase since the last flush; starts the next window."""
        totals, self.totals = self.totals, {}
        return totals


# startup stages of this process, name -> seconds (a stage run twice adds up)
STARTUP: dict[str, float] = {}


def timed(name: str):
    """
    record how long the decorated startup stage took under `name` in
    STARTUP (it goes into the run record's start event), and print it on
    rank 0. exact on cuda too: these stages end on the host.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - t0
                STARTUP[name] = STARTUP.get(name, 0.0) + elapsed
                if os.environ.get("RANK", "0") == "0":
                    print(f"startup: {name} {elapsed:.2f}s")
        return wrapper
    return decorator
