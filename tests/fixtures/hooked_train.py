"""
`torchure.train.train` with test hooks, for tests that need a run to
misbehave on cue (tests/observability.py, tests/sigterm.py). same arguments
as the real entrypoint; the hooks come from the environment so the trainer
itself carries no test code:

    TORCHURE_TEST_HOOKS='{"nan": {"rank": 1, "step": 7}}' \
        python tests/fixtures/hooked_train.py --config c.json --backend gloo

hooks (steps are 1-based optimizer steps, as logged):
    sleep   seconds every rank sleeps after each step (slow steps)
    tick    rank 0 prints "tick <step>" after each step
    nan     {"rank", "step"}: that rank's loss is nan on that step
    spike   {"from", "to", "factor"}: every rank's loss is scaled on those steps
    drift   {"rank", "step", "delta"}: that rank adds delta to the final
            norm's weight before that step (a tp-replicated param)

it also teaches config.SCHEMA the keys the trainer reads with .get
(`perf`, `monitor`, `checkpointing.stop_check_seconds`), if config.py does
not know them yet, so a test config can set them.
"""

import faulthandler
import json
import os
import signal
import time

import torch

import torchure.config as config
from torchure.train import train
from torchure.train.trainer import Trainer

# SIGUSR1 dumps every thread's stack to stderr (in spawned data workers too,
# which import this file as their main module): for a test that finds a hang
faulthandler.register(signal.SIGUSR1, all_threads=True)

HOOKS = json.loads(os.environ.get("TORCHURE_TEST_HOOKS", "{}"))
RANK = int(os.environ.get("RANK", 0))

config.SCHEMA.setdefault("perf", {"peak_tflops": None, "profile_sync": False})
config.SCHEMA.setdefault("monitor", {"spike_factor": 1.5, "spike_ema": 0.9, "spike_warmup": 5})
config.SCHEMA["checkpointing"].setdefault("stop_check_seconds", 10.0)

_train_step = Trainer.train_step


def train_step(self):
    step = self._hook_step = getattr(self, "_hook_step", self.start_step) + 1
    scale = None
    nan, spike, drift = HOOKS.get("nan"), HOOKS.get("spike"), HOOKS.get("drift")
    if nan and nan["rank"] == RANK and nan["step"] == step:
        scale = float("nan")
    if spike and spike["from"] <= step <= spike["to"]:
        scale = spike["factor"]
    if drift and drift["rank"] == RANK and drift["step"] == step:
        with torch.no_grad():
            self.model.norm.weight.add_(drift["delta"])
    if scale is not None:
        compute_loss = self.objective.compute_loss
        self.objective.compute_loss = lambda model, batch: compute_loss(model, batch) * scale
    try:
        out = _train_step(self)
    finally:
        if scale is not None:
            # back to the class's method
            del self.objective.compute_loss
    if HOOKS.get("sleep"):
        time.sleep(HOOKS["sleep"])
    if HOOKS.get("tick") and RANK == 0:
        print(f"tick {step}", flush=True)
    return out


Trainer.train_step = train_step

if __name__ == "__main__":
    train.main()
