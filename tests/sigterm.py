"""
the trainer's SIGTERM path, end to end: signal ONE rank of a running job,
every rank checkpoints at the same step and exits cleanly, and a resume from
that checkpoint continues the uninterrupted run's loss curve.

run (no network; on cpu when there is no gpu, as in ci):
    uv run tests/sigterm.py

two ranks over gloo (`train.py --backend gloo`); with cuda they share gpu 0,
so one gpu is enough. three runs of the same tiny config:

    reference     200 steps, never interrupted
    interrupted   SIGTERM to rank 1 only, once rank 0 has logged step 5.
                  ranks vote at every stop check (Trainer._vote),
                  so rank 0 must stop too, on the same step N < 200, with a
                  complete checkpoint at N and exit code 0 on both ranks
    resumed       resume="auto": steps N+1..200 must log the reference's losses

and a fourth with slow steps, the case the stop checks are spaced by wall
time for: 0.25 s per step and a log point only at the very end (as with 60 s
steps and log_every 10, where the next log point is past any launcher's
grace period). with checkpointing.stop_check_seconds 1.0 the ranks must
vote, checkpoint and exit within a few steps of the signal, not at step 200.
its steps are slowed by tests/fixtures/hooked_train.py.
"""

import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

# enough that a cpu run (milliseconds per step) is still going when the signal lands
STEPS = 200
WORLD = 2
STEP_LINE = re.compile(r"^step=(\d+) \|\| loss=([\d.]+)")
STOP_LINE = re.compile(r"^SIGTERM: checkpointed step (\d+), exiting")
TICK_LINE = re.compile(r"^tick (\d+)")
HOOKED = str(Path(__file__).parent / "fixtures" / "hooked_train.py")
# slow case: seconds per step, and the wall time between stop checks
SLOW_STEP = 0.25
SLOW_CHECK = 1.0


def write_inputs(tmp: str) -> str:
    """a jsonl corpus, a word-level tokenizer and the train config; returns the config path."""
    rng = random.Random(0)
    words = "the of and to in a is that it was for on are as with his they at be this".split()
    tok = Tokenizer(models.WordLevel(
        {w: i for i, w in enumerate(["[UNK]", *words])}, unk_token="[UNK]"
    ))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|endoftext|>", "<|fim_pad|>"])
    tokenizer = os.path.join(tmp, "tokenizer.json")
    tok.save(tokenizer)
    data = os.path.join(tmp, "data.jsonl")
    with open(data, "w") as f:
        for _ in range(4000):
            text = " ".join(rng.choice(words) for _ in range(rng.randint(80, 400)))
            f.write(json.dumps({"text": text}) + "\n")
    config = {
        "run_name": "sigterm",
        "model": {
            "name": "qwen3_dense",
            "config": {
                "num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
                "head_dim": 16, "vocab_size": tok.get_vocab_size(),
            },
        },
        "mesh": {"dp": WORLD},
        "compile": False,
        "log_every": 1,
        "optimizer": {
            "name": "adamw",
            "config": {"lr": 1e-3},
            "max_norm": 1.0,
            "scheduler": {"type": "wsd", "warmup_ratio": 0.1, "decay_ratio": 0.1, "total_steps": STEPS},
        },
        "objective": {"name": "AR", "config": {}},
        "data": {
            "source": data, "tokenizer": tokenizer, "eos_token": "<|endoftext|>",
            "pad_token": "<|fim_pad|>", "global_batch_size": 2 * WORLD, "micro_batch_size": 2,
            "seq_len": 128, "fetch_threads": 1,
        },
        # no periodic save lands before the end: the only mid-run checkpoint
        # is the one SIGTERM asks for
        "checkpointing": {"save_steps": 10_000, "dir": os.path.join(tmp, "ckpt"), "resume": "auto"},
    }
    path = os.path.join(tmp, "config.json")
    with open(path, "w") as f:
        json.dump(config, f)
    return path


def run(
    config: str, port: int, sigterm_after: int | None = None, hooks: dict | None = None,
) -> tuple[dict[int, float], int | None]:
    """
    one training job. returns ({step: loss} as rank 0 logged them, the step
    the SIGTERM checkpoint landed on or None). with `sigterm_after`, rank 1
    gets a SIGTERM once rank 0 has logged (or, with `hooks`, ticked) that step.
    `hooks`: run through tests/fixtures/hooked_train.py with these.
    """
    env = {
        **os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
        "WORLD_SIZE": str(WORLD), "LOCAL_RANK": "0", "TOKENIZERS_PARALLELISM": "false",
        # rank 0's step lines must arrive as they are logged: block-buffered,
        # "step 5" would show up after the run had already finished
        "PYTHONUNBUFFERED": "1",
    }
    entry = ["-m", "torchure.train.train"] if hooks is None else [HOOKED]
    if hooks is not None:
        env["TORCHURE_TEST_HOOKS"] = json.dumps(hooks)
    cmd = [sys.executable, *entry, "--config", config, "--backend", "gloo"]
    procs = [
        subprocess.Popen(
            cmd, env={**env, "RANK": str(rank)}, text=True,
            stdout=subprocess.PIPE if rank == 0 else open("/tmp/sigterm_rank1.out", "w"),
            stderr=open(f"/tmp/sigterm_rank{rank}.err", "w"),
        )
        for rank in range(WORLD)
    ]
    losses, stopped, sent = {}, None, False
    tail: list[str] = []
    for line in procs[0].stdout:
        tail = [*tail[-5:], line.rstrip()]
        if m := STEP_LINE.match(line):
            losses[int(m.group(1))] = float(m.group(2))
        if m := (TICK_LINE if hooks else STEP_LINE).match(line):
            if sigterm_after is not None and not sent and int(m.group(1)) >= sigterm_after:
                procs[1].send_signal(signal.SIGTERM)
                sent = True
        elif m := STOP_LINE.match(line):
            stopped = int(m.group(1))
    codes = [p.wait(timeout=120) for p in procs]
    assert codes == [0] * WORLD, f"ranks exited with {codes}; rank 0's last lines: {tail}"
    return losses, stopped


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="torchure_sigterm_")
    port = 29100 + os.getpid() % 200
    try:
        config = write_inputs(tmp)
        ckpt = os.path.join(tmp, "ckpt", "sigterm")

        reference, stopped = run(config, port)
        assert stopped is None and sorted(reference) == list(range(1, STEPS + 1)), (
            f"the reference run logged steps {sorted(reference)}"
        )
        shutil.rmtree(ckpt)

        first, stopped = run(config, port + 1, sigterm_after=5)
        assert stopped is not None, "no rank reported a SIGTERM checkpoint"
        assert 5 <= stopped < STEPS, f"SIGTERM landed at step {stopped}: too late to test a resume"
        assert max(first) == stopped, f"rank 0 kept training past step {stopped}: {max(first)}"
        saved = sorted(os.listdir(os.path.join(ckpt, str(stopped), "published")))
        done = [f".done{rank}of{WORLD}" for rank in range(WORLD)]
        assert all(marker in saved for marker in done), f"checkpoint {stopped} is incomplete: {saved}"
        checkpoints = [entry for entry in os.listdir(ckpt) if entry.isdigit()]
        assert checkpoints == [str(stopped)], f"unexpected checkpoints {checkpoints}"
        print(f"[sigterm to rank 1 -> every rank checkpoints step {stopped} and exits 0] PASS")

        second, _ = run(config, port + 2)
        assert sorted(second) == list(range(stopped + 1, STEPS + 1)), (
            f"the resumed run logged steps {sorted(second)}, expected {stopped + 1}..{STEPS}"
        )
        curve = {**first, **second}
        worst = max(abs(curve[s] - reference[s]) for s in reference)
        # 4 logged decimals; the kernels are deterministic on one device
        assert worst <= 2e-3, f"interrupted + resumed loss curve is off by {worst:.4f}"
        print(f"[resume continues the uninterrupted loss curve (max diff {worst:.4f})] PASS")

        # slow steps, no log point before the end: the stop checks are timed
        with open(config) as f:
            slow = json.load(f)
        slow["run_name"] = "slow"
        slow["log_every"] = 10_000
        slow["checkpointing"]["stop_check_seconds"] = SLOW_CHECK
        slow_config = os.path.join(tmp, "slow.json")
        with open(slow_config, "w") as f:
            json.dump(slow, f)
        signalled = 8
        t0 = time.perf_counter()
        _, stopped = run(slow_config, port + 3, sigterm_after=signalled,
                         hooks={"sleep": SLOW_STEP, "tick": True})
        elapsed = time.perf_counter() - t0
        assert stopped is not None, "slow steps: no rank reported a SIGTERM checkpoint"
        # a check every SLOW_CHECK / SLOW_STEP = 4 steps: the signal is seen
        # at the next one, with slack for a loaded box stretching a step
        assert signalled <= stopped <= signalled + 12, (
            f"slow steps: SIGTERM after step {signalled} was answered at step {stopped}; "
            f"stop checks should come every ~{SLOW_CHECK / SLOW_STEP:.0f} steps"
        )
        assert elapsed < 0.5 * STEPS * SLOW_STEP, f"slow steps: the run took {elapsed:.0f}s"
        slow_ckpt = os.path.join(tmp, "ckpt", "slow")
        saved = sorted(os.listdir(os.path.join(slow_ckpt, str(stopped), "published")))
        assert all(marker in saved for marker in done), f"checkpoint {stopped} is incomplete: {saved}"
        print(f"[{SLOW_STEP}s steps, log point only at step {STEPS}: SIGTERM after step "
              f"{signalled} -> checkpoint at step {stopped}] PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
