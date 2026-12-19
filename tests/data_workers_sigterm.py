"""
spawned data workers and SIGTERM: no worker process may outlive a preempted run.

run (cpu, no network; about 1 minute):
    uv run tests/data_workers_sigterm.py

with `data.workers > 0` the loader's blocks are fetched and tokenized by
spawned processes (dataloader/mixture.py). they ignore SIGTERM on purpose: a
job-wide SIGTERM (a scheduler's preemption, torchrun forwarding one) reaches
them too, and the trainer still needs batches until its stop check has
checkpointed. so nothing stops them but `MixtureLoader.close()`, which the
trainer registers with atexit. this checks that it does, on two ranks over
gloo with 2 workers each:

    graceful    SIGTERM to every process of the job, workers included (what
                a scheduler does), once the workers are up. the workers must
                survive it, the ranks must checkpoint the same step and exit
                0, and afterwards no worker (or any other descendant) may be
                left
    early       the same signal while a worker is still starting (the pool
                spawns them on demand, and a spawned interpreter takes
                seconds to reach the line that ignores SIGTERM): that worker
                dies and the pool is broken. the ranks must still exit, not
                hang, and leave no process behind. (whether they exit 0
                depends on the loader having enough fetched to reach the
                stop check; reported, not asserted)
    hard kill   SIGKILL to the ranks only (the grace period ran out, or a
                second SIGTERM). atexit never runs; the workers must notice
                their parent is gone and exit on their own

`--skip-hard-kill` leaves the last case out.

the steps are slowed by tests/fixtures/hooked_train.py so the run is still
going when the signal lands.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sigterm import HOOKED, STOP_LINE, TICK_LINE, WORLD, write_inputs  # noqa: E402

WORKERS = 2


def stat(pid: int) -> tuple[int, str, int] | None:
    """(parent pid, state, start time) of a live process, else None."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return int(fields[1]), fields[0], int(fields[19])


def descendants(root: int) -> dict[int, int]:
    """{pid: start time} of every process below `root`."""
    parents = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit() and (info := stat(int(entry))) is not None:
            parents[int(entry)] = info
    found, frontier = {}, [root]
    while frontier:
        parent = frontier.pop()
        for pid, (ppid, _, started) in parents.items():
            if ppid == parent and pid not in found:
                found[pid] = started
                frontier.append(pid)
    return found


def alive(pids: dict[int, int]) -> list[int]:
    """the pids still running (not gone, not a zombie, not a reused pid)."""
    out = []
    for pid, started in pids.items():
        info = stat(pid)
        if info is not None and info[1] != "Z" and info[2] == started:
            out.append(pid)
    return out


def ignores_sigterm(pid: int) -> bool:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    ignored = int(re.search(r"^SigIgn:\s*(\w+)", status, re.M).group(1), 16)
    return bool(ignored >> (signal.SIGTERM - 1) & 1)


def is_worker(pid: int) -> bool:
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return b"spawn_main" in cmdline


def launch(config: str, port: int) -> list[subprocess.Popen]:
    env = {
        **os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
        "WORLD_SIZE": str(WORLD), "LOCAL_RANK": "0", "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "",
        "TORCHURE_TEST_HOOKS": json.dumps({"sleep": 0.05, "tick": True}),
    }
    return [
        subprocess.Popen(
            [sys.executable, HOOKED, "--config", config, "--backend", "gloo"],
            env={**env, "RANK": str(rank)}, text=True,
            stdout=subprocess.PIPE if rank == 0 else subprocess.DEVNULL,
            stderr=open(f"/tmp/data_workers_sigterm_rank{rank}.err", "w"),
        )
        for rank in range(WORLD)
    ]


def until_tick(proc: subprocess.Popen, step: int) -> None:
    for line in proc.stdout:
        if (m := TICK_LINE.match(line)) and int(m.group(1)) >= step:
            return
    raise AssertionError(f"rank 0 ended before step {step}")


def children_of(procs: list[subprocess.Popen], ready: bool) -> dict[int, int]:
    """
    every process below the ranks. `ready`: wait until each rank has its
    WORKERS workers and all of them ignore SIGTERM (their init has run).
    """
    deadline = time.monotonic() + 60
    while True:
        below, short = {}, None
        for proc in procs:
            mine = descendants(proc.pid)
            up = [pid for pid in mine if is_worker(pid) and ignores_sigterm(pid)]
            if len(up) < WORKERS:
                short = f"rank pid {proc.pid} has {len(up)} initialized workers, expected {WORKERS}"
            below |= mine
        if short is None or not ready:
            return below
        assert time.monotonic() < deadline, short
        time.sleep(0.1)


def finish(procs: list[subprocess.Popen], seconds: float) -> tuple[list[int | None], str]:
    """wait for the ranks; (exit codes, None for one still running; the rest of rank 0's output)."""
    deadline = time.monotonic() + seconds
    while any(proc.poll() is None for proc in procs) and time.monotonic() < deadline:
        time.sleep(0.1)
    codes = [proc.poll() for proc in procs]
    # (not read() on a live rank: a worker holding the pipe open would block it)
    os.set_blocking(procs[0].stdout.fileno(), False)
    try:
        rest = procs[0].stdout.read() or ""
    except (BlockingIOError, TypeError):
        rest = ""
    return codes, rest


def names(pids: list[int]) -> str:
    out = []
    for pid in pids:
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (FileNotFoundError, ProcessLookupError):
            cmdline = "(gone)"
        out.append(f"{pid}: {cmdline[:100]}")
    return "; ".join(out)


def gone(pids: dict[int, int], seconds: float) -> list[int]:
    """the pids still alive after waiting up to `seconds` for them to go."""
    deadline = time.monotonic() + seconds
    while (left := alive(pids)) and time.monotonic() < deadline:
        time.sleep(0.2)
    return left


def cleanup(procs: list[subprocess.Popen], below: dict[int, int]) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.kill()
    for pid in alive(below):
        os.kill(pid, signal.SIGKILL)


def signal_job(procs: list[subprocess.Popen], below: dict[int, int]) -> None:
    """SIGTERM to every process of the job."""
    for pid in below:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for proc in procs:
        proc.send_signal(signal.SIGTERM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-hard-kill", action="store_true")
    args = parser.parse_args()
    tmp = tempfile.mkdtemp(prefix="torchure_workers_")
    port = 30900 + os.getpid() % 200
    failures = []
    try:
        path = write_inputs(tmp)
        with open(path) as f:
            config = json.load(f)
        config["data"]["workers"] = WORKERS
        config["optimizer"]["scheduler"]["total_steps"] = 2000
        with open(path, "w") as f:
            json.dump(config, f)

        # graceful: the whole job is signalled, workers up
        procs, below = launch(path, port), {}
        try:
            until_tick(procs[0], 5)
            below = children_of(procs, ready=True)
            workers = {pid: below[pid] for pid in below if is_worker(pid)}
            # the workers get theirs first, so they can be seen to survive
            # it before the ranks' exit kills them
            for pid in below:
                os.kill(pid, signal.SIGTERM)
            time.sleep(0.5)
            assert len(alive(workers)) == len(workers), "a data worker died of SIGTERM"
            signal_job(procs, below)
            codes, rest = finish(procs, 60)
            assert codes == [0] * WORLD, f"ranks exited with {codes} (None: still running after 60s)"
            stopped = re.search(STOP_LINE.pattern, rest, re.M)
            assert stopped, f"rank 0 reported no SIGTERM checkpoint: {rest[-400:]}"
            left = gone(below, 10)
            assert not left, f"{len(left)} process(es) outlived the run: {names(left)}"
            print(f"[job-wide SIGTERM, {WORKERS} workers x {WORLD} ranks: workers ignore it, ranks "
                  f"checkpoint step {stopped.group(1)} and exit 0, {len(below)} child processes "
                  "all gone] PASS")
        except AssertionError as error:
            failures.append(f"graceful: {error}")
            print(f"[job-wide SIGTERM] FAIL: {error}")
        finally:
            cleanup(procs, below)

        # early: signalled while workers may still be starting
        shutil.rmtree(os.path.join(tmp, "ckpt"), ignore_errors=True)
        procs, below = launch(path, port + 1), {}
        try:
            until_tick(procs[0], 2)
            below = children_of(procs, ready=False)
            starting = [pid for pid in below if is_worker(pid) and not ignores_sigterm(pid)]
            signal_job(procs, below)
            codes, _ = finish(procs, 60)
            assert None not in codes, (
                f"ranks {[r for r, c in enumerate(codes) if c is None]} still running 60s after "
                "SIGTERM: hung at exit"
            )
            left = gone(below, 10)
            assert not left, f"{len(left)} process(es) outlived the run: {names(left)}"
            print(f"[job-wide SIGTERM with {len(starting)} worker(s) still starting: ranks exit "
                  f"(codes {codes}), {len(below)} child processes all gone] PASS")
        except AssertionError as error:
            failures.append(f"early: {error}")
            print(f"[early job-wide SIGTERM] FAIL: {error}")
        finally:
            cleanup(procs, below)

        # hard kill: the ranks die without running any exit code
        shutil.rmtree(os.path.join(tmp, "ckpt"), ignore_errors=True)
        procs, below = (launch(path, port + 2), {}) if not args.skip_hard_kill else ([], {})
        try:
            if procs:
                until_tick(procs[0], 5)
                below = children_of(procs, ready=True)
                for proc in procs:
                    proc.kill()
                for proc in procs:
                    proc.wait(timeout=30)
                left = gone(below, 15)
                workers = [pid for pid in left if is_worker(pid)]
                assert not left, (
                    f"{len(left)} process(es) ({len(workers)} data workers) still running 15s "
                    f"after their rank was SIGKILLed: {names(left)}"
                )
                print(f"[SIGKILL to the ranks: {len(below)} child processes exit on their own] PASS")
        except AssertionError as error:
            failures.append(f"hard kill: {error}")
            print(f"[SIGKILL to the ranks] FAIL: {error}")
        finally:
            cleanup(procs, below)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        sys.exit("\n".join(failures))


if __name__ == "__main__":
    main()
