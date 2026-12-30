"""
run the ci test list locally: one command instead of reading ci.yml.

    uv run --no-sync tests/run_all.py              # everything ci runs
    uv run --no-sync tests/run_all.py --quick      # ~2 minute pre-commit subset
    uv run --no-sync tests/run_all.py --only fsdp --only trainer
    uv run --no-sync tests/run_all.py --list       # what would run, and how

the list is parsed out of `.github/workflows/ci.yml` (every
`run: uv run --no-sync tests/<x>.py [args]` line, and scripts/<x>.py
self-checks), so it cannot drift from ci. each test is a standalone script run with this interpreter, the repo
root first on PYTHONPATH, CUDA hidden and one OpenMP / MKL thread per
process (several tests spawn 8-16 ranks).

tests run `--jobs` at a time. what stops two of them sharing a gloo
rendezvous port depends on how the test picks it, read from its source:

    env     os.environ.setdefault("MASTER_PORT", ...): the runner exports a
            free port of its own for each test
    flag    the test takes --port-base: the runner passes a block of its own
    fixed   the port is computed in the test (a constant or 29x00 + pid %
            200, counting up per scenario; neighbouring ranges overlap), so
            the runner cannot move it: these run one at a time
    none    no process group

a test that fails with an address-in-use / rendezvous error is retried
once: someone else on the box may hold the port. stdlib only.
"""

import argparse
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CI = ROOT / ".github" / "workflows" / "ci.yml"
RUN_LINE = re.compile(r"^\s*(?:-\s*)?run:\s*uv run --no-sync ((?:tests|scripts)/[\w./-]+\.py)(.*)$")
NAME_LINE = re.compile(r"^\s*- name:\s*(.*)$")
JOB_LINE = re.compile(r"^  ([\w-]+):\s*$")

# the pre-commit subset: every suite that takes well under a minute, which
# leaves out the five long ones (sharded_checkpoint, tensor_parallel,
# context_parallel, pipeline_parallel, trainer: 2-17 minutes each, timings in
# docs/testing.md). it still covers config, mesh math, collectives, the
# loaders, checkpoint roundtrip, ddp / fsdp / ep grads, the model contracts
# and the SIGTERM path through the real trainer. a test added to ci.yml is
# not quick until it is listed here; names must exist in ci.yml.
QUICK = (
    "tests/config.py",
    "tests/placement.py",
    "tests/collective.py",
    "tests/mixture_loader.py",
    "tests/data_sources.py",
    "tests/doc_mask.py",
    "tests/checkpointer.py",
    "tests/data_parallel.py",
    "tests/grad_helper.py",
    "tests/fsdp2.py",
    "tests/missing_grads.py",
    "tests/expert_parallel.py",
    "tests/muon.py",
    "tests/hyperball.py",
    "tests/models.py",
    "tests/experimental_archs.py",
    "tests/hf_import.py",
    "tests/lora.py",
    "tests/sigterm.py",
    "scripts/bench_readme.py",
)

# ports the runner hands out: above every range a test computes for itself
# (29100..30100 plus one per scenario) and below linux's ephemeral range
# (32768+), which gloo's pairwise connections use. each is probed first:
# other services live in this range on shared boxes
ENV_PORTS = range(30300, 30700)
# tests/trainer.py advances its port by up to 8 per scenario: about 300 in
# all. a block is only handed out if every port in it is free right now
FLAG_PORT_SPAN = 400
FLAG_PORT_BASES = range(30700, 32768 - FLAG_PORT_SPAN, FLAG_PORT_SPAN)
ADDRESS_ERROR = re.compile(
    r"address already in use|EADDRINUSE|errno[ =:]*98|failed to listen|"
    r"connection refused|timed out waiting for .*clients|client socket has timed out",
    re.IGNORECASE,
)


@dataclass
class Test:
    script: str
    args: list[str]
    name: str
    job: str
    ports: str = "none"
    status: str = "pending"   # pending | running | PASS | FAIL | TIMEOUT
    seconds: float = 0.0
    attempts: int = 0
    log: Path | None = None
    note: str = ""
    proc: subprocess.Popen | None = field(default=None, repr=False)
    started: float = 0.0

    @property
    def label(self) -> str:
        return " ".join([self.script, *self.args])


def port_policy(source: str) -> str:
    if "--port-base" in source:
        return "flag"
    if "MASTER_PORT" not in source and "init_process_group" not in source:
        return "none"
    # an assignment (os.environ["MASTER_PORT"] = ..., or an env dict for a
    # child) overrides whatever the runner exports
    if re.search(r"""["']MASTER_PORT["']\s*(\]\s*=|:)""", source):
        return "fixed"
    if "setdefault(\"MASTER_PORT\"" in source or "setdefault('MASTER_PORT'" in source:
        return "env"
    return "fixed"


def ci_tests(ci: Path = CI) -> list[Test]:
    tests, name, job = [], "", ""
    for line in ci.read_text().splitlines():
        if m := JOB_LINE.match(line):
            job = m.group(1)
        elif m := NAME_LINE.match(line):
            name = m.group(1).strip().strip("\"'")
        elif m := RUN_LINE.match(line):
            script, args = m.group(1), shlex.split(m.group(2))
            path = ROOT / script
            if not path.is_file():
                raise SystemExit(f"ci.yml runs {script}, which does not exist")
            tests.append(Test(script, args, name, job, port_policy(path.read_text())))
    if not tests:
        raise SystemExit(f"no `run: uv run --no-sync tests/...` lines found in {ci}")
    if len({t.label for t in tests}) != len(tests):
        raise SystemExit("ci.yml runs the same test line twice")
    missing = [script for script in QUICK if script not in {t.script for t in tests}]
    if missing:
        raise SystemExit(f"QUICK names tests ci.yml does not run: {missing}")
    return tests


def free(port: int) -> bool:
    """nothing is listening on `port` (any interface: the store binds them all)."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("", port))
        except OSError:
            return False
    return True


class Ports:
    """hands each test a port (or block) no other test of this runner has."""

    def __init__(self) -> None:
        # two runners at once start at different offsets
        self.next_env = ENV_PORTS.start + (os.getpid() * 37) % len(ENV_PORTS)
        self.next_base = os.getpid() % len(FLAG_PORT_BASES)

    def env(self) -> int:
        for _ in range(len(ENV_PORTS)):
            port = self.next_env
            self.next_env = ENV_PORTS.start + (port + 1 - ENV_PORTS.start) % len(ENV_PORTS)
            if free(port):
                return port
        raise SystemExit(f"no free port in {ENV_PORTS}")

    def base(self) -> int:
        for _ in range(len(FLAG_PORT_BASES)):
            base = FLAG_PORT_BASES[self.next_base]
            self.next_base = (self.next_base + 1) % len(FLAG_PORT_BASES)
            if all(free(port) for port in range(base, base + FLAG_PORT_SPAN)):
                return base
        raise SystemExit(f"no free block of {FLAG_PORT_SPAN} ports in {FLAG_PORT_BASES}")


def start(test: Test, python: str, log_dir: Path, ports: Ports) -> None:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
    }
    # a stale MASTER_PORT from the caller's shell would be shared by every test
    env.pop("MASTER_PORT", None)
    cmd = [python, test.script, *test.args]
    if test.ports == "env":
        env["MASTER_PORT"] = str(ports.env())
        test.note = f"MASTER_PORT={env['MASTER_PORT']}"
    elif test.ports == "flag":
        cmd += ["--port-base", str(ports.base())]
        test.note = " ".join(cmd[-2:])
    test.attempts += 1
    stem = test.script.removeprefix("tests/").removesuffix(".py").replace("/", "_")
    test.log = log_dir / (f"{stem}.log" if test.attempts == 1 else f"{stem}.retry{test.attempts - 1}.log")
    test.started = time.monotonic()
    test.status = "running"
    with test.log.open("w") as out:
        out.write(f"$ {shlex.join(cmd)}  # {test.note or 'no port'}\n")
        out.flush()
        # own session: a timeout kills the ranks the test spawned as well
        test.proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )


def kill(test: Test) -> None:
    if test.proc is not None and test.proc.poll() is None:
        try:
            os.killpg(test.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        test.proc.wait()


def tail(path: Path, lines: int) -> str:
    text = path.read_text(errors="replace").splitlines()
    return "\n".join(text[-lines:])


def run(tests: list[Test], args: argparse.Namespace, log_dir: Path) -> None:
    ports = Ports()
    # the serial lane and the long suites first, so they are not what the
    # run waits on at the end
    order = {"fixed": 0, "flag": 0, "env": 1, "none": 1}
    pending = sorted(tests, key=lambda t: order[t.ports])
    running: list[Test] = []
    done = 0
    try:
        while pending or running:
            for test in list(pending):
                if len(running) >= args.jobs:
                    break
                if test.ports == "fixed" and any(r.ports == "fixed" for r in running):
                    continue
                pending.remove(test)
                start(test, args.python, log_dir, ports)
                running.append(test)
            time.sleep(0.2)
            for test in list(running):
                code = test.proc.poll()
                elapsed = time.monotonic() - test.started
                if code is None and elapsed < args.timeout:
                    continue
                running.remove(test)
                test.seconds += elapsed
                if code is None:
                    kill(test)
                    test.status = "TIMEOUT"
                elif code == 0:
                    test.status = "PASS"
                elif test.attempts <= args.retries and ADDRESS_ERROR.search(tail(test.log, 80)):
                    print(f"  retry {test.label}: rendezvous / port error ({test.log})", flush=True)
                    test.status = "pending"
                    pending.insert(0, test)
                    continue
                else:
                    test.status = "FAIL"
                done += 1
                retried = f" (attempt {test.attempts})" if test.attempts > 1 else ""
                print(f"[{done}/{len(tests)}] {test.status:7} {test.seconds:7.1f}s  {test.label}{retried}",
                      flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted: killing running tests", flush=True)
        raise
    finally:
        for test in running:
            kill(test)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="the ~2 minute pre-commit subset (QUICK)")
    parser.add_argument("--only", action="append", default=[], metavar="SUBSTR",
                        help="run tests whose script path contains this (repeatable)")
    parser.add_argument("--jobs", "-j", type=int, default=4,
                        help="tests running at once (default 4; fixed-port tests still run one at a time)")
    parser.add_argument("--timeout", type=float, default=2400, help="seconds per test (default 2400)")
    parser.add_argument("--retries", type=int, default=1,
                        help="reruns of a test that failed on a port / rendezvous error (default 1)")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter for the tests (default: the one running this script)")
    parser.add_argument("--log-dir", type=Path, help="where the per-test logs go (default: a new temp dir)")
    parser.add_argument("--tail", type=int, default=30, help="lines of each failing log to print")
    parser.add_argument("--json", type=Path, help="also write statuses and timings here")
    parser.add_argument("--list", action="store_true", help="print the selected tests and exit")
    parser.add_argument("--ci", type=Path, default=CI, help="the workflow file to read the list from")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")

    tests = ci_tests(args.ci)
    if args.quick:
        tests = [t for t in tests if t.script in QUICK]
    if args.only:
        tests = [t for t in tests if any(s in t.script for s in args.only)]
    if not tests:
        parser.error("no test selected")
    if args.list:
        for t in tests:
            print(f"{t.job:17} {t.ports:5}  {t.label}")
        print(f"{len(tests)} tests; fixed-port tests run one at a time")
        return 0

    log_dir = args.log_dir or Path(tempfile.mkdtemp(prefix="torchure-tests-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(tests)} tests, {args.jobs} at a time, logs in {log_dir}", flush=True)
    t0 = time.monotonic()
    try:
        run(tests, args, log_dir)
    except KeyboardInterrupt:
        return 130
    wall = time.monotonic() - t0

    failed = [t for t in tests if t.status != "PASS"]
    for t in failed:
        print(f"\n--- {t.status}: {t.label} ({t.log}) ---\n{tail(t.log, args.tail)}")
    print("\nsummary")
    for t in tests:
        retried = f"  retried x{t.attempts - 1}" if t.attempts > 1 else ""
        print(f"  {t.status:7} {t.seconds:7.1f}s  {t.ports:5}  {t.label}{retried}")
    print(f"{len(tests) - len(failed)}/{len(tests)} passed in {wall:.0f}s wall "
          f"({sum(t.seconds for t in tests):.0f}s summed), logs in {log_dir}")
    if args.json:
        args.json.write_text(json.dumps({
            "wall_seconds": round(wall, 1), "jobs": args.jobs, "python": args.python,
            "tests": [{"script": t.script, "args": t.args, "job": t.job, "ports": t.ports,
                       "status": t.status, "seconds": round(t.seconds, 1), "attempts": t.attempts,
                       "log": str(t.log)} for t in tests],
        }, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
