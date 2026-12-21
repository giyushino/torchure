"""
the CUDA-only checks ci cannot run, on the gpus you name:

    uv run --no-sync scripts/gpu_check.py 2 3
    uv run --no-sync scripts/gpu_check.py 2 3 --dry-run     # print, launch nothing
    uv run --no-sync scripts/gpu_check.py 2 3 --check-only  # only the idle check

    1. tests/fused_linear_ce.py            fused linear + CE vs the plain head, bf16 (1 gpu)
    2. tests/triton_kernels.py             QK-norm + RoPE and KDA kernels vs pytorch, values
                                           and grads (1 gpu)
    3. tests/flex_cp.py under torchrun     compiled flex ring attention vs full attention,
                                           2 ranks over nccl (2 gpus)
    4. tests/bench_train.py --smoke        the real trainer on 2 ranks: cp zigzag vs
                                           contiguous, pp 1f1b vs gpipe, loss parity (2 gpus)

gpu ids are nvidia-smi indices (`2 3` or `2,3`). with one id only steps 1
and 2 run. it refuses to start, and stops between steps, if a named gpu shows
more than --max-used-mib of memory in use: someone else's job is there.
nothing here checks who owns the memory, so run it only when your own jobs
on those gpus are finished.

--lock-template takes one flock per gpu (lowest id first) for the whole
run, for boxes where sessions share gpus by lock file, e.g.
`--lock-template /tmp/torchure-gpu{}.lock`.

exit code: 0 all ran and passed, 1 a check failed, 2 refused (busy gpu, bad
arguments, no nvidia-smi).
"""

import argparse
import fcntl
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def refuse(message: str) -> None:
    print(f"refusing: {message}", file=sys.stderr)
    sys.exit(2)


def gpu_memory() -> dict[int, tuple[int, int]]:
    """{index: (MiB used, MiB total)} for every gpu nvidia-smi lists."""
    smi = os.environ.get("NVIDIA_SMI", "nvidia-smi")
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as e:
        refuse(f"cannot query {smi}: {e}")
    table = {}
    for line in out.strip().splitlines():
        index, used, total = (int(field) for field in line.split(","))
        table[index] = (used, total)
    return table


def busy(gpus: list[int], max_used_mib: int) -> list[str]:
    """one message per named gpu that is missing or in use; empty when all are idle."""
    table = gpu_memory()
    problems = []
    for gpu in gpus:
        if gpu not in table:
            problems.append(f"gpu {gpu}: not on this machine (nvidia-smi lists {sorted(table)})")
        elif table[gpu][0] > max_used_mib:
            problems.append(
                f"gpu {gpu}: {table[gpu][0]} MiB of {table[gpu][1]} in use (limit {max_used_mib})"
            )
    return problems


def parse_gpus(values: list[str]) -> list[int]:
    ids = [part for value in values for part in value.split(",") if part]
    if not ids or not all(part.isdigit() for part in ids):
        refuse(f"gpu ids must be nvidia-smi indices, got {values}")
    gpus = [int(part) for part in ids]
    if len(set(gpus)) != len(gpus):
        refuse(f"gpu ids repeat: {gpus}")
    return gpus


def steps(gpus: list[int], out: Path, python: str) -> list[tuple[str, list[int], list[str]]]:
    """(name, gpus it sees, command), in order."""
    plan = [
        ("fused_linear_ce", gpus[:1], [python, "tests/fused_linear_ce.py"]),
        ("triton_kernels", gpus[:1], [python, "tests/triton_kernels.py"]),
    ]
    if len(gpus) >= 2:
        pair = gpus[:2]
        plan += [
            ("flex_cp", pair, [python, "-m", "torch.distributed.run", "--standalone",
                               "--nproc-per-node", "2", "tests/flex_cp.py"]),
            # --out is opened exclusively: a new path every run
            ("bench_train_smoke", pair, [python, "tests/bench_train.py", "--smoke",
                                         "--out", str(out / "smoke.json")]),
        ]
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gpus", nargs="+", help="nvidia-smi indices, space or comma separated")
    parser.add_argument("--max-used-mib", type=int, default=500,
                        help="a gpu with more memory in use than this is someone else's (default 500)")
    parser.add_argument("--out", type=Path,
                        help="directory for logs and smoke.json (default /tmp/torchure-gpu-check-<time>)")
    parser.add_argument("--timeout", type=float, default=900, help="seconds per step (default 900)")
    parser.add_argument("--lock-template", help="flock this path per gpu, {} = the gpu id")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the checks")
    parser.add_argument("--dry-run", action="store_true", help="print the commands; launch nothing")
    parser.add_argument("--check-only", action="store_true",
                        help="only test that the gpus are idle (exit 0) or not (exit 2)")
    args = parser.parse_args()
    gpus = parse_gpus(args.gpus)

    locks = []
    if args.lock_template and not args.dry_run:
        for gpu in sorted(gpus):
            path = args.lock_template.format(gpu)
            print(f"waiting for {path}", flush=True)
            handle = open(path, "w")  # noqa: SIM115 (held until exit)
            fcntl.flock(handle, fcntl.LOCK_EX)
            locks.append(handle)

    problems = busy(gpus, args.max_used_mib)
    if problems:
        print("refusing to start:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    print(f"gpus {gpus}: idle (<= {args.max_used_mib} MiB in use)")
    if args.check_only:
        return 0

    out = args.out or Path(f"/tmp/torchure-gpu-check-{time.strftime('%Y%m%d-%H%M%S')}")
    plan = steps(gpus, out, args.python)
    if len(gpus) < 2:
        print("one gpu named: flex_cp and bench_train --smoke need two and are SKIPPED")
    results = []
    for name, visible, cmd in plan:
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, visible)),
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])),
        }
        shown = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(cmd)}"
        if args.dry_run:
            print(f"would run [{name}]: {shown}")
            continue
        # again before every step: the gpus were free between ours
        problems = busy(visible, args.max_used_mib)
        if problems:
            print(f"stopping before {name}:\n  " + "\n  ".join(problems), file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        log = out / f"{name}.log"
        print(f"[{name}] {shown}  (log: {log})", flush=True)
        t0 = time.monotonic()
        with log.open("w") as f:
            try:
                code = subprocess.run(
                    cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=args.timeout,
                    start_new_session=True,
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        status = "PASS" if code == 0 else f"FAIL ({code})"
        results.append((name, status))
        print(f"[{name}] {status} in {time.monotonic() - t0:.0f}s", flush=True)
        if code != 0:
            print("\n".join(log.read_text(errors="replace").splitlines()[-30:]))
    if args.dry_run:
        return 0
    print("\nsummary: " + ", ".join(f"{name} {status}" for name, status in results))
    return 0 if all(status == "PASS" for _, status in results) else 1


if __name__ == "__main__":
    sys.exit(main())
