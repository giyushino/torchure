"""
where the time from launch to the first steady step goes, per rank (not in
ci). wraps the trainer's startup phases with wall-clock timers, builds the
trainer the way train.py does (not as a --steps benchmark: eval batches and
the run record are part of a real start), then times the first three steps.

    T0=$(date +%s.%N) uv run torchrun --standalone --nproc-per-node 2 tests/bench_startup.py \
        --config configs/experiments/qwen3_dense_reference_2xh100.json --t0 $T0 --out startup.json

--t0 is the launch time taken in the shell, so the torchrun spawn and the
interpreter start are counted too. overrides are tests/bench_train.py's.
checkpoints go to a temporary directory and wandb is off.
"""

import time

PROCESS_START = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import tempfile  # noqa: E402
from datetime import timedelta  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

TORCH_IMPORTED = time.time()

from bench_train import override  # noqa: E402

import torchure.train.trainer as trainer_module  # noqa: E402
from torchure.config import load_config  # noqa: E402
from torchure.train.parallelize import ParallelContext  # noqa: E402

IMPORTED = time.time()
phases: list[tuple[str, float]] = []


def timed(owner, attr, label=None):
    fn = getattr(owner, attr)

    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            return fn(*args, **kwargs)
        finally:
            phases.append((label or attr, time.time() - start))

    setattr(owner, attr, wrapper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=JSON")
    parser.add_argument("--t0", type=float, help="launch time (date +%%s.%%N) from the shell")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29518"), ("RANK", "0"),
                        ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"), ("NCCL_P2P_LEVEL", "SYS")):
        os.environ.setdefault(name, value)
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])

    start = time.time()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo",
                            timeout=timedelta(minutes=10))
    phases.append(("init_process_group", time.time() - start))

    Trainer = trainer_module.Trainer
    for owner, attr in (
        (Trainer, "_build_mesh"), (trainer_module, "load_tokenizer"),
        (ParallelContext, "build_model"), (ParallelContext, "compile"),
        (trainer_module, "build_optimizer"), (Trainer, "_build_dataloader"),
        (Trainer, "_load_eval_batches"), (Trainer, "_resume"),
        (trainer_module, "RunRecord"), (trainer_module, "CUDAPrefetcher"),
    ):
        timed(owner, attr)

    cfg, env = load_config(args.config), {}
    for item in args.set:
        override(cfg, env, item)
    cfg["wandb"]["enabled"] = False
    # every rank must agree on the directory: derive it from the launch, not mkdtemp
    tmp = Path(tempfile.gettempdir()) / f"torchure-startup-{os.environ.get('MASTER_PORT', os.getppid())}"
    tmp.mkdir(exist_ok=True)
    cfg["checkpointing"].update(dir=str(tmp), resume=None)
    path = tmp / f"run{rank}.json"
    path.write_text(json.dumps(cfg))

    start = time.time()
    trainer = Trainer(str(path), rank=rank, local_rank=local_rank, world_size=world)
    init = time.time() - start
    named = sum(seconds for name, seconds in phases if name != "init_process_group")
    phases.append(("trainer init, other", init - named))
    for i in range(args.steps):
        start = time.time()
        trainer.train_step()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        phases.append((f"step {i + 1}", time.time() - start))
    trainer.checkpointer.wait()
    trainer.dataloader.close()
    dist.destroy_process_group()

    report = {"rank": rank, "world": world, "phases": {}}
    if args.t0:
        report["phases"]["launcher spawn + interpreter start"] = PROCESS_START - args.t0
    report["phases"]["import torch"] = TORCH_IMPORTED - PROCESS_START
    report["phases"]["import torchure"] = IMPORTED - TORCH_IMPORTED
    for name, seconds in phases:
        report["phases"][name] = report["phases"].get(name, 0.0) + seconds
    steady = report["phases"][f"step {args.steps}"]
    report["launch_to_first_step_done"] = sum(
        v for k, v in report["phases"].items() if not k.startswith("step") or k == "step 1"
    )
    report["first_step_over_steady"] = report["phases"]["step 1"] - steady
    lines = [f"rank {rank}: {report['launch_to_first_step_done']:.1f} s from launch to the end of "
             f"step 1 (step 1 costs {report['first_step_over_steady']:.1f} s more than step {args.steps})"]
    lines += [f"  {name:38s}{seconds:8.2f} s" for name, seconds in report["phases"].items()]
    print("\n".join(lines), flush=True)
    if args.out:
        args.out.with_suffix(f".rank{rank}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
