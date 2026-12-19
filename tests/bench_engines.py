"""Interleave any number of training configs; or time one pipeline's bubble.

    uv run tests/bench_engines.py --configs a=A.json b=B.json c=C.json --out runs.json
    uv run torchrun --standalone --nproc-per-node 2 tests/bench_engines.py --bubble PP.json

The first form is tests/bench_train.py's --compare for more than two configs:
fresh launches, the order reversed every repeat, one JSON with every run and
each config's median. Ratios are against the first config, paired by repeat.

--bubble runs under torchrun: warmup steps, then timed steps with the device
synchronized around every stage forward, backward and exchange
(PP.sync_stats), and prints each stage's compute, wait and idle fraction
against the schedule's (p - 1) / (m + p - 1). The synchronization slows the
step, so take throughput from the first form. --last-cost N cuts the stages
as if the last block cost N more blocks (the final norm, head and loss),
to see what a head-aware cut would do to the bubble.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path


def compare(args) -> None:
    import torch
    from bench_train import run

    from torchure.config import load_config

    configs = {}
    for item in args.configs:
        name, _, path = item.partition("=")
        configs[name] = load_config(path)
    with tempfile.TemporaryDirectory(dir=args.tmp) as root:
        tmp = Path(root)
        for cfg in configs.values():
            cfg["run_name"] = "benchmark"
            cfg["checkpointing"].update(dir=str(tmp), resume=None)
        results = {name: [] for name in configs}
        for i in range(args.repeats):
            for name in (configs if i % 2 == 0 else reversed(configs)):
                start = time.time()
                results[name].append(run(configs[name], tmp, args.steps, args.warmup))
                results[name][-1]["wall_s"] = round(time.time() - start, 1)
    first = next(iter(results))
    summary = {}
    for name, runs in results.items():
        rates = [r["tps"] for r in runs]
        summary[name] = {
            "tps": rates, "median_tps": statistics.median(rates),
            "rank0_peak_gib": max(r["rank0_peak_gib"] for r in runs),
            "median_paired_ratio": round(statistics.median(
                y["tps"] / x["tps"] for x, y in zip(results[first], runs, strict=True)
            ), 4),
            "max_logged_loss_delta": max(
                abs(x["loss"][s] - y["loss"][s])
                for x, y in zip(results[first], runs, strict=True) for s in x["loss"]
            ),
            "last_loss": runs[0]["loss"][max(runs[0]["loss"])],
            "first_loss": runs[0]["loss"][min(runs[0]["loss"])],
        }
    print(json.dumps(summary, indent=2))
    report = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"])),
        "torch": torch.__version__, "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
        "steps": args.steps, "warmup": args.warmup, "configs": configs, "runs": results,
        "summary": summary,
    }
    with args.out.open("x") as out:
        json.dump(report, out, indent=2)


def bubble(args) -> None:
    import torch
    import torch.distributed as dist

    from torchure.train.trainer import Trainer

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
    if args.last_cost:
        # an experiment, not a config: cut the stages as if the last block
        # also cost what the final norm, head and loss do
        from torchure.models.dense import DenseDecoder
        plain = DenseDecoder.pp_plan

        def weighted(model):
            plan = plain(model)
            costs = list(plan.get("costs") or [1.0] * len(plan["blocks"]))
            costs[-1] += args.last_cost
            return {**plan, "costs": costs}

        DenseDecoder.pp_plan = weighted
    try:
        trainer = Trainer(args.bubble, rank=rank, local_rank=local_rank, world_size=world,
                          benchmark=True)
        pp = trainer.parallel.pp
        assert pp is not None, "--bubble needs mesh.pp > 1"
        for _ in range(args.warmup):
            trainer.train_step()
        pp.sync_stats = True
        trainer.train_step()
        if cuda:
            torch.cuda.synchronize()
        dist.barrier()
        pp.reset_stats()
        start = time.perf_counter()
        for _ in range(args.steps):
            trainer.train_step()
        if cuda:
            torch.cuda.synchronize()
        wall = time.perf_counter() - start
        m = trainer.microbatches_per_step
        theory = (pp.stages - 1) / (m + pp.stages - 1)
        # against wall time: the last stage's idle slots fall outside pp.step
        idle = 1 - pp.stats["compute"] / wall
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
        print(
            f"bubble stage {pp.stage} ({pp.schedule}, p={pp.stages}, m={m}, blocks "
            f"{pp.block_range.start}-{pp.block_range.stop - 1}): "
            f"wall {wall / args.steps * 1e3:.1f} ms/step, compute "
            f"{pp.stats['compute'] / args.steps * 1e3:.1f}, wait "
            f"{pp.stats['wait'] / args.steps * 1e3:.1f}, idle {idle:.3f} "
            f"(theory {theory:.3f}), peak {peak:.2f} GiB", flush=True,
        )
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--configs", nargs="+", metavar="NAME=PATH")
    group.add_argument("--bubble", metavar="CONFIG")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tmp", help="directory for the temporary checkpoint root")
    parser.add_argument("--last-cost", type=float, default=0.0,
                        help="--bubble: cost of the last stage's norm + head + loss, in blocks")
    args = parser.parse_args()
    if args.bubble:
        bubble(args)
    else:
        if args.out is None:
            parser.error("--configs needs --out")
        sys.path.insert(0, str(Path(__file__).parent))
        compare(args)


if __name__ == "__main__":
    main()
