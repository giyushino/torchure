"""Repeat a training benchmark, alternating A/B order; or smoke-test two ranks.

    CUDA_VISIBLE_DEVICES=0,1 uv run tests/bench_train.py --smoke --out smoke.json
    uv run tests/bench_train.py --config A.json --compare B.json --out runs.json

Select idle devices before launch. With CUDA hidden, --smoke tests the same
launch and checks on gloo. Uses temporary checkpoints and fresh starts only.
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from trainer import write_inputs

from torchure.config import load_config


def run(cfg, tmp, steps, warmup):
    world = math.prod(cfg["mesh"].values())
    path = tmp / "run.json"
    path.write_text(json.dumps(cfg))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc-per-node", str(world), "-m", "torchure.train.train",
           "--config", str(path), "--steps", str(steps), "--warmup-steps", str(warmup)]
    log = subprocess.check_output(cmd, text=True)
    print(log, flush=True)
    losses = {int(i): float(loss) for i, loss in re.findall(r"step=(\d+) \|\| loss=(\S+)", log)}
    rate = re.search(r"steady tps \(steps (\d+)-(\d+)\): (\d+)", log)
    peak = re.search(r"peak cuda mem: ([\d.]+) GiB", log)
    expected = set(range(cfg["log_every"], steps, cfg["log_every"])) | {steps}
    if not rate or not peak or losses.keys() != expected or not all(map(math.isfinite, losses.values())):
        raise RuntimeError("missing steady window, peak memory or finite loss; check log_every")
    return {"loss": losses, "first_measured": int(rate[1]), "tps": int(rate[3]),
            "rank0_peak_gib": float(peak[1])}


def smoke_configs(tmp):
    base = write_inputs(str(tmp))
    return {
        "zigzag": {**base, "mesh": {"cp": 2}, "cp": {"layout": "zigzag"}},
        "contiguous": {**base, "mesh": {"cp": 2}, "cp": {"layout": "contiguous"}},
        "1f1b": {**base, "mesh": {"pp": 2}, "pp": {"schedule": "1f1b"}},
        "gpipe": {**base, "mesh": {"pp": 2}, "pp": {"schedule": "gpipe"}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config")
    group.add_argument("--smoke", action="store_true")
    parser.add_argument("--compare")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke:
        if args.compare:
            parser.error("--compare needs --config")
        args.steps, args.warmup, args.repeats = 4, 1, 1
    if not 0 <= args.warmup < args.steps or args.repeats < 1:
        parser.error("need 0 <= warmup < steps and at least one repeat")
    with tempfile.TemporaryDirectory() as root:
        tmp = Path(root)
        configs = smoke_configs(tmp) if args.smoke else {"A": load_config(args.config)}
        if args.compare:
            configs["B"] = load_config(args.compare)
        devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        for cfg in configs.values():
            cfg["run_name"] = "benchmark"
            cfg["checkpointing"].update(dir=str(tmp), resume=None)
            if devices and math.prod(cfg["mesh"].values()) > len(devices):
                parser.error("not enough visible devices for this single-node run")
        results = {name: [] for name in configs}
        report = {
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"])),
            "torch": torch.__version__, "cuda": torch.version.cuda, "devices": devices,
            "visible": os.getenv("CUDA_VISIBLE_DEVICES"), "steps": args.steps,
            "warmup": args.warmup, "configs": configs, "runs": results,
        }
        for i in range(args.repeats):
            for name in (configs if i % 2 == 0 else reversed(configs)):
                results[name].append(run(configs[name], tmp, args.steps, args.warmup))
        summary = {}
        for name, runs in results.items():
            rates = [r["tps"] for r in runs]
            summary[name] = {"median_tps": statistics.median(rates),
                             "stddev_tps": statistics.stdev(rates) if len(rates) > 1 else None}
        pairs = [("zigzag", "contiguous"), ("1f1b", "gpipe")] if args.smoke else (
            [("A", "B")] if args.compare else []
        )
        for a, b in pairs:
            diffs = []
            for x, y in zip(results[a], results[b], strict=True):
                if x["loss"].keys() != y["loss"].keys() or x["first_measured"] != y["first_measured"]:
                    raise ValueError("use matching log windows for paired comparisons")
                diffs.extend(abs(x["loss"][s] - y["loss"][s]) for s in x["loss"])
            summary[b]["max_logged_loss_delta"] = max(diffs)
            if not args.smoke:
                summary[b]["median_paired_tps_ratio"] = statistics.median(
                    y["tps"] / x["tps"] for x, y in zip(results[a], results[b], strict=True)
                )
        print(json.dumps(summary, indent=2))
        with args.out.open("x") as out:
            json.dump({**report, "summary": summary}, out, indent=2)
        if args.smoke and any(summary[b]["max_logged_loss_delta"] > 0.02 for _, b in pairs):
            raise SystemExit("smoke: schedule/layout losses diverged")


if __name__ == "__main__":
    main()
