"""Repeat a training benchmark, alternating A/B order; or smoke-test two ranks.

    CUDA_VISIBLE_DEVICES=0,1 uv run tests/bench_train.py --smoke --out smoke.json
    uv run tests/bench_train.py --config A.json --compare B.json --out runs.json
    uv run tests/bench_train.py --config A.json --out runs.json \
        --variant micro16 data.micro_batch_size=16 --variant flash env.TORCHURE_X=1

Each --variant is the base config plus dotted `key=json` overrides; a key
under `env.` is set in that variant's environment instead. --set applies to
every variant. Every variant is paired against the first (A) in alternating
order. Each run also samples nvidia-smi (clock, power, temperature, throttle
reasons) on the visible devices and records what the other devices held at
the start, since a throughput number without them can't be compared later
(notes/CHANGES.md, 2026-07-30).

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
import threading
import time
from pathlib import Path

import torch
from trainer import write_inputs

from torchure.config import load_config


SMI = "index,memory.used,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active"


def smi():
    """one nvidia-smi sample per device: [index, MiB, MHz, W, C, throttle bits]; [] without it."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={SMI}", "--format=csv,noheader,nounits"], text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [[field.strip() for field in line.split(",")] for line in out.splitlines()]


class Telemetry:
    """samples the visible devices once a second while a run is going."""

    def __init__(self):
        visible = os.getenv("CUDA_VISIBLE_DEVICES")
        self.visible = None if visible is None else set(visible.split(","))
        self.samples, self.stop = [], threading.Event()
        self.others = [row[:2] for row in smi() if not self.mine(row)]
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def mine(self, row):
        return self.visible is None or row[0] in self.visible

    def loop(self):
        while not self.stop.wait(1.0):
            self.samples.extend(row for row in smi() if self.mine(row))

    def finish(self):
        """means over the samples where the device was drawing its busiest power (> 80% of max)."""
        self.stop.set()
        self.thread.join()

        def number(text):
            try:
                return float(text)
            except ValueError:
                return math.nan

        watts = [number(row[3]) for row in self.samples]
        busy = [row for row, w in zip(self.samples, watts, strict=True) if w > 0.8 * max(watts)]
        if not busy:
            return {"other_devices_mib": self.others}

        def mean(col):
            return round(statistics.fmean(number(row[col]) for row in busy), 1)

        return {"busy_samples": len(busy), "sm_clock_mhz": mean(2), "power_w": mean(3),
                "temp_c": mean(4), "throttle": sorted({row[5] for row in busy}),
                "other_devices_mib": self.others}


def override(cfg, env, item):
    """apply one `dotted.key=json` (or `env.NAME=value`) to cfg / env."""
    key, _, value = item.partition("=")
    if key.startswith("env."):
        env[key[4:]] = value
        return
    *parents, leaf = key.split(".")
    node = cfg
    for name in parents:
        node = node.setdefault(name, {})
    try:
        node[leaf] = json.loads(value)
    except json.JSONDecodeError:
        node[leaf] = value


def run(cfg, tmp, steps, warmup, env=None):
    world = math.prod(cfg["mesh"].values())
    path = tmp / "run.json"
    path.write_text(json.dumps(cfg))
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc-per-node", str(world), "-m", "torchure.train.train",
           "--config", str(path), "--steps", str(steps), "--warmup-steps", str(warmup)]
    telemetry, started = Telemetry(), time.perf_counter()
    done = subprocess.run(cmd, text=True, env={**os.environ, **(env or {})},
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    wall, gpu = time.perf_counter() - started, telemetry.finish()
    log = done.stdout
    print(log, flush=True)
    if done.returncode:
        raise RuntimeError(f"exit {done.returncode}: " + log[-2000:])
    losses = {int(i): float(loss) for i, loss in re.findall(r"step=(\d+) \|\| loss=(\S+)", log)}
    rate = re.search(r"steady tps \(steps (\d+)-(\d+)\): (\d+)", log)
    peak = re.search(r"peak cuda mem: ([\d.]+) GiB", log)
    expected = set(range(cfg["log_every"], steps, cfg["log_every"])) | {steps}
    if not rate or not peak or losses.keys() != expected or not all(map(math.isfinite, losses.values())):
        raise RuntimeError("missing steady window, peak memory or finite loss; check log_every")
    # the steady mean takes one stalled window (another job starting on the
    # box) at full weight; the median over the same windows doesn't
    windows = [int(t) for t in re.findall(r"\|\| tps=(\d+)", log)]
    steady = windows[-((steps - int(rate[1]) + 1) // cfg["log_every"]):]
    return {"loss": losses, "first_measured": int(rate[1]), "tps": int(rate[3]),
            "window_tps": statistics.median(steady), "min_window_tps": min(steady),
            "rank0_peak_gib": float(peak[1]), "wall_s": round(wall, 1), "gpu": gpu,
            "windows": windows}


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
    parser.add_argument("--variant", nargs="+", action="append", default=[],
                        metavar=("NAME", "KEY=JSON"),
                        help="the base config with these overrides, compared against A")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=JSON",
                        help="overrides for every variant, A included")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke:
        if args.compare or args.variant or args.set:
            parser.error("--compare, --variant and --set need --config")
        args.steps, args.warmup, args.repeats = 4, 1, 1
    if not 0 <= args.warmup < args.steps or args.repeats < 1:
        parser.error("need 0 <= warmup < steps and at least one repeat")
    with tempfile.TemporaryDirectory() as root:
        tmp = Path(root)
        configs = smoke_configs(tmp) if args.smoke else {"A": load_config(args.config)}
        if args.compare:
            configs["B"] = load_config(args.compare)
        envs = {name: {} for name in configs}
        for name, *items in args.variant:
            if name in configs:
                parser.error(f"variant name {name!r} is taken")
            configs[name], envs[name] = load_config(args.config), {}
            for item in items:
                override(configs[name], envs[name], item)
        for name in configs:
            for item in args.set:
                override(configs[name], envs[name], item)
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
            "warmup": args.warmup, "configs": configs, "envs": envs, "runs": results,
        }
        report["failed"] = failed = {}
        for i in range(args.repeats):
            for name in (configs if i % 2 == 0 else reversed(configs)):
                if name in failed:
                    continue
                try:
                    results[name].append(
                        run(configs[name], tmp, args.steps, args.warmup, envs.get(name))
                    )
                except RuntimeError as error:
                    # a variant that can't run (out of memory, a compile mode
                    # that fails) is a result too; the baseline must run
                    if name == "A" or args.smoke:
                        raise
                    failed[name] = str(error)
                    print(f"variant {name} failed, dropped: {error}", flush=True)
        for name in failed:
            del results[name]
        summary = {}
        for name, runs in results.items():
            rates = [r["tps"] for r in runs]
            windows = [r["window_tps"] for r in runs]
            summary[name] = {"median_tps": statistics.median(rates), "tps": rates,
                             "stddev_tps": statistics.stdev(rates) if len(rates) > 1 else None,
                             "median_window_tps": statistics.median(windows),
                             "window_tps": windows,
                             "rank0_peak_gib": max(r["rank0_peak_gib"] for r in runs)}
        pairs = [("zigzag", "contiguous"), ("1f1b", "gpipe")] if args.smoke else (
            [("A", name) for name in configs if name != "A"]
        )
        for a, b in pairs:
            diffs = []
            if b in failed:
                continue
            for x, y in zip(results[a], results[b], strict=True):
                if x["loss"].keys() != y["loss"].keys() or x["first_measured"] != y["first_measured"]:
                    raise ValueError("use matching log windows for paired comparisons")
                diffs.extend(abs(x["loss"][s] - y["loss"][s]) for s in x["loss"])
            summary[b]["max_logged_loss_delta"] = max(diffs)
            if not args.smoke:
                summary[b]["median_paired_tps_ratio"] = statistics.median(
                    y["tps"] / x["tps"] for x, y in zip(results[a], results[b], strict=True)
                )
                ratios = [y["window_tps"] / x["window_tps"]
                          for x, y in zip(results[a], results[b], strict=True)]
                summary[b]["median_paired_window_ratio"] = statistics.median(ratios)
                summary[b]["paired_window_ratios"] = [round(r, 4) for r in ratios]
        print(json.dumps(summary, indent=2))
        with args.out.open("x") as out:
            json.dump({**report, "summary": summary}, out, indent=2)
        if args.smoke and any(summary[b]["max_logged_loss_delta"] > 0.02 for _, b in pairs):
            raise SystemExit("smoke: schedule/layout losses diverged")


if __name__ == "__main__":
    main()
