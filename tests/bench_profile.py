"""
where one training step's time goes (cuda only, not in ci). three passes
over the same warmed-up trainer:

    plain    steps timed with one synchronize at the end: the real step time
    phases   the same steps with a synchronize after each phase (data, model
             forward, fused loss, backward, clip, optimizer), so each phase's
             device time lands in its own bucket
    kernels  torch.profiler: device time by kernel family, the gaps where no
             kernel runs (launch / python overhead: what cuda graphs or a
             bigger micro batch could remove), kernels launched per step

    CUDA_VISIBLE_DEVICES=2 uv run tests/bench_profile.py --config configs/experiments/qwen3_dense_bench_1xh100.json \
        --set data.source=data/smoke_climbmix --out profile.json

one rank per process: under torchrun every rank profiles and rank 0
reports. overrides are tests/bench_train.py's (`dotted.key=json`).
"""

import argparse
import json
import os
import statistics
import tempfile
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from bench_train import override
from torch.profiler import ProfilerActivity, profile

from torchure.config import load_config

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
FAMILIES = (
    ("nccl", ("nccl",)),
    ("attention", ("fmha", "flash", "sdpa", "attention", "attn", "cudnn")),
    ("optimizer", ("adam", "muon")),
    ("gemm", ("gemm", "cutlass", "xmma", "gemv", "matmul", "sgemm")),
    ("compiled elementwise (triton)", ("triton",)),
)


def family(event):
    if event["cat"] != "kernel":
        return "memcpy / memset"
    name = event["name"].lower()
    return next((fam for fam, keys in FAMILIES if any(k in name for k in keys)), "other eager")


def union(spans):
    total, end = 0.0, -1.0
    for start, stop in sorted(spans):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


class Phases:
    """times each phase of a step with a synchronize after it."""

    def __init__(self, trainer):
        import torchure.objectives.autoregressive as ar

        self.ms = defaultdict(float)
        self.inner = 0.0
        prefetcher, timed = trainer.prefetcher, self.timed

        class Loader:
            def __next__(self):
                return timed("data", lambda: next(prefetcher))

        trainer.prefetcher = Loader()
        ce = ar.fused_linear_cross_entropy
        ar.fused_linear_cross_entropy = lambda *a, **k: timed("loss", lambda: ce(*a, **k))
        forward = trainer.model.forward
        trainer.model.forward = lambda *a, **k: timed("forward", lambda: forward(*a, **k))
        backward = torch.Tensor.backward
        torch.Tensor.backward = lambda t, *a, **k: timed("backward", lambda: backward(t, *a, **k))
        clip = trainer.parallel.clip_grad_norm
        trainer.parallel.clip_grad_norm = lambda *a, **k: timed("clip", lambda: clip(*a, **k))
        step = trainer.optimizer.step
        trainer.optimizer.step = lambda *a, **k: timed("optimizer", lambda: step(*a, **k))

    def timed(self, name, fn):
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        self.ms[name] += (time.perf_counter() - start) * 1e3
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=JSON")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--trace", help="also write the chrome trace here")
    args = parser.parse_args()

    for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29517"), ("RANK", "0"),
                        ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1"), ("NCCL_P2P_LEVEL", "SYS")):
        os.environ.setdefault(name, value)
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    from torchure.train.trainer import Trainer

    cfg, env = load_config(args.config), {}
    for item in args.set:
        override(cfg, env, item)
    assert not env, "set environment variables in the shell"
    with tempfile.TemporaryDirectory() as tmp:
        cfg["run_name"] = "profile"
        cfg["checkpointing"].update(dir=tmp, resume=None)
        path = Path(tmp) / "run.json"
        path.write_text(json.dumps(cfg))
        trainer = Trainer(str(path), rank=rank, local_rank=local_rank,
                          world_size=int(os.environ["WORLD_SIZE"]), benchmark=True)
        for _ in range(args.warmup):
            trainer.train_step()
        torch.cuda.synchronize()

        def steps():
            times = []
            for _ in range(args.steps):
                start = time.perf_counter()
                trainer.train_step()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1e3)
            return times

        plain = steps()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            profiled = steps()
        trace = args.trace or str(Path(tmp) / f"trace{rank}.json")
        prof.export_chrome_trace(trace)
        events = [e for e in json.load(open(trace))["traceEvents"]
                  if e.get("ph") == "X" and e.get("cat") in GPU_CATS]
        phases = Phases(trainer)
        synced = steps()
    dist.destroy_process_group()
    if rank != 0:
        return

    n = args.steps
    tokens = cfg["data"]["seq_len"] * cfg["data"]["global_batch_size"] / int(os.environ["WORLD_SIZE"])
    step_ms = statistics.median(plain)
    report = {"config": cfg, "torch": torch.__version__, "steps": n,
              "step_ms": round(step_ms, 2), "step_ms_all": [round(t, 1) for t in plain],
              "rank_tok_per_s": round(tokens / step_ms * 1e3),
              "step_ms_profiled": round(statistics.median(profiled), 2),
              "step_ms_phase_synced": round(statistics.median(synced), 2)}

    total = sum(phases.ms.values())
    report["phases_ms"] = {k: round(v / n, 2) for k, v in sorted(phases.ms.items(), key=lambda kv: -kv[1])}
    report["phases_ms"]["untimed (python between phases)"] = round(sum(synced) / n - total / n, 2)

    by_family, by_name, count = defaultdict(float), defaultdict(float), defaultdict(int)
    for e in events:
        by_family[family(e)] += e.get("dur", 0.0)
        by_name[e["name"]] += e.get("dur", 0.0)
        count[e["name"]] += 1
    busy = union([(e["ts"], e["ts"] + e.get("dur", 0.0)) for e in events])
    wall = sum(profiled) * 1e3
    report["kernels_ms"] = {k: round(v / n / 1e3, 2) for k, v in sorted(by_family.items(), key=lambda kv: -kv[1])}
    report["device_busy_ms"] = round(busy / n / 1e3, 2)
    report["device_idle_ms"] = round((wall - busy) / n / 1e3, 2)
    report["kernels_per_step"] = len(events) // n
    report["top_kernels"] = [
        {"ms": round(dur / n / 1e3, 2), "calls": count[name] // n, "family": family({"cat": "kernel", "name": name}),
         "name": name[:110]}
        for name, dur in sorted(by_name.items(), key=lambda kv: -kv[1])[:25]
    ]

    print(f"\nstep {step_ms:.1f} ms ({report['rank_tok_per_s']} tok/s on this rank); "
          f"profiled {report['step_ms_profiled']} ms; phase-synced {report['step_ms_phase_synced']} ms")
    print("\nphases (synchronize after each), ms/step and share of the synced step:")
    for name, ms in report["phases_ms"].items():
        print(f"  {name:34s}{ms:9.1f}{100 * ms / (sum(synced) / n):7.1f}%")
    print("\ndevice time by kernel family (profiled steps), ms/step and share of the profiled step:")
    for name, ms in report["kernels_ms"].items():
        print(f"  {name:34s}{ms:9.1f}{100 * ms / (wall / n / 1e3):7.1f}%")
    print(f"  {'no kernel running (gaps)':34s}{report['device_idle_ms']:9.1f}"
          f"{100 * report['device_idle_ms'] / (wall / n / 1e3):7.1f}%")
    print(f"  {report['kernels_per_step']} kernels / step")
    print("\ntop kernels:")
    for k in report["top_kernels"]:
        print(f"  {k['ms']:8.2f} ms {k['calls']:6d}x  [{k['family']}] {k['name']}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
