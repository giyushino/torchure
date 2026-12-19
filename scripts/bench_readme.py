"""
regenerate the README's performance tables: one script, one json, one
commit hash per table.

    uv run --no-sync scripts/bench_readme.py --plan
    uv run --no-sync scripts/bench_readme.py --hardware "4x H100 NVL" --gpus 0,1,2,3 \
        --table torchtitan --out bench/h100_nvl.json
    uv run --no-sync scripts/bench_readme.py --render bench/h100_nvl.json
    uv run --no-sync scripts/bench_readme.py --selftest      # cpu, no runs

a cell is (base config, overrides, micro batch, gpu count). the settings
are the ones the notes record for each README table (TABLES below says
which note, and what the notes did NOT record). every run goes through
tests/bench_train.py's `run`: a fresh `train.py --steps N --warmup-steps W`
under torchrun in a temp dir, tok/s as the mean over the log windows that
start after the warmup, rank 0's peak memory, and it fails a run whose
losses are missing or not finite. cells of a table are interleaved the way
bench_train.py interleaves A/B (order reversed on odd repeats), because
sequential blocks have been wrong here before (notes/CHANGES.md,
2026-07-30: throughput decays over a session under a power cap).

causal MFU is the README's:

    100 * tok/s * FLOPs/token / (gpus * dense bf16 peak per gpu)
    FLOPs/token = 6 N + 6 * layers * query_heads * head_dim * (seq_len + 1)

with N the parameter count, a tied head counted once. it is only defined
for plain causal attention: doc_mask cells get no MFU (the attended pairs
are not counted). the peak comes from --peak-tflops or the hardware label.

the gpus must be idle (scripts/gpu_check.py's rule) before every run, and
every gpu's memory use at that moment is stored with the run: a busy
neighbour changes the numbers. cells that need more gpus than --gpus names,
or more than one node, are skipped and listed as such in the json.

the torchtitan column cannot be regenerated from this repo; the published
figures are carried along, labelled as published.
"""

import argparse
import copy
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "scripts")]

# dense bf16 peak per gpu, TFLOP/s, as the README uses them
PEAK_TFLOPS = {"H100 NVL": 835.0, "H100 SXM": 989.0}

SMALL = "configs/examples/qwen3_dense_climbmix.json"         # 0.6B: 574,029,824 params
LARGE = "configs/experiments/qwen3_4b_dense_climbmix_ddp.json"  # 4B: 4,022,468,096 params


def cell(label, base, layout, micro, gpus, *, global_batch=None, bf16_reduce=False,
         doc_mask=False, nodes=1, published=None, note=None):
    """one benchmark cell. global batch defaults to micro x gpus (no accumulation)."""
    mesh, parallelism = {
        "ddp": ({"dp": gpus}, "ddp"),
        "fsdp": ({"dp_shard": gpus}, "fsdp"),
    }[layout]
    overrides = {
        "mesh": mesh,
        "parallelism": parallelism,
        "doc_mask": doc_mask,
        "data": {"micro_batch_size": micro, "global_batch_size": global_batch or micro * gpus,
                 "seq_len": 4096},
    }
    if bf16_reduce:
        overrides[parallelism] = {"reduce_dtype": "bfloat16"}
    return {"label": label, "base": base, "layout": layout, "micro": micro, "gpus": gpus,
            "nodes": nodes, "overrides": overrides, "published_tps": published, "note": note}


# what each README table ran. `source` is where the settings come from.
TABLES = {
    "torchtitan": {
        "title": "vs torchtitan, 4x H100 NVL, Qwen3 plain causal",
        "source": "notes/TORCHTITAN_COMPARE.md: 60-step runs, mean of steps 21-60, global batch "
                  "32 x 4096 at 0.6B and 16 x 4096 at 4B, bf16 grad reduction",
        "steps": 60, "warmup": 20, "published_peak": 835.0,
        "columns": ("tok/s", "MFU", "peak GiB"),
        "cells": [
            cell("0.6B, DDP, micro 4", SMALL, "ddp", 4, 4, global_batch=32, bf16_reduce=True,
                 published=242_800),
            cell("0.6B, FSDP, micro 8", SMALL, "fsdp", 8, 4, global_batch=32, bf16_reduce=True,
                 published=245_500),
            cell("4B, FSDP, micro 4", LARGE, "fsdp", 4, 4, global_batch=16, bf16_reduce=True,
                 published=50_200),
        ],
        # not reproducible from this repo: torchtitan main @ 1ae2914, its own
        # model shapes (0.6B ffn 3072: 4.986 GFLOP/token)
        "external": {
            "name": "torchtitan (published 11/19)",
            "cells": {"0.6B, DDP, micro 4": "213k / 31.8%", "0.6B, FSDP, micro 8": "217.5k / 32.5%",
                      "4B, FSDP, micro 4": "46.6k / 38.7%"},
        },
    },
    "scaling": {
        "title": "scaling, FSDP, 8 and 16 gpus (published: 2 nodes x 8 H100 SXM, InfiniBand)",
        "source": "notes/H100_SXM.md: no gradient accumulation (global batch = micro x gpus), "
                  "seq 4096. step counts, warmup and reduce_dtype were not recorded: 60 / 20 and "
                  "the config default (fp32 reduction) are this script's choice",
        "steps": 60, "warmup": 20, "published_peak": 989.0,
        "columns": ("tok/s", "MFU", "peak GiB"),
        "cells": [
            cell("0.6B, FSDP, micro 12, 8 GPUs", SMALL, "fsdp", 12, 8, published=528_000),
            cell("0.6B, FSDP, micro 12, 16 GPUs", SMALL, "fsdp", 12, 16, nodes=2, published=1_060_000),
            cell("4B, FSDP, micro 3, 8 GPUs", LARGE, "fsdp", 3, 8, published=119_000),
            cell("4B, FSDP, micro 4, 16 GPUs", LARGE, "fsdp", 4, 16, nodes=2, published=217_000),
        ],
    },
    "b300": {
        "title": "8 gpus, Qwen3 4B with document masking (published: 8x B300, Modal)",
        "source": "README: 40-step runs, tok/s over steps 21-40. the global batch was not "
                  "recorded (the Modal sweep is not in the checkout): micro x 8 is assumed",
        "steps": 40, "warmup": 20, "published_peak": None,
        "columns": ("tok/s", "peak GiB"),
        "cells": [
            cell("4B doc_mask, FSDP, micro 8", LARGE, "fsdp", 8, 8, doc_mask=True, published=245_000),
            cell("4B doc_mask, FSDP, micro 12", LARGE, "fsdp", 12, 8, doc_mask=True, published=250_000),
            cell("4B doc_mask, DDP, micro 8", LARGE, "ddp", 8, 8, doc_mask=True, published=238_000),
        ],
    },
    "docmask": {
        "title": "document masking, 4x H100 NVL",
        "source": "notes/TORCHTITAN_COMPARE.md, document masking: 60 steps, mean of 21-60, "
                  "bf16 grad reduction, same session as the causal run",
        "steps": 60, "warmup": 20, "published_peak": 835.0,
        "columns": ("tok/s", "peak GiB"),
        "cells": [
            cell("0.6B, FSDP, micro 8, causal", SMALL, "fsdp", 8, 4, global_batch=32, bf16_reduce=True,
                 published=245_900),
            cell("0.6B, FSDP, micro 8, doc_mask", SMALL, "fsdp", 8, 4, global_batch=32,
                 bf16_reduce=True, doc_mask=True, published=276_000),
            cell("4B, FSDP, micro 4, doc_mask", LARGE, "fsdp", 4, 4, global_batch=16,
                 bf16_reduce=True, doc_mask=True, published=54_100),
        ],
    },
}

# MFU figures the README publishes, for --selftest: (table, label, percent).
# the peak is the table's `published_peak`, the hardware they were measured on
PUBLISHED_MFU = [
    ("torchtitan", "0.6B, DDP, micro 4", 35.3),
    ("torchtitan", "0.6B, FSDP, micro 8", 35.7),
    ("torchtitan", "4B, FSDP, micro 4", 41.7),
    ("scaling", "0.6B, FSDP, micro 12, 8 GPUs", 32.4),
    ("scaling", "0.6B, FSDP, micro 12, 16 GPUs", 32.5),
    ("scaling", "4B, FSDP, micro 3, 8 GPUs", 41.8),
    ("scaling", "4B, FSDP, micro 4, 16 GPUs", 38.1),
]


def merge(base: dict, override: dict) -> dict:
    """`override` over `base`, dict by dict; a mesh replaces the base's whole (as config.py does)."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) and key != "mesh":
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def build_config(spec: dict, data: str | None, log_every: int) -> dict:
    from torchure.config import load_config

    config = merge(load_config(str(ROOT / spec["base"])), spec["overrides"])
    config["run_name"] = "benchmark"
    config["log_every"] = log_every
    config["wandb"]["enabled"] = False
    config["eval"]["every"] = None
    if data:
        config["data"]["source"] = data
    return config


def flops_per_token(config: dict) -> float | None:
    """the README's causal count, or None where it does not apply."""
    import torch

    from torchure.models.builder import build_model

    model_config = config["model"]["config"]
    if (config["model"]["name"] != "qwen3_dense" or config["doc_mask"]
            or not model_config.get("causal", True)):
        return None
    with torch.device("meta"):
        model = build_model("qwen3_dense", model_config)
    # parameters() yields a tied weight once: the head, not the embedding lookup
    params = sum(p.numel() for p in model.parameters())
    head_dim = model_config.get("head_dim") or model_config["emb_dim"] // model_config["num_heads"]
    attention = 6 * model_config["num_layers"] * model_config["num_heads"] * head_dim * (
        config["data"]["seq_len"] + 1
    )
    return float(6 * params + attention)


def mfu(tps: float, flops: float | None, gpus: int, peak_tflops: float | None) -> float | None:
    if flops is None or peak_tflops is None:
        return None
    return 100 * tps * flops / (gpus * peak_tflops * 1e12)


def rate(tps: float | None) -> str:
    if tps is None:
        return "-"
    return f"{tps / 1e6:.2f}M" if tps >= 1e6 else f"{tps / 1e3:.1f}k"


def peak_for(hardware: str | None, explicit: float | None) -> float | None:
    if explicit is not None:
        return explicit
    for name, value in PEAK_TFLOPS.items():
        if hardware and name.lower() in hardware.lower():
            return value
    return None


def skip_reason(spec: dict, gpus: list[int]) -> str | None:
    if spec["nodes"] > 1:
        return (f"needs {spec['nodes']} nodes: launch it with scripts/launch_two_node.sh "
                "--steps/--warmup-steps and read `steady tps`")
    if spec["gpus"] > len(gpus):
        return f"needs {spec['gpus']} gpus, {len(gpus)} given"
    return None


def plan(tables: list[str], gpus: list[int] | None, data: str | None,
         steps: int | None, warmup: int | None, repeats: int) -> None:
    for name in tables:
        table = TABLES[name]
        # the published figures against the hardware they were measured on
        peak = table["published_peak"]
        print(f"\n[{name}] {table['title']}")
        print(f"  settings: {table['source']}")
        print(f"  runs: {repeats} x {steps or table['steps']} steps, steady window after step "
              f"{warmup if warmup is not None else table['warmup']}, cells interleaved")
        for spec in table["cells"]:
            config = build_config(spec, data, 10)
            flops = flops_per_token(config)
            published = spec["published_tps"]
            implied = mfu(published, flops, spec["gpus"], peak) if published else None
            status = "run" if gpus is None else (skip_reason(spec, gpus) or "run")
            print(f"  - {spec['label']}")
            print(f"      base {spec['base']}  mesh {config['mesh']}  {config['parallelism']}  "
                  f"micro {config['data']['micro_batch_size']}  global {config['data']['global_batch_size']}"
                  f"  doc_mask {config['doc_mask']}  reduce "
                  f"{config[config['parallelism']]['reduce_dtype']}")
            print(f"      gpus {spec['gpus']}  nodes {spec['nodes']}  "
                  f"GFLOP/token {'-' if flops is None else f'{flops / 1e9:.3f}'}  "
                  f"published {rate(published)}"
                  + (f" = {implied:.1f}% MFU at {peak:.0f} TFLOP/s" if implied is not None else "")
                  + f"  -> {status}")


def selftest() -> int:
    """the MFU arithmetic against every figure the README publishes."""
    failed = 0
    for name, label, want in PUBLISHED_MFU:
        peak = TABLES[name]["published_peak"]
        spec = next(c for c in TABLES[name]["cells"] if c["label"] == label)
        flops = flops_per_token(build_config(spec, None, 10))
        got = mfu(spec["published_tps"], flops, spec["gpus"], peak)
        ok = abs(got - want) < 0.05 + 1e-9
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {label}: {rate(spec['published_tps'])} tok/s x "
              f"{flops / 1e9:.3f} GFLOP/token / ({spec['gpus']} x {peak:.0f} TFLOP/s) = {got:.2f}% "
              f"(README {want}%)")
    small = flops_per_token(build_config(TABLES["torchtitan"]["cells"][0], None, 10))
    large = flops_per_token(build_config(TABLES["torchtitan"]["cells"][2], None, 10))
    for what, got, want in (("0.6B", small, 4.854e9), ("4B", large, 27.760e9)):
        ok = abs(got - want) < 0.0005e9
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {what} FLOPs/token {got / 1e9:.4f}e9 (README {want / 1e9:.3f}e9)")
    masked = build_config(TABLES["docmask"]["cells"][1], None, 10)
    ok = flops_per_token(masked) is None and rate(1_060_000) == "1.06M" and rate(242_800) == "242.8k"
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  doc_mask cells have no MFU; rate formatting")
    return 1 if failed else 0


def render(report: dict) -> str:
    lines = []
    peak = report["peak_tflops_per_gpu"]
    for name, table in report["tables"].items():
        external = TABLES.get(name, {}).get("external")
        columns = TABLES[name]["columns"] if name in TABLES else ("tok/s", "MFU", "peak GiB")
        lines.append(f"**{table['title']}** ({report['hardware']}, commit `{report['git'][:7]}`"
                     + (", dirty tree" if report["dirty"] else "")
                     + f", torch {report['torch']}, cuda {report['cuda']}"
                     + (f", {peak:.0f} TFLOP/s per GPU" if peak and "MFU" in columns else "")
                     + f"; {table['repeats']} x {table['steps']} steps, steady window after step "
                       f"{table['warmup']}, median of interleaved repeats):")
        header = ["model, layout", *columns, "published tok/s"]
        if external:
            header.append(external["name"])
        lines += ["", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for entry in table["cells"]:
            if entry.get("skipped"):
                values = ["not run"] + ["-"] * (len(columns) - 1)
            elif entry.get("error"):
                values = ["failed"] + ["-"] * (len(columns) - 1)
            else:
                by_column = {
                    "tok/s": rate(entry["median_tps"]),
                    "MFU": "-" if entry["mfu_percent"] is None else f"{entry['mfu_percent']:.1f}%",
                    "peak GiB": f"{entry['rank0_peak_gib']:.1f}",
                }
                values = [by_column[c] for c in columns]
            row = [entry["label"], *values, rate(entry["published_tps"])]
            if external:
                row.append(external["cells"].get(entry["label"], "-"))
            lines.append("| " + " | ".join(row) + " |")
        notes = [f"{e['label']}: {e.get('skipped') or e.get('error')}" for e in table["cells"]
                 if e.get("skipped") or e.get("error")]
        if notes:
            lines += ["", "Not measured: " + "; ".join(notes) + "."]
        lines.append("")
    return "\n".join(lines)


def snapshot() -> dict[str, int]:
    from gpu_check import gpu_memory
    return {str(index): used for index, (used, _) in gpu_memory().items()}


def measure(tables: list[str], args: argparse.Namespace, gpus: list[int], peak: float | None) -> dict:
    import torch
    from bench_train import run  # tests/bench_train.py
    from gpu_check import busy

    os.chdir(ROOT)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    report = {
        "hardware": args.hardware,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "-uno"])),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpus": gpus, "peak_tflops_per_gpu": peak,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": sys.argv, "tables": {},
    }
    for name in tables:
        table = TABLES[name]
        steps = args.steps or table["steps"]
        warmup = table["warmup"] if args.warmup is None else args.warmup
        # bench_train.run wants a log point on the warmup boundary and at the end
        log_every = math.gcd(steps, warmup) if warmup else steps
        entries = []
        for spec in table["cells"]:
            config = build_config(spec, args.data, log_every)
            entries.append({
                **{k: spec[k] for k in ("label", "base", "layout", "micro", "gpus", "nodes",
                                        "published_tps", "note")},
                "config": config, "flops_per_token": flops_per_token(config),
                "skipped": skip_reason(spec, gpus), "error": None, "runs": [],
            })
        live = [e for e in entries if not e["skipped"]]
        with tempfile.TemporaryDirectory(prefix="torchure-bench-") as root:
            tmp = Path(root)
            for repeat in range(args.repeats):
                # bench_train.py's alternation, over n cells
                for entry in (live if repeat % 2 == 0 else reversed(live)):
                    if entry["error"]:
                        continue
                    visible = gpus[:entry["gpus"]]
                    problems = busy(visible, args.max_used_mib)
                    if problems:
                        raise SystemExit("refusing to run on a busy gpu:\n  " + "\n  ".join(problems))
                    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, visible))
                    config = copy.deepcopy(entry["config"])
                    config["checkpointing"].update(dir=str(tmp), resume=None)
                    before = snapshot()
                    print(f"\n=== [{name}] {entry['label']} (repeat {repeat + 1}/{args.repeats}, "
                          f"gpus {visible}) ===", flush=True)
                    try:
                        result = run(config, tmp, steps, warmup)
                    except (subprocess.CalledProcessError, RuntimeError) as e:
                        entry["error"] = f"{type(e).__name__}: {e}"[:500]
                        print(f"FAILED: {entry['error']}", flush=True)
                        continue
                    entry["runs"].append({**result, "gpu_memory_mib_before": before,
                                          "devices": visible})
        for entry in entries:
            rates = [r["tps"] for r in entry["runs"]]
            if entry["skipped"] or entry["error"] or not rates:
                continue
            entry["median_tps"] = statistics.median(rates)
            entry["stddev_tps"] = statistics.stdev(rates) if len(rates) > 1 else None
            entry["rank0_peak_gib"] = max(r["rank0_peak_gib"] for r in entry["runs"])
            entry["mfu_percent"] = mfu(entry["median_tps"], entry["flops_per_token"], entry["gpus"], peak)
        report["tables"][name] = {
            "title": table["title"], "settings": table["source"], "steps": steps,
            "warmup": warmup, "repeats": args.repeats, "cells": entries,
        }
    report["markdown"] = render(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hardware", help='label for the tables, e.g. "4x H100 NVL"')
    parser.add_argument("--gpus", help="nvidia-smi indices to use, e.g. 0,1,2,3")
    parser.add_argument("--table", action="append", choices=[*TABLES, "all"],
                        help="which table(s) (default all)")
    parser.add_argument("--out", type=Path, help="the json to write (must not exist); "
                        "the markdown goes beside it as .md")
    parser.add_argument("--peak-tflops", type=float,
                        help=f"dense bf16 peak per gpu for MFU (known labels: {PEAK_TFLOPS})")
    parser.add_argument("--data", help="override data.source, e.g. a local token-shard directory")
    parser.add_argument("--steps", type=int, help="override every table's step count")
    parser.add_argument("--warmup", type=int, help="override every table's warmup")
    parser.add_argument("--repeats", type=int, default=3, help="interleaved repeats per cell (default 3)")
    parser.add_argument("--max-used-mib", type=int, default=500,
                        help="refuse a gpu with more memory than this in use (default 500)")
    parser.add_argument("--plan", action="store_true", help="print the cells and exit; runs nothing")
    parser.add_argument("--render", type=Path, help="print the markdown for an existing json and exit")
    parser.add_argument("--selftest", action="store_true",
                        help="check the MFU arithmetic against the README's published figures")
    args = parser.parse_args()

    if args.selftest:
        return selftest()
    if args.render:
        print(render(json.loads(args.render.read_text())))
        return 0
    tables = list(TABLES) if not args.table or "all" in args.table else list(dict.fromkeys(args.table))
    if args.repeats < 1 or (args.steps is not None and args.steps < 1):
        parser.error("--repeats and --steps must be positive")
    for name in tables:
        steps = args.steps or TABLES[name]["steps"]
        warmup = TABLES[name]["warmup"] if args.warmup is None else args.warmup
        if not 0 <= warmup < steps:
            parser.error(f"table {name}: need 0 <= warmup ({warmup}) < steps ({steps})")
    peak = peak_for(args.hardware, args.peak_tflops)
    gpus = None
    if args.gpus is not None:
        from gpu_check import parse_gpus
        gpus = parse_gpus([args.gpus])
    if args.plan:
        plan(tables, gpus, args.data, args.steps, args.warmup, args.repeats)
        return 0
    if not (args.hardware and gpus and args.out):
        parser.error("a run needs --hardware, --gpus and --out (or use --plan / --render / --selftest)")
    if args.out.exists():
        parser.error(f"{args.out} exists: one json per run")
    if peak is None:
        print(f"no peak TFLOP/s known for {args.hardware!r}: MFU is left out (--peak-tflops sets it)")
    report = measure(tables, args, gpus, peak)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    args.out.with_suffix(".md").write_text(report["markdown"])
    print("\n" + report["markdown"])
    print(f"wrote {args.out} and {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
