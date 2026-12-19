"""Launcher for the tp `collective_matmul` hang (notes/TP_H100.md), with what a hang needs to be read.

The recorded case, on 4 gpus (not run in ci; needs cuda):

    uv run torchrun --standalone --nproc-per-node 4 tests/repro_tp_hang.py \
        --out /tmp/tp_hang --source hf://datasets/OptimalScale/ClimbMix

which trains the 4B qwen3 under fsdp dp_shard=2 x tp=2, `tp.sp_dim: seq`,
`tp.overlap: collective_matmul`, micro batch 8, global batch 16, for 50
steps through `torchure.train.train`. Every flag below changes one of those.

What it adds to a plain launch, per rank, under --out:

    stacks.rank<r>.txt    every thread's python stack, written every
                          --stack-every seconds: where each rank is blocked
    mem.rank<r>.txt       cuda allocated / reserved / peak every 5 s: the
                          case sits within a few GiB of the device
    nccl_trace_<r>        torch's nccl flight recorder (the last
                          TORCH_NCCL_TRACE_BUFFER_SIZE collectives per group
                          with their state), dumped when a collective passes
                          the --heartbeat timeout; read the dumps with
                          `python -m torch.distributed.flight_recorder.fr_trace`
    exit.rank<r>.txt      the exception that ended the rank, written BEFORE
                          the process group is torn down

--fail-fast is the fix under test: a failed rank prints its traceback and
exits at once instead of calling destroy_process_group, so torchrun sees a
dead child and stops the others.

--ballast-gib / --ballast-rank hold that much device memory on one rank
(--leave-gib: all but that much of what is free; rank -1: on every rank), to
put a smaller model as close to the device's limit as the 4B case was, or to
move an out-of-memory error onto one rank.
"""

import argparse
import faulthandler
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

SIZES = {
    "0.6b": {},
    "4b": {"num_layers": 36, "num_heads": 32, "emb_dim": 2560, "ffn_dim": 9728},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", default="hf://datasets/OptimalScale/ClimbMix")
    parser.add_argument("--size", choices=sorted(SIZES), default="4b")
    parser.add_argument("--mesh", default="dp_shard=2,tp=2", help="axis=size,...")
    parser.add_argument("--parallelism", choices=("fsdp", "ddp"), default="fsdp")
    parser.add_argument("--sp-dim", choices=("seq", "batch"), default="seq")
    parser.add_argument("--overlap", default="collective_matmul")
    parser.add_argument("--prefetch", type=int, default=1)
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--global-batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--stack-every", type=float, default=120.0)
    parser.add_argument("--heartbeat", type=int, default=180, help="seconds before nccl dumps its trace")
    parser.add_argument("--fail-fast", action="store_true",
                        help="a rank that failed prints its traceback and exits without tearing "
                             "the process group down (the proposed train.py behaviour)")
    parser.add_argument("--ballast-gib", type=float, default=0.0)
    parser.add_argument("--leave-gib", type=float, default=0.0)
    parser.add_argument("--ballast-rank", type=int, default=1, help="-1: every rank")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    args.out.mkdir(parents=True, exist_ok=True)
    # before torch loads: the flight recorder and the watchdog read these once
    os.environ.setdefault("TORCH_NCCL_TRACE_BUFFER_SIZE", "2000")
    os.environ.setdefault("TORCH_NCCL_DUMP_ON_TIMEOUT", "1")
    os.environ.setdefault("TORCH_NCCL_DEBUG_INFO_TEMP_FILE", str(args.out / "nccl_trace_"))
    os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "1")
    os.environ.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", str(args.heartbeat))
    os.environ.setdefault("TORCH_NCCL_DESYNC_DEBUG", "1")
    os.environ.setdefault("NCCL_DEBUG", "WARN")

    stacks = open(args.out / f"stacks.rank{rank}.txt", "w")
    faulthandler.dump_traceback_later(args.stack_every, repeat=True, file=stacks)

    import torch

    mesh = {axis: int(size) for axis, size in (item.split("=") for item in args.mesh.split(","))}
    base = Path(__file__).resolve().parent.parent / "configs" / "qwen3_dense_climbmix.json"
    config = {
        "base": str(base), "run_name": "tp_hang_repro", "mesh": mesh,
        "parallelism": args.parallelism, "log_every": 1,
        "model": {"config": SIZES[args.size]},
        "fsdp": {"param_dtype": "bfloat16", "reduce_dtype": "float32", "prefetch": args.prefetch},
        "tp": {"vocab_parallel": True, "sequence_parallel": True, "sp_dim": args.sp_dim,
               "overlap": args.overlap},
        "optimizer": {"scheduler": {"warmup_ratio": 0.01, "total_steps": 10000}},
        "data": {"source": args.source, "global_batch_size": args.global_batch,
                 "micro_batch_size": args.micro, "seq_len": args.seq_len},
        "checkpointing": {"dir": str(args.out / "ckpt"), "resume": None, "save_steps": 100000},
    }
    path = args.out / f"config.rank{rank}.json"
    path.write_text(json.dumps(config, indent=1))

    def log_memory() -> None:
        with open(args.out / f"mem.rank{rank}.txt", "w") as f:
            while True:
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    gib = [fn() / 2**30 for fn in (
                        torch.cuda.memory_allocated, torch.cuda.memory_reserved,
                        torch.cuda.max_memory_allocated,
                    )]
                    f.write(f"{time.time():.0f} alloc {gib[0]:.2f} reserved {gib[1]:.2f} "
                            f"peak {gib[2]:.2f} GiB\n")
                    f.flush()
                time.sleep(5)

    threading.Thread(target=log_memory, daemon=True).start()

    import torch.distributed as dist

    ballast = None
    if (args.ballast_gib or args.leave_gib) and args.ballast_rank in (rank, -1):
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        gib = args.ballast_gib or torch.cuda.mem_get_info()[0] / 2**30 - args.leave_gib
        ballast = torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")  # noqa: F841
        print(f"rank {rank}: holding {gib:.1f} GiB of ballast", flush=True)

    # the trainer's own teardown runs destroy_process_group in a `finally`,
    # before python prints the traceback: record the error first, so a rank
    # that dies with collectives in flight still says why
    real_destroy = dist.destroy_process_group

    def destroy(*a, **k):
        error = sys.exc_info()[1]
        with open(args.out / f"exit.rank{rank}.txt", "w") as f:
            f.write("clean exit\n" if error is None else "".join(traceback.format_exception(error)))
        print(f"rank {rank}: tearing down ({type(error).__name__ if error else 'clean'})", flush=True)
        if error is not None and args.fail_fast:
            traceback.print_exception(error)
            sys.stderr.flush()
            os._exit(1)
        return real_destroy(*a, **k)

    dist.destroy_process_group = destroy

    from torchure.train.train import main as train_main

    sys.argv = [sys.argv[0], "--config", str(path), "--steps", str(args.steps)]
    train_main()


if __name__ == "__main__":
    main()
