"""
the training entrypoint -- single gpu and multi gpu are the same code path,
world_size just differs.

single gpu (the env setdefaults below stand in for what torchrun would set):

    uv run -m torchure.train.train --config configs/qwen3_dense_climbmix.json

multi gpu:

    uv run torchrun --nproc-per-node 8 -m torchure.train.train \
        --config configs/qwen3_dense_climbmix_ddp.json

benchmark mode (fixed step count, no checkpointing, prints tokens/sec, peak
memory and the steady-state tokens/sec past --warmup-steps):

    uv run -m torchure.train.train --config configs/qwen3_dense_climbmix.json --steps 20
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from torchure.train.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to the train config json")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="benchmark mode: run exactly N steps (no checkpointing) and print "
             "tps/peak mem. omit to run the config's full schedule",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="with --steps: steps left out of the steady-state tps "
             "(default min(20, steps // 2))",
    )
    parser.add_argument(
        "--backend",
        default=None,
        help="process group backend (default: nccl; gloo without cuda). 'gloo' lets several ranks share "
             "one gpu, for smoke-testing a mesh on a single-gpu box: launch each rank "
             "by hand with RANK=i LOCAL_RANK=0 WORLD_SIZE=n",
    )
    parser.add_argument("--flex-cp", action="store_true", help="use compiled FlexAttention for CUDA ring blocks")
    parser.add_argument(
        "--stop-after", type=int,
        help="train at most this many additional steps, checkpoint, and exit; keep the full LR schedule",
    )
    args = parser.parse_args()
    if args.stop_after is not None and (args.stop_after < 1 or args.steps is not None):
        parser.error("--stop-after must be positive and cannot be combined with --steps")
    return args


def main() -> None:
    args = parse_args()
    # defaults for single gpu launches without torchrun
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    # on some pcie boxes nccl's default p2p policy falls back to slow shared
    # memory across the host bridge; allowing p2p was 8.4x all_reduce
    # bandwidth on an 8x A40 node (notes/DDP.md)
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # before init, or every rank's nccl context lands on gpu 0. without
    # cuda the trainer runs on cpu over gloo (fp32; for tests, not training)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    # named, not left to the default: with backend=None torch 2.14 reports
    # every group's backend as "undefined", and collective.py picks its p2p
    # and avg paths by backend name (it took the gloo ones on nccl)
    backend = args.backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend, timeout=timedelta(minutes=10))

    try:
        trainer = Trainer(
            args.config,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            benchmark=args.steps is not None,
            flex_cp=args.flex_cp,
        )
        if args.steps is not None:
            trainer.train_n_step_test(args.steps, args.warmup_steps)
        else:
            trainer.train(max_steps=args.stop_after)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
