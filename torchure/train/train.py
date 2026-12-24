"""
the training entrypoint -- single gpu and multi gpu are the same code path,
world_size just differs.

single gpu (the env setdefaults below stand in for what torchrun would set):

    uv run -m torchure.train.train --config configs/examples/qwen3_dense_climbmix.json

multi gpu:

    uv run torchrun --nproc-per-node 8 -m torchure.train.train \
        --config configs/examples/qwen3_dense_climbmix_ddp.json

benchmark mode (fixed step count, no checkpointing, prints tokens/sec, peak
memory and the steady-state tokens/sec past --warmup-steps):

    uv run -m torchure.train.train --config configs/examples/qwen3_dense_climbmix.json --steps 20

preflight (nothing trained or written; train/preflight.py), under the same
launcher and rank count as the run:

    uv run torchrun --nproc-per-node 8 -m torchure.train.train --config ... --dry-run

exit status: 0 done (or stopped by SIGTERM with a checkpoint); 3 stopped by a
non-finite loss or grad norm, on every rank, with no checkpoint past the last
finite save.
"""

import argparse
import os
import sys
from datetime import timedelta

import torch
import torch.distributed as dist

from torchure.config import load_config
from torchure.train.trainer import NonFiniteError, Trainer

# exit status of a run stopped by a non-finite loss / grad norm
NONFINITE_EXIT = 3


def _default_nccl_p2p(config_path: str) -> None:
    """
    default NCCL_P2P_LEVEL=SYS for PCIe all_reduce/all_gather (8.4x on 8x A40,
    +1.3% on 4x H100 NVL DDP), except when the job runs >2-rank all_to_all
    (EP > 2 or sharded Muon with dp_shard > 2), where SYS collapses PCIe P2P
    all_to_all by 10x vs NCCL's native NVL/SHM policy (2.30x Kimi EP=4,
    1.42x Muon+FSDP 4B).
    """
    if "NCCL_P2P_LEVEL" in os.environ:
        return
    try:
        cfg = load_config(config_path)
    except Exception:
        os.environ["NCCL_P2P_LEVEL"] = "SYS"
        return
    mesh = cfg["mesh"]
    opt_name = cfg["optimizer"]["name"]
    sharded_ns = opt_name == "muon" or (
        opt_name == "hyperball" and cfg["optimizer"]["config"].get("base", "muon") == "muon"
    )
    uses_a2a = mesh.get("ep", 1) > 2 or (
        cfg["parallelism"] == "fsdp"
        and sharded_ns
        and mesh.get("dp_shard", 1) > 2
    )
    if not uses_a2a:
        os.environ["NCCL_P2P_LEVEL"] = "SYS"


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
    parser.add_argument(
        "--dry-run", action="store_true",
        help="preflight: build the mesh and the model on the meta device, open the data and "
             "eval sources, print parameter / token / FLOP counts and a per-rank memory "
             "estimate, and exit 0 without training or writing anything (train/preflight.py)",
    )
    args = parser.parse_args()
    if args.dry_run and (args.steps is not None or args.stop_after is not None):
        parser.error("--dry-run cannot be combined with --steps or --stop-after")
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
    _default_nccl_p2p(args.config)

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

    code = 0
    failed = False
    trainer = None
    try:
        trainer = Trainer(
            args.config,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            benchmark=args.steps is not None,
            flex_cp=args.flex_cp,
            dry_run=args.dry_run,
        )
        if args.dry_run:
            # the report is printed; nothing to train
            pass
        elif args.steps is not None:
            trainer.train_n_step_test(args.steps, args.warmup_steps)
        else:
            trainer.train(max_steps=args.stop_after)
    except NonFiniteError as error:
        # every rank raised it on the same step (Trainer._abort_nonfinite),
        # so all leave together; nonzero so a launcher doesn't call it done
        print(f"rank {rank}: {error}", file=sys.stderr)
        code = NONFINITE_EXIT
    except BaseException:
        # don't block on destroy_process_group() if a single rank failed
        # (e.g. CUDA OOM while peers are inside NCCL); let torchrun tear down
        failed = True
        raise
    finally:
        if trainer is not None:
            # the data workers, before interpreter exit (Trainer.close)
            trainer.close()
        if dist.is_initialized() and not failed:
            dist.destroy_process_group()
    if code:
        sys.exit(code)


if __name__ == "__main__":
    main()
