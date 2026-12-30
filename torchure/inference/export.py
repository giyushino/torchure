"""
write a checkpoint's model weights as ONE plain state_dict file, an HF
directory, or a LoRA adapter state_dict.

a run under fsdp, tensor parallel or expert parallel saves its weights as
one file per shard. this reassembles them (the same resharding load every
resume uses) into a single file or HF directory. for LoRA runs, `--format
torch` and `--format hf` fold the adapters into the base weights first;
`--format lora` writes only the LoRA adapter tensors.

    uv run -m torchure.inference.export \
        --config configs/examples/qwen3_dense_climbmix_fsdp_h100.json --step 42000 \
        --out qwen3_0.6b_step42000.pt

single process, cpu; needs enough host memory for the full weights.
"""
import argparse

import torch

from torchure.checkpoint.checkpointer import Checkpointer
from torchure.config import load_config
from torchure.inference.common import load_checkpoint_model
from torchure.models.lora import has_lora, lora_state_dict
from torchure.utils import checkpoint_dir, load_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, default=None, help="default: the latest complete step")
    parser.add_argument("--out", required=True, help="path of the state_dict file or HF dir to write")
    parser.add_argument("--format", choices=("torch", "hf", "lora"), default="torch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    checkpointer = Checkpointer(checkpoint_dir(config))
    step = checkpointer.latest() if args.step is None else checkpointer.valid_step(args.step)
    assert step is not None, (
        "no complete checkpoint"
        + (f" at step {args.step}" if args.step is not None else "")
        + f" in {checkpointer.checkpoint_save_path}"
    )
    if args.format == "lora":
        model = load_checkpoint_model(config, step, merge=False, adapters_only=True)
        if not has_lora(model):
            raise ValueError("--format lora requires a LoRA config")
        adapters = lora_state_dict(model)
        torch.save(adapters, args.out)
        params = sum(t.numel() for t in adapters.values())
        print(f"step {step}: {params / 1e6:.2f}M adapter params -> {args.out}")
        return

    model = load_checkpoint_model(config, step, merge=True)
    if args.format == "hf":
        from torchure.inference.hf_export import export_hf
        export_hf(model, config, load_tokenizer(config["data"]["tokenizer"]), args.out)
    else:
        torch.save(model.state_dict(), args.out)
    params = sum(p.numel() for p in model.parameters())
    print(f"step {step}: {params / 1e9:.2f}B params -> {args.out}")


if __name__ == "__main__":
    main()
