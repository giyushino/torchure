"""
shared model / tokenizer / checkpoint loading for the one-off inference
scripts (perplexity eval, chat repl, export). they run outside the Trainer:
a single process, straight off a checkpoint dir on disk.
"""
import os

from torchure.checkpoint.checkpointer import Checkpointer
from torchure.config import load_config  # noqa: F401 -- re-exported for the scripts
from torchure.kernels import set_triton_kernels
from torchure.models.builder import build_model
from torchure.models.lora import (
    apply_lora_config,
    has_lora,
    lora_param_names,
    merge_lora,
    non_trainable_keys,
)
from torchure.utils import checkpoint_dir, load_tokenizer


def _load_init_base(model, config: dict) -> None:
    """reload frozen base weights for an adapter-only LoRA checkpoint."""
    init = config["init_from"]
    lora_keys = lora_param_names(model) if has_lora(model) else None
    if init["hf"]:
        from torchure.models.hf_import import load_hf_weights
        load_hf_weights(
            model, init["hf"], config["model"]["name"], ignore_missing=lora_keys,
        )
    elif init["checkpoint"]:
        path = os.path.abspath(os.path.expanduser(init["checkpoint"]))
        source = Checkpointer(path)
        step = source.latest() if init["step"] is None else source.valid_step(init["step"])
        assert step is not None, f"no complete base checkpoint in {path}"
        source.load_model(model, step, ignore_missing=lora_keys)
    else:
        raise ValueError(
            "adapter-only checkpoint needs init_from.hf or init_from.checkpoint to reload base weights"
        )


def load_checkpoint_model(
    config: dict, step: int, *, merge: bool = True, adapters_only: bool = False,
):
    """
    build `model` for `config` and load `step` (reassembling any sharded
    checkpoint onto one process). for LoRA checkpoints, reloads base weights
    from `init_from` when the checkpoint stored adapters only, and folds the
    adapters into plain `nn.Linear` layers when `merge=True`.
    """
    model = build_model(config["model"]["name"], config["model"]["config"])
    apply_lora_config(model, config)

    checkpointer = Checkpointer(checkpoint_dir(config))
    assert checkpointer.valid_step(step) is not None, (
        f"no complete checkpoint at step {step} in {checkpointer.checkpoint_save_path}"
    )
    trainer_state = checkpointer._load_if_saved(step, "trainer.pt") or {}
    if trainer_state.get("adapter_only"):
        if not adapters_only:
            _load_init_base(model, config)
        checkpointer.load_model(
            model, step, ignore_missing=non_trainable_keys(model),
        )
    else:
        checkpointer.load_model(model, step)

    if merge and has_lora(model):
        merge_lora(model)
    return model


def load_model_and_tokenizer(config: dict, step: int, device: str):
    set_triton_kernels(config.get("triton_kernels", True))
    tokenizer = load_tokenizer(config["data"]["tokenizer"])
    model = load_checkpoint_model(config, step, merge=True)
    model.to(device).eval()
    return model, tokenizer
