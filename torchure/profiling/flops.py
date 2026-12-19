"""
training FLOPs per token and MFU, by the README's counting convention
(TorchTitan's, for plain causal attention):

    FLOPs/token = 6 N + 6 * layers * query_heads * head_dim * (seq_len + 1)

N counts every weight the forward applies: the output head once, embedding
lookups not at all (a tied embedding is the head; an untied table is left
out), and a block applied k times (looped) k times. `layers` is likewise
block applications. recomputation (activation checkpointing) is excluded.

the formula holds for a dense decoder whose every layer attends causally
over the whole row. for anything else `flops_per_token` returns None with
the reason, and no MFU is logged: a wrong number is worse than none.

    document masking     attended pairs depend on the data
    sliding windows      (olmo3) pairs depend on the window
    bidirectional        (causal: false, masked diffusion) twice the pairs
    moe                  only the routed experts' weights are applied
    vlm, dit             a vision tower / patch tokens the formula can't see

MFU = 100 * tokens/sec * FLOPs/token / (devices * peak FLOP/s per device).
the peak is the config's `perf.peak_tflops` (dense bf16 TFLOP/s of ONE
device, e.g. 835 for an H100 NVL, 989 for an H100 SXM): there is no table of
gpus here to go stale or to guess wrong.
"""

import torch
import torch.nn as nn

from torchure.models.builder import build_model
from torchure.models.llama3.llama3 import Llama3
from torchure.models.looped.looped import LoopedCore, LoopedQwen3
from torchure.models.qwen3.qwen3 import Qwen3

# exact classes, not isinstance: a subclass (vlm, dit) changes what a token costs
_PLAIN_CAUSAL = (Qwen3, LoopedQwen3, Llama3)


def meta_model(config: dict) -> nn.Module:
    """the config's whole model on the meta device: shapes only, no storage."""
    with torch.device("meta"):
        return build_model(config["model"]["name"], config["model"]["config"])


def count_params(model: nn.Module) -> int:
    """distinct parameters (a tied weight once)."""
    return sum(p.numel() for p in model.parameters())


def flops_per_token(config: dict, model: nn.Module | None = None) -> tuple[int | None, str]:
    """
    (FLOPs per trained token, how it was counted), or (None, why the formula
    doesn't apply). `model` must be the WHOLE model (unsharded; meta is
    fine), not a rank's shards; built on meta from the config if not given.
    """
    if model is None:
        model = meta_model(config)
    name = config["model"]["name"]
    if type(model) not in _PLAIN_CAUSAL:
        return None, f"model {name!r} is not a plain causal dense decoder"
    if config["objective"]["name"] != "AR":
        return None, f"objective {config['objective']['name']!r} is not autoregressive"
    if not getattr(model, "causal", True):
        return None, "attention is bidirectional (causal: false)"
    if config["doc_mask"]:
        return None, "doc_mask: attended pairs depend on the data"

    applied = count_params(model)
    if model.lm_head.weight is not model.token_emb.weight:
        # a lookup, not a matmul
        applied -= model.token_emb.weight.numel()
    layers = 0
    for block in model.blocks:
        if isinstance(block, LoopedCore):
            applied += (block.num_loops - 1) * count_params(block)
            layers += len(block.layers) * block.num_loops
        else:
            layers += 1
    attention = model.transformer_blocks()[0].tp_layout().attention
    seq_len = config["data"]["seq_len"]
    pairs = layers * attention.num_heads * attention.head_dim * (seq_len + 1)
    how = (
        f"6 x {applied:,} applied params + 6 x {layers} layers x {attention.num_heads} heads "
        f"x {attention.head_dim} head_dim x ({seq_len} + 1)"
    )
    return 6 * applied + 6 * pairs, how


def mfu(tokens_per_sec: float, flops: int, devices: int, peak_tflops: float) -> float:
    """percent of `devices` x `peak_tflops` (TFLOP/s each) that the run used."""
    return 100.0 * tokens_per_sec * flops / (devices * peak_tflops * 1e12)
