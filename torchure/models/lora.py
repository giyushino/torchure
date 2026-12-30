"""
LoRA (Low-Rank Adaptation) for linear layers.

`LoRALinear` subclasses `nn.Linear` so the frozen base `weight` and `bias`
keep their original `state_dict` keys (`blocks.0.gqa.q_proj.weight`). That
keeps HF import, checkpoint loading, and model contracts unchanged, while
adding trainable `lora_a` (r, in_features) and `lora_b` (out_features, r)
parameters in fp32.

`lora_a` is initialized uniformly in `[-1/sqrt(in_features), 1/sqrt(in_features)]`
(elementwise, shape-independent along dim 0 so it is safe on FSDP shards), and
`lora_b` is initialized to zero so step 0 reproduces the base model exactly.
"""

import math
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)

_BASE_DTYPES = {
    None: None,
    "none": None,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class LoRALinear(nn.Linear):
    """`nn.Linear` with a frozen base weight and low-rank trainable adapters."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        # initialize nn.Module directly and reuse `base`'s weight/bias tensors
        # so meta-device construction and tied weights keep their identities
        nn.Module.__init__(self)
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = base.weight
        self.bias = base.bias

        self.lora_rank = r
        self.lora_alpha = float(alpha)
        self.lora_scaling = float(alpha) / r
        self.lora_dropout = float(dropout)

        device = base.weight.device
        # fp32 masters: optimizer updates don't round away under bf16 training
        self.lora_a = nn.Parameter(torch.empty((r, self.in_features), dtype=torch.float32, device=device))
        self.lora_b = nn.Parameter(torch.empty((self.out_features, r), dtype=torch.float32, device=device))
        if not self.lora_a.is_meta:
            self.reset_lora()

    @torch.no_grad()
    def reset_lora(self) -> None:
        """elementwise init (exact even when FSDP has sharded dim 0 of lora_a / lora_b)."""
        bound = 1.0 / math.sqrt(self.in_features)
        self.lora_a.uniform_(-bound, bound)
        self.lora_b.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        autocast = torch.is_autocast_enabled(x.device.type)
        if not autocast and x.dtype != self.weight.dtype:
            base = F.linear(x.to(self.weight.dtype), self.weight, self.bias).to(x.dtype)
        else:
            base = F.linear(x, self.weight, self.bias)

        h = F.dropout(x, p=self.lora_dropout, training=self.training) if self.lora_dropout > 0.0 else x
        if not autocast and h.dtype != self.lora_a.dtype:
            delta = F.linear(F.linear(h.to(self.lora_a.dtype), self.lora_a), self.lora_b).to(base.dtype)
        else:
            delta = F.linear(F.linear(h, self.lora_a), self.lora_b)
        return base + delta * self.lora_scaling

    @torch.no_grad()
    def to_linear(self) -> nn.Linear:
        """return a plain `nn.Linear` with `lora_b @ lora_a` folded into `weight`."""
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        merged = self.weight.detach().float() + (self.lora_b.detach().float() @ self.lora_a.detach().float()) * self.lora_scaling
        linear.weight.copy_(merged.to(self.weight.dtype))
        if self.bias is not None:
            linear.bias.copy_(self.bias.detach())
        return linear

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, lora_r={self.lora_rank}, "
            f"lora_alpha={self.lora_alpha:g}, lora_dropout={self.lora_dropout:g}"
        )


def is_lora_param(name: str) -> bool:
    """whether a `state_dict` / `named_parameters` key is a LoRA adapter tensor."""
    leaf = name.rpartition(".")[2]
    return leaf in ("lora_a", "lora_b")


def has_lora(model: nn.Module) -> bool:
    return any(isinstance(m, LoRALinear) for m in model.modules())


def lora_param_names(model: nn.Module) -> set[str]:
    """every state_dict key belonging to LoRA adapter weights."""
    return {
        name for name, _ in model.named_parameters(remove_duplicate=False)
        if is_lora_param(name)
    }


def trainable_param_names(model: nn.Module) -> set[str]:
    """every state_dict key belonging to trainable parameters."""
    return {
        name for name, p in model.named_parameters(remove_duplicate=False)
        if p.requires_grad
    }


def non_trainable_keys(model: nn.Module) -> set[str]:
    """every state_dict key that is frozen or a buffer (skipped by adapter-only checkpoints)."""
    trainable = trainable_param_names(model)
    return {name for name in model.state_dict() if name not in trainable}


def init_lora_weights(model: nn.Module) -> None:
    """initialize `lora_a` and zero `lora_b` on every wrapped layer."""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.reset_lora()


def apply_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    targets: Iterable[str] | None = None,
    base_dtype: str | torch.dtype | None = None,
) -> int:
    """
    wrap every `nn.Linear` whose leaf name is in `targets` with `LoRALinear`,
    freeze all non-LoRA parameters, and optionally cast frozen linear /
    embedding weights to `base_dtype` (e.g. `"bfloat16"` to halve base HBM).

    safe on the `meta` device. returns the number of wrapped layers.
    """
    wanted = set(DEFAULT_TARGETS if targets is None else targets)
    dtype = _BASE_DTYPES[base_dtype] if isinstance(base_dtype, str) or base_dtype is None else base_dtype

    # collect replacements first so we don't mutate module dicts while iterating
    to_wrap: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear) or not isinstance(module, nn.Linear):
            continue
        parent_name, _, attr = name.rpartition(".")
        if attr in wanted:
            parent = model.get_submodule(parent_name) if parent_name else model
            to_wrap.append((parent, attr, module))

    if not to_wrap:
        raise ValueError(
            f"lora.targets {sorted(wanted)} matched no nn.Linear modules in {type(model).__name__}"
        )

    for parent, attr, linear in to_wrap:
        setattr(parent, attr, LoRALinear(linear, r=r, alpha=alpha, dropout=dropout))

    lora_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, LoRALinear)
        for p in (m.lora_a, m.lora_b)
    }
    for param in model.parameters():
        param.requires_grad_(id(param) in lora_ids)

    if dtype is not None:
        # cast every frozen float param (including norms and tied embeddings):
        # frozen weights never get optimizer updates, and matching norm dtype
        # avoids dtype-mismatch fallbacks on CPU / fused RMSNorm
        for param in model.parameters():
            if not param.requires_grad and param.is_floating_point():
                param.data = param.data.to(dtype)

    return len(to_wrap)


def apply_lora_config(model: nn.Module, config: dict) -> int:
    """apply `config["lora"]` if enabled; returns the number of wrapped layers (0 when off)."""
    lora = config.get("lora")
    if not lora or not lora.get("enabled"):
        return 0
    return apply_lora(
        model,
        r=lora["r"],
        alpha=lora["alpha"],
        dropout=lora["dropout"],
        targets=lora["targets"],
        base_dtype=lora["base_dtype"],
    )


def save_adapter_only(config: dict) -> bool:
    """
    whether checkpoints should store only trainable LoRA weights.

    defaults to True when LoRA is enabled and `init_from` supplies the base
    weights (hf or checkpoint), and False otherwise (no external base to
    reload from). `lora.save_base` overrides the default.
    """
    lora = config.get("lora")
    if not lora or not lora.get("enabled"):
        return False
    if lora["save_base"] is not None:
        return not lora["save_base"]
    init = config.get("init_from") or {}
    return bool(init.get("hf") or init.get("checkpoint"))


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """plain CPU state_dict containing only LoRA adapter tensors."""
    keys = lora_param_names(model)
    return {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
        if name in keys
    }


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """fold every `LoRALinear` into a plain `nn.Linear` in place and return `model`."""
    wrapped: list[tuple[nn.Module, str, LoRALinear]] = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapped.append((parent, attr, module))
    for parent, attr, module in wrapped:
        setattr(parent, attr, module.to_linear())
    return model
