"""model registry and constructor dispatch (`model.name` -> class)."""

import torch.nn as nn

from torchure.models.dit.dit import Qwen3DiT
from torchure.models.inkling2.inkling2 import Inkling2
from torchure.models.kimi_k31.kimi_k31 import KimiK31
from torchure.models.llama3.llama3 import Llama3
from torchure.models.looped.looped import LoopedQwen3
from torchure.models.olmo3.olmo3 import Olmo3
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.models.vlm.vlm import Qwen3VL

MODEL_REGISTRY = {
    "qwen3_dense": Qwen3,
    "olmo3": Olmo3,
    "llama3": Llama3,
    "kimi_k31": KimiK31,
    "inkling2_mini": Inkling2,
    "looped_qwen3": LoopedQwen3,
    "qwen3_vl": Qwen3VL,
    "qwen3_dit": Qwen3DiT,
}


def build_model(model_name: str, model_config: dict) -> nn.Module:
    assert model_name in MODEL_REGISTRY, (
        f"model {model_name!r} is not implemented; registry: {list(MODEL_REGISTRY)}"
    )
    return MODEL_REGISTRY[model_name](**model_config)
