"""
pretrained weights for the vlm: a siglip checkpoint into the vision tower and
a qwen3 checkpoint into the decoder, read by models/hf_import.py's
safetensors reader (hf://<org>/<name>, http(s), or a local directory; no
transformers needed).

siglip: the tower's module names are hf's, so the mapping is a prefix:

    hf SiglipVisionModel / SiglipModel                 SiglipVisionTower
    [vision_model.]embeddings.patch_embedding.*        patch_embedding.*
    [vision_model.]embeddings.position_embedding.*     position_embedding.*
    [vision_model.]encoder.layers.N.*                  layers.N.*
    [vision_model.]post_layernorm.*                    post_layernorm.*
    [vision_model.]head.*                              not loaded: the pooling
                                                       head; the vlm takes the
                                                       patch features
    text_model.*, logit_scale, logit_bias              not loaded

(a SiglipModel checkpoint, e.g. google/siglip-base-patch16-224, has the
`vision_model.` prefix; a SiglipVisionModel saved on its own has it in
transformers 4 and not in 5.) the tower's output is hf's `last_hidden_state`.

the loaders fill full (unsharded) parameters: a ddp run, or pipeline stage 0.
under fsdp or tp a rank holds shards; that path is the trainer's
`init_from.hf`, which knows the shard layout and has no vlm importer yet.
"""

import json
import re
from collections.abc import Callable

import torch
import torch.nn as nn

from torchure.models.hf_import import open_repo, qwen3_config, qwen3_key, read_tensors


def siglip_config(hf: dict) -> dict:
    """SiglipVisionTower kwargs from a siglip config.json (the vision model's, or the full model's)."""
    hf = hf.get("vision_config", hf)
    assert hf.get("model_type", "siglip_vision_model") == "siglip_vision_model", (
        f"model_type {hf.get('model_type')!r}, not a siglip vision model"
    )
    # what models/vlm/siglip.py hardcodes
    assert hf.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh", hf.get("hidden_act")
    assert hf.get("num_channels", 3) == 3
    return {
        "image_size": hf.get("image_size", 224),
        "patch_size": hf.get("patch_size", 16),
        "emb_dim": hf.get("hidden_size", 768),
        "num_layers": hf.get("num_hidden_layers", 12),
        "num_heads": hf.get("num_attention_heads", 12),
        "ffn_dim": hf.get("intermediate_size", 3072),
        "norm_eps": hf.get("layer_norm_eps", 1e-6),
    }


def siglip_key(name: str) -> str | None:
    """an hf tensor name -> its SiglipVisionTower state_dict name; None = not loaded."""
    if name.startswith("text_model.") or name in ("logit_scale", "logit_bias"):
        return None
    name = name.removeprefix("vision_model.")
    if name.startswith("head."):
        return None
    if m := re.fullmatch(r"embeddings\.((?:patch|position)_embedding\..+)", name):
        return m[1]
    if m := re.fullmatch(r"encoder\.(layers\.\d+\..+)", name):
        return m[1]
    assert name.startswith("post_layernorm."), f"unexpected siglip tensor {name!r}"
    return name


@torch.no_grad()
def _fill(
    params: dict[str, nn.Parameter], location: str, key_of: Callable[[str], str | None],
    what: str,
) -> None:
    """copy the checkpoint's tensors into `params`: every one exactly once, shapes equal."""
    missing = set(params)
    tensors = read_tensors(open_repo(location), include=lambda name: key_of(name) in params)
    for name, tensor in tensors:
        key = key_of(name)
        if key is None:
            continue
        assert key in missing, f"{location}: {name!r} -> {key!r} is not a {what} parameter, or loaded twice"
        param = params[key]
        assert tuple(param.shape) == tuple(tensor.shape), (
            f"{location}: {name!r} has shape {tuple(tensor.shape)}, the {what}'s {key!r} "
            f"{tuple(param.shape)} (a different architecture, or a sharded parameter: "
            "pretrained weights load into unsharded parameters only)"
        )
        param.copy_(tensor)
        missing.remove(key)
    assert not missing, f"{location}: no weights for the {what}'s {sorted(missing)}"


def load_siglip(tower: nn.Module, location: str) -> None:
    """fill a SiglipVisionTower from a siglip checkpoint. its config must be the checkpoint's."""
    want = siglip_config(json.loads(open_repo(location).read("config.json")))
    have = {
        "image_size": tower.grid * tower.patch_embedding.stride[0],
        "patch_size": tower.patch_embedding.stride[0],
        "emb_dim": tower.emb_dim,
        "num_layers": len(tower.layers),
        "num_heads": tower.layers[0].self_attn.num_heads,
        "ffn_dim": tower.layers[0].mlp.fc1.out_features,
        "norm_eps": tower.post_layernorm.eps,
    }
    # shapes alone don't tell a different head count or norm epsilon
    assert have == want, f"{location} is a siglip tower of {want}, the model's is {have}"
    _fill(dict(tower.named_parameters()), location, siglip_key, "vision tower")


def load_qwen3(model: nn.Module, location: str) -> None:
    """
    fill the decoder of a Qwen3VL (or any qwen3) from a qwen3 checkpoint:
    the embedding, the blocks and the final norm. the vision tower and the
    projector are left as they are. on a pipeline stage, this stage's part.
    """
    want = qwen3_config(json.loads(open_repo(location).read("config.json")))
    have = {
        "emb_dim": model.emb_dim, "vocab_size": model.lm_head.out_features,
        "num_layers": len(model.blocks),
    }
    for key, value in have.items():
        assert want[key] == value, f"{location} has {key}={want[key]}, the model {value}"
    params = {
        name: p for name, p in model.named_parameters()
        if not name.startswith(("vision.", "projector."))
    }

    def key_of(name: str) -> str | None:
        key = qwen3_key(name)
        # tied; a last pipeline stage holds the weight as the head's
        if key == "token_emb.weight" and key not in params and "lm_head.weight" in params:
            return "lm_head.weight"
        return key

    _fill(params, location, key_of, "decoder")
