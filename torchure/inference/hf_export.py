"""
Portable weights and tokenizer for transformers: causal qwen3_dense
(Qwen3ForCausalLM) and llama3 (LlamaForCausalLM). the inverse of
models/hf_import.py; safetensors is an optional export dependency.
"""

import json
import re
from pathlib import Path

from torchure.dataloader.chat import load_template
from torchure.models.hf_import import _LLAMA3_LAYER, _QWEN3_LAYER

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def _qwen3(model, cfg: dict) -> dict:
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "head_dim": cfg["head_dim"],
        "rope_theta": 1_000_000,
        "tie_word_embeddings": True,
    }


def _llama3(model, cfg: dict) -> dict:
    scaling = cfg.get("rope_scaling")
    if scaling is not None:
        scaling = {
            "rope_type": "llama3",
            "factor": scaling["factor"],
            "low_freq_factor": scaling["low_freq_factor"],
            "high_freq_factor": scaling["high_freq_factor"],
            "original_max_position_embeddings": scaling["original_max"],
        }
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "head_dim": model.emb_dim // cfg["num_heads"],
        "rope_theta": model.rope.base,
        "rope_scaling": scaling,
        "mlp_bias": False,
        "tie_word_embeddings": model.lm_head.weight is model.token_emb.weight,
        # LlamaConfig's own defaults are llama 2's (1 / 2)
        "bos_token_id": None,
    }


# model name -> (the model-specific part of config.json, hf layer name -> ours)
EXPORTERS = {
    "qwen3_dense": (_qwen3, _QWEN3_LAYER),
    "llama3": (_llama3, _LLAMA3_LAYER),
}


def export_hf(model, config: dict, tokenizer, destination: str) -> None:
    name = config["model"]["name"]
    if name not in EXPORTERS or not getattr(model, "causal", True):
        raise ValueError(f"HF export supports causal {' / '.join(EXPORTERS)} only, not {name!r}")
    describe, layers = EXPORTERS[name]
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError("HF export needs the optional dependency: uv sync --extra export") from exc
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    first = model.blocks[0]
    cfg = config["model"]["config"]
    eos = tokenizer.token_to_id(config["data"]["eos_token"])
    pad = tokenizer.token_to_id(config["data"]["pad_token"])
    context = config["data"].get("seq_len", 32768)
    source = config["data"].get("source")
    trained = isinstance(source, dict) and source.get("chat_template")
    hf = {
        "num_hidden_layers": len(model.blocks),
        "hidden_size": model.emb_dim,
        "num_attention_heads": cfg["num_heads"],
        "num_key_value_heads": cfg["num_kv_heads"],
        "intermediate_size": first.ffn.gate_proj.out_features,
        "vocab_size": model.token_emb.num_embeddings,
        "rms_norm_eps": model.norm.eps,
        "rope_scaling": None,
        "max_position_embeddings": context,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_cache": True,
        "eos_token_id": eos,
        "pad_token_id": pad,
        "torch_dtype": str(model.token_emb.weight.dtype).removeprefix("torch."),
    } | describe(model, cfg)
    modules = {value: key for key, value in layers.items()}
    weights = {}
    for name, param in model.named_parameters():
        if name == "token_emb.weight":
            key = "model.embed_tokens.weight"
        elif name == "norm.weight":
            key = "model.norm.weight"
        elif name == "lm_head.weight":  # an untied head; a tied one is listed once, above
            key = "lm_head.weight"
        else:
            match = re.fullmatch(r"blocks\.(\d+)\.(\w+)\.(.+)", name)
            if match is None or match[2] not in modules:
                raise ValueError(f"no HF mapping for parameter {name}")
            key = f"model.layers.{match[1]}.{modules[match[2]]}.{match[3]}"
        weights[key] = param.detach().cpu().contiguous()
    save_file(weights, root / "model.safetensors", metadata={"format": "pt"})
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "config.json").write_text(json.dumps(hf, indent=2))
    (root / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": config["data"]["eos_token"],
        "pad_token": config["data"]["pad_token"],
        "model_max_length": context,
        # the template the conversations were rendered with, when one was set
        "chat_template": (load_template(trained, config["data"]["tokenizer"])
                          if trained else CHAT_TEMPLATE),
    }, indent=2))
    end_turn = tokenizer.token_to_id("<|im_end|>")
    (root / "generation_config.json").write_text(json.dumps({
        "eos_token_id": eos if end_turn is None or end_turn == eos else [eos, end_turn],
        "pad_token_id": pad,
    }, indent=2))
