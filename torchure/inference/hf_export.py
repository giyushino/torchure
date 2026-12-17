"""Portable Qwen3 weights and tokenizer; safetensors is an optional export dependency."""

import json
import re
from pathlib import Path

from torchure.dataloader.chat import load_template
from torchure.models.hf_import import _QWEN3_LAYER

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def export_hf(model, config: dict, tokenizer, destination: str) -> None:
    if config["model"]["name"] != "qwen3_dense" or not model.causal:
        raise ValueError("HF export currently supports causal qwen3_dense only")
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
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "num_hidden_layers": len(model.blocks),
        "hidden_size": model.emb_dim,
        "num_attention_heads": cfg["num_heads"],
        "num_key_value_heads": cfg["num_kv_heads"],
        "head_dim": cfg["head_dim"],
        "intermediate_size": first.ffn.gate_proj.out_features,
        "vocab_size": model.token_emb.num_embeddings,
        "rms_norm_eps": model.norm.eps,
        "rope_theta": 1_000_000,
        "rope_scaling": None,
        "max_position_embeddings": context,
        "hidden_act": "silu",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": True,
        "use_cache": True,
        "eos_token_id": eos,
        "pad_token_id": pad,
        "torch_dtype": str(model.token_emb.weight.dtype).removeprefix("torch."),
    }
    modules = {value: key for key, value in _QWEN3_LAYER.items()}
    weights = {}
    for name, param in model.named_parameters():
        if name == "token_emb.weight":
            key = "model.embed_tokens.weight"
        elif name == "norm.weight":
            key = "model.norm.weight"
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
