"""
tests for torchure/models/hf_import.py against transformers, which is the
reference here and only an optional dependency (the `hf` extra).

run: uv run --extra hf tests/hf_import.py [--repo hf://Qwen/Qwen3-0.6B] [--device cpu]

  1. local: a small random Qwen3ForCausalLM and LlamaForCausalLM (tied, the
     3.2 1B layout, and untied, 8B's) saved by transformers, as one file and
     as several shards, read back by the importer. no network.
  2. hub (skip with --repo none): the real weights, using the same Hub
     snapshot cache as transformers. llama's repos are gated:
     --repo hf://meta-llama/Llama-3.2-1B needs HF_TOKEN and an accepted license.

each compares fp32 logits on the same ids, with and without right padding,
and every tensor bit for bit. also: range-read (streaming) loads, sharded /
pipeline-stage initialization, export back to transformers, and kv-cached
against uncached decoding.
"""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

import torch
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from tokenizers import Tokenizer, models

from torchure.models.hf_import import from_hf, open_repo, read_header, read_tensors, weight_files
from torchure.models.hf_import import hf_weight_key, load_hf_weights
from torchure.checkpoint.layout import ShardLayout
from torchure.inference.hf_export import export_hf
from torchure.inference.kv_cache import CachedDecoder
from torchure.models.hf_import import IMPORTERS, MODEL_TYPES, UnsupportedModel, hf_model_config
from torchure.models.layers import RotaryEmbedding
from torchure.models.llama3.llama3 import Llama3, Llama3RotaryEmbedding
from torchure.models.qwen3.qwen3 import Qwen3

TINY = Qwen3Config(
    vocab_size=512, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=24, rope_theta=1_000_000,
    tie_word_embeddings=True,
)
# the llama 3.2 1B layout in small: tied head, rope base 500k, eps 1e-5, an
# mlp width that is not 4x, gqa. head_dim is hidden_size / heads
LLAMA = dict(
    vocab_size=512, hidden_size=64, intermediate_size=176, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, rope_theta=500_000.0, rms_norm_eps=1e-5,
    bos_token_id=1, eos_token_id=2,
)
TINY_LLAMA = LlamaConfig(**LLAMA, tie_word_embeddings=True)
# llama 3 8B's: its own lm_head.weight in the file
TINY_LLAMA_UNTIED = LlamaConfig(**LLAMA, tie_word_embeddings=False)
# llama 3.1 and later. original_max is small so that a 48-token batch reaches
# past it and every branch (kept, interpolated, divided) has a frequency
SCALING = {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0}
TINY_LLAMA_SCALED = LlamaConfig(
    **{k: v for k, v in LLAMA.items() if k != "rope_theta"}, tie_word_embeddings=True,
    rope_parameters={"rope_type": "llama3", "rope_theta": 10_000.0, **SCALING,
                     "original_max_position_embeddings": 32},
)
# (label, transformers class, its config, our model name, our class)
FAMILIES = (
    ("qwen3", Qwen3ForCausalLM, TINY, "qwen3_dense", Qwen3),
    ("llama tied", LlamaForCausalLM, TINY_LLAMA, "llama3", Llama3),
    ("llama untied", LlamaForCausalLM, TINY_LLAMA_UNTIED, "llama3", Llama3),
    ("llama scaled rope", LlamaForCausalLM, TINY_LLAMA_SCALED, "llama3", Llama3),
)


def random_reference(cls, config):
    """transformers' init leaves every norm weight at 1: perturb, so a swapped norm shows."""
    reference = cls(config)
    with torch.no_grad():
        for name, param in reference.named_parameters():
            if param.ndim == 1:
                param.add_(0.3 * torch.randn_like(param))
            elif "embed_tokens" in name or "lm_head" in name:
                param.mul_(8)  # logits of order 1-10 instead of 0.1
    return reference.eval()


@torch.no_grad()
def compare(location: str, reference, vocab: int, device: str, tol: float, *,
            stream: bool = False, expect: type | None = None) -> str:
    reference = reference.float().to(device).eval()
    saved = reference.state_dict()
    tensors = 0
    for name, tensor in read_tensors(open_repo(location)):
        assert torch.equal(tensor.float(), saved[name].cpu()), f"{name}: bytes differ"
        tensors += 1

    model = from_hf(location, stream=stream).to(device).eval()
    assert expect is None or type(model) is expect, type(model)
    tied = model.lm_head.weight is model.token_emb.weight
    assert tied == reference.config.tie_word_embeddings, "the tie was not carried over"
    torch.manual_seed(0)
    ids = torch.randint(0, vocab, (3, 48), device=device)
    ours, theirs = model(ids), reference(input_ids=ids).logits
    worst = (ours - theirs).abs().max().item()
    assert worst < tol, f"{location}: logits differ by {worst}"
    assert torch.equal(ours.argmax(-1), theirs.argmax(-1)), f"{location}: argmax differs"

    # right padding: rows of different lengths
    mask = torch.ones_like(ids)
    mask[1, 30:] = 0
    mask[2, 11:] = 0
    ours = model(ids, attention_mask=mask)
    theirs = reference(input_ids=ids, attention_mask=mask).logits
    keep = mask.bool()
    padded = (ours[keep] - theirs[keep]).abs().max().item()
    assert padded < tol, f"{location}: padded logits differ by {padded}"
    return (f"{tensors} tensors identical, logits max abs diff {worst:.2e} "
            f"(padded {padded:.2e}), scale {theirs.abs().max().item():.1f}")


def test_local():
    for label, cls, tiny, name, ours in FAMILIES:
        torch.manual_seed(0)
        # qwen3 keeps transformers' own init, as this test always had
        reference = cls(tiny) if name == "qwen3_dense" else random_reference(cls, tiny)
        for shard_size in (None, "200KB"):
            with tempfile.TemporaryDirectory() as path:
                kwargs = {} if shard_size is None else {"max_shard_size": shard_size}
                reference.save_pretrained(path, **kwargs)
                files = weight_files(open_repo(path))
                assert (len(files) > 1) == (shard_size is not None), files
                stored = {name for file in files for name in read_header(open_repo(path), file)[0]}
                assert ("lm_head.weight" in stored) == (not tiny.tie_word_embeddings), label
                print(f"local {label}, {len(files)} file(s): "
                      f"{compare(path, reference, tiny.vocab_size, 'cpu', 1e-4, expect=ours)}")
                # the streaming path: only byte ranges, in small chunks, as over http
                ranges = Mock(wraps=open_repo(path))
                ranges.http = True
                want = from_hf(path)
                model = from_hf(path)
                params = dict(model.named_parameters())
                with torch.no_grad():
                    for param in params.values():
                        param.zero_()
                load_hf_weights(model, path, name, tensors=read_tensors(
                    ranges, chunk_mb=0.01, threads=2,
                    include=lambda key, name=name, params=params: (
                        hf_weight_key(key, name, params) in params),
                ))
                assert ranges.read.call_count > len(params) and not ranges.local_path.called
                for key, param in want.named_parameters():
                    assert torch.equal(params[key], param), key


def test_llama_config():
    """config.json -> models/llama3 arguments, and what the importer refuses."""
    hf = json.loads(TINY_LLAMA.to_json_string())
    assert MODEL_TYPES[hf["model_type"]] == "llama3"
    config_of = IMPORTERS["llama3"][0]
    assert config_of(hf) == {
        "num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "vocab_size": 512,
        "ffn_dim": 176, "norm_eps": 1e-5, "rope_base": 500_000.0, "tie_embeddings": True,
    }
    assert not config_of(json.loads(TINY_LLAMA_UNTIED.to_json_string()))["tie_embeddings"]
    # transformers 4.x wrote rope_theta at the top level (the hub's llama repos do)
    flat = {k: v for k, v in hf.items() if k != "rope_parameters"}
    flat |= {"rope_theta": 500_000.0, "rope_scaling": None}
    assert config_of(flat) == config_of(hf)
    for bad in ({"hidden_act": "gelu"}, {"attention_bias": True}, {"mlp_bias": True},
                {"head_dim": 24}, {"model_type": "qwen3"},
                {"rope_parameters": {"rope_theta": 500_000.0, "rope_type": "yarn", "factor": 8}}):
        try:
            config_of(hf | bad)
        except UnsupportedModel:
            pass
        else:
            raise AssertionError(f"imported an unsupported llama config: {bad}")
    # 3.1's scaled rope, as transformers 5 nests it and as the hub's repos have it
    want = {**SCALING, "original_max": 32}
    scaled = json.loads(TINY_LLAMA_SCALED.to_json_string())
    assert config_of(scaled)["rope_scaling"] == want
    old = {k: v for k, v in scaled.items() if k != "rope_parameters"} | {
        "rope_theta": 10_000.0,
        "rope_scaling": {**SCALING, "rope_type": "llama3", "original_max_position_embeddings": 32},
    }
    assert config_of(old) == config_of(scaled)
    print("llama config mapping: rope base, eps, mlp width, tie; unsupported variants rejected")


@torch.no_grad()
def test_scaled_rope():
    """llama 3.1's real numbers: transformers' frequencies, and logits past original_max."""
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    real = LlamaConfig(
        hidden_size=2048, num_attention_heads=32, max_position_embeddings=131_072,
        rope_parameters={"rope_type": "llama3", "rope_theta": 500_000.0, **SCALING,
                         "original_max_position_embeddings": 8192},
    )
    rope = Llama3RotaryEmbedding(64, 500_000.0, **SCALING, original_max=8192)
    torch.testing.assert_close(rope.inv_freq, LlamaRotaryEmbedding(real).inv_freq,
                               atol=0, rtol=1e-6)
    plain = RotaryEmbedding(64, base=500_000.0).inv_freq
    kept, divided = rope.inv_freq == plain, (rope.inv_freq * 8 / plain - 1).abs() < 1e-6
    assert kept.any() and divided.any() and (~kept & ~divided).any(), "a branch went untested"

    torch.manual_seed(3)
    reference = random_reference(LlamaForCausalLM, TINY_LLAMA_SCALED)
    ids = torch.randint(0, 512, (1, 600))
    with tempfile.TemporaryDirectory() as path:
        reference.save_pretrained(path)
        model = from_hf(path).eval()
    theirs = reference(input_ids=ids).logits
    worst = (model(ids) - theirs).abs().max().item()
    assert worst < 1e-4, worst
    model.rope = RotaryEmbedding(16, base=10_000.0)
    without = (model(ids) - theirs).abs().max().item()
    assert without > 100 * worst, f"the scaling made no difference ({without:.1e})"
    print(f"llama scaled rope: frequencies match, 600-token logits max abs diff {worst:.2e} "
          f"({without:.2e} with plain rope)")


def test_selective_reads():
    with tempfile.TemporaryDirectory() as path:
        file = "model.safetensors"
        weights = {"a": torch.tensor(0.), "b": torch.tensor(1.),
                   "c": torch.arange(255, dtype=torch.float32).reshape(15, 17),
                   "d": torch.empty(0, 3)}
        save_file(weights, Path(path) / file)
        local = open_repo(path)
        views = dict(read_tensors(local))
        views["a"].fill_(42)
        assert torch.equal(dict(read_tensors(local))["a"], weights["a"]), "modified the cache"

        # Record the byte requests against the same file. In particular, an
        # omitted tensor between two tiny tensors must not be coalesced back in.
        ranges = Mock(wraps=local)
        ranges.http = True
        limit = 37  # splits c across both element and row boundaries
        kept = dict(read_tensors(ranges, chunk_mb=limit / 2**20, threads=2,
                                 include=lambda name: name != "b"))
        assert kept.keys() == {"a", "c", "d"}
        assert all(torch.equal(value, weights[key]) for key, value in kept.items())
        header, base = read_header(local, file)
        lo, hi = (base + offset for offset in header["b"]["data_offsets"])
        payload = 0
        for call in ranges.read.call_args_list:
            if call.args[0] == file:
                _, start, length = call.args
                assert start + length <= lo or start >= hi, "requested an excluded tensor"
                if start >= base:
                    assert 0 < length <= limit
                    payload += length
        assert payload == sum(t.numel() * t.element_size() for t in kept.values())

        # A shard containing only skipped keys need not be on disk at all.
        index = {"weight_map": {**dict.fromkeys(weights, file), "unused": "other.safetensors"}}
        (Path(path) / "model.safetensors.index.json").write_text(json.dumps(index))
        assert dict(read_tensors(local, include=lambda k: k != "unused")).keys() == weights.keys()


def test_sharded_initialization():
    for label, cls, tiny, name, _ in FAMILIES:
        sharded_initialization(label, cls(tiny), name, tiny.tie_word_embeddings)


def sharded_initialization(label: str, reference, model_name: str, tied: bool):
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as path:
        reference.save_pretrained(path)
        full = dict(from_hf(path).named_parameters())
        for rank in range(3):
            model = from_hf(path)
            shapes, splits = {}, {}
            for param in model.parameters():
                shapes[id(param)] = tuple(param.shape)
                splits[id(param)] = ((0, 0),)
                size = (param.shape[0] + 2) // 3
                param.data = torch.empty((size, *param.shape[1:]))
            layout = ShardLayout((3,), (rank,), splits, shapes)
            load_hf_weights(model, path, model_name, layout=layout)
            for name, param in model.named_parameters():
                start = rank * param.shape[0]
                expected = torch.zeros_like(param)
                part = full[name][start:start + param.shape[0]]
                expected[:len(part)] = part
                torch.testing.assert_close(param, expected, atol=0, rtol=0)
        # A final pipeline stage owns lm_head but not token_emb. HF only
        # stores the embedding copy of a tied parameter; an untied repo has
        # both, and the head must get its own in either read order.
        tensors = list(read_tensors(open_repo(path)))
        for order in (tensors, tensors[::-1]):
            stage = from_hf(path)
            stage.token_emb = torch.nn.Identity()
            stage.blocks[0] = torch.nn.Identity()
            with torch.no_grad():
                for param in stage.parameters():
                    param.zero_()
            params = dict(stage.named_parameters())
            load_hf_weights(stage, path, model_name, tensors=(
                (name, tensor) for name, tensor in order
                if hf_weight_key(name, model_name, params) in params
            ))
            for name, param in stage.named_parameters():
                key = "token_emb.weight" if tied and name == "lm_head.weight" else name
                torch.testing.assert_close(param, full[key], atol=0, rtol=0)
        # the first stage: the embedding, no head
        stage = from_hf(path)
        stage.lm_head = torch.nn.Identity()
        with torch.no_grad():
            for param in stage.parameters():
                param.zero_()
        load_hf_weights(stage, path)
        for name, param in stage.named_parameters():
            torch.testing.assert_close(param, full[name], atol=0, rtol=0)
        if not tied:
            assert not torch.equal(full["lm_head.weight"], full["token_emb.weight"])
    print(f"local HF initialization, {label}: uneven shards, padding and pipeline stages "
          "match full weights")


def test_export():
    for label, cls, tiny, name, _ in FAMILIES:
        export_round_trip(label, random_reference(cls, tiny), name)


def export_round_trip(label: str, reference, model_name: str):
    tiny = reference.config
    with tempfile.TemporaryDirectory() as path:
        reference.save_pretrained(path)
        model = from_hf(path).eval()
        tok = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "<|endoftext|>": 1, "<|fim_pad|>": 2}, unk_token="[UNK]",
        ))
        config = {
            "model": {"name": model_name, "config": hf_model_config(path)},
            "data": {"eos_token": "<|endoftext|>", "pad_token": "<|fim_pad|>"},
        }
        destination = str(Path(path) / "export")
        export_hf(model, config, tok, destination)
        restored = AutoModelForCausalLM.from_pretrained(destination).float().eval()
        assert type(restored) is type(reference), type(restored)
        assert restored.config.tie_word_embeddings == tiny.tie_word_embeddings
        ids = torch.randint(0, tiny.vocab_size, (2, 13))
        with torch.no_grad():
            torch.testing.assert_close(
                restored(ids).logits, reference(ids).logits, atol=1e-5, rtol=1e-5,
            )
            # torchure -> transformers on the exported files, not via the reference
            torch.testing.assert_close(restored(ids).logits, model(ids), atol=1e-5, rtol=1e-5)
        # and back: the export is itself importable, bit for bit
        again = dict(from_hf(destination).named_parameters())
        for name, param in model.named_parameters():
            assert torch.equal(again[name], param), name
        assert hf_model_config(destination) == hf_model_config(path)
        assert Tokenizer.from_file(str(Path(destination) / "tokenizer.json")).to_str() == tok.to_str()
        tokenizer = AutoTokenizer.from_pretrained(destination)
        assert tokenizer.apply_chat_template(
            [{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=True,
        ) == "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
        try:
            export_hf(model, config, tok, destination)
        except FileExistsError:
            pass
        else:
            raise AssertionError("export overwrote an existing directory")
    print(f"HF export, {label}: transformers logits match, reimport identical, "
          "tokenizer preserved, overwrite rejected")


@torch.no_grad()
def test_kv_cache():
    """kv-cached decoding of an imported model: same logits and greedy tokens as without."""
    for label, cls, tiny, _, _ in FAMILIES:
        torch.manual_seed(1)
        reference = random_reference(cls, tiny)
        with tempfile.TemporaryDirectory() as path:
            reference.save_pretrained(path)
            model = from_hf(path).eval()
        prompt = torch.randint(0, tiny.vocab_size, (2, 9))
        new = 24
        plain, cached = prompt, prompt
        cache = CachedDecoder(model, prompt.size(1) + new)
        worst = 0.0
        for _ in range(new):
            want = model(plain)[:, -1]
            got = cache(cached[:, cache.length:])
            worst = max(worst, (got - want).abs().max().item())
            assert torch.equal(got.argmax(-1), want.argmax(-1)), f"{label}: greedy token differs"
            plain = torch.cat([plain, want.argmax(-1, keepdim=True)], dim=1)
            cached = torch.cat([cached, got.argmax(-1, keepdim=True)], dim=1)
        assert torch.equal(plain, cached)
        assert worst < 1e-4, f"{label}: cached logits differ by {worst}"
        # and the same continuation as transformers' own (cached) greedy decoding
        theirs = reference.generate(
            prompt, max_new_tokens=new, do_sample=False, pad_token_id=0, eos_token_id=None,
            use_cache=True,
        )
        assert torch.equal(theirs, cached), f"{label}: greedy continuation differs from transformers"
        print(f"kv cache, {label}: {new} greedy tokens equal uncached and transformers.generate, "
              f"logits max abs diff {worst:.2e}")


def test_hub(repo: str, device: str, *, stream: bool = False):
    name, _, revision = repo.removeprefix("hf://").partition("@")
    reference = AutoModelForCausalLM.from_pretrained(name, revision=revision or "main")
    print(f"{repo} on {device}: "
          f"{compare(repo, reference, reference.config.vocab_size, device, 2e-3, stream=stream)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="hf://Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stream", action="store_true", help="test cold Hub weight streaming")
    args = parser.parse_args()
    test_selective_reads()
    test_llama_config()
    test_scaled_rope()
    test_local()
    test_sharded_initialization()
    test_export()
    test_kv_cache()
    if args.repo != "none":
        test_hub(args.repo, args.device, stream=args.stream)
    print("all hf import tests passed")
