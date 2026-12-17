"""
tests for torchure/models/hf_import.py against transformers, which is the
reference here and only an optional dependency (the `hf` extra).

run: uv run --extra hf tests/hf_import.py [--repo hf://Qwen/Qwen3-0.6B] [--device cpu]

  1. local: a small random Qwen3ForCausalLM saved by transformers, as one
     file and as several shards, read back by the importer. no network.
  2. hub (skip with --repo none): the real weights, using the same Hub
     snapshot cache as transformers.

each compares fp32 logits on the same ids, with and without right padding,
and every tensor bit for bit.
"""

import argparse
import json
import tempfile
from pathlib import Path
from unittest.mock import Mock

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
from tokenizers import Tokenizer, models

from torchure.models.hf_import import from_hf, open_repo, read_header, read_tensors, weight_files
from torchure.models.hf_import import load_hf_weights
from torchure.checkpoint.layout import ShardLayout
from torchure.inference.hf_export import export_hf
from torchure.models.hf_import import hf_model_config

TINY = Qwen3Config(
    vocab_size=512, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=24, rope_theta=1_000_000,
    tie_word_embeddings=True,
)


@torch.no_grad()
def compare(location: str, reference, vocab: int, device: str, tol: float, *,
            stream: bool = False) -> str:
    reference = reference.float().to(device).eval()
    saved = reference.state_dict()
    tensors = 0
    for name, tensor in read_tensors(open_repo(location)):
        assert torch.equal(tensor.float(), saved[name].cpu()), f"{name}: bytes differ"
        tensors += 1

    model = from_hf(location, stream=stream).to(device).eval()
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
    torch.manual_seed(0)
    reference = Qwen3ForCausalLM(TINY)
    for shard_size in (None, "200KB"):
        with tempfile.TemporaryDirectory() as path:
            kwargs = {} if shard_size is None else {"max_shard_size": shard_size}
            reference.save_pretrained(path, **kwargs)
            files = weight_files(open_repo(path))
            assert (len(files) > 1) == (shard_size is not None), files
            print(f"local, {len(files)} file(s): "
                  f"{compare(path, reference, TINY.vocab_size, 'cpu', 1e-4)}")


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
    torch.manual_seed(42)
    reference = Qwen3ForCausalLM(TINY)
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
            load_hf_weights(model, path, layout=layout)
            for name, param in model.named_parameters():
                start = rank * param.shape[0]
                expected = torch.zeros_like(param)
                part = full[name][start:start + param.shape[0]]
                expected[:len(part)] = part
                torch.testing.assert_close(param, expected, atol=0, rtol=0)
        # A final pipeline stage owns lm_head but not token_emb. HF only
        # stores the embedding copy of this tied parameter.
        stage = from_hf(path)
        stage.token_emb = torch.nn.Identity()
        stage.blocks[0] = torch.nn.Identity()
        with torch.no_grad():
            for param in stage.parameters():
                param.zero_()
        load_hf_weights(stage, path)
        for name, param in stage.named_parameters():
            key = "token_emb.weight" if name == "lm_head.weight" else name
            torch.testing.assert_close(param, full[key], atol=0, rtol=0)
    print("local HF initialization: uneven shards and padding match full weights")


def test_export():
    with tempfile.TemporaryDirectory() as path:
        reference = Qwen3ForCausalLM(TINY).eval()
        reference.save_pretrained(path)
        model = from_hf(path).eval()
        tok = Tokenizer(models.WordLevel(
            {"[UNK]": 0, "<|endoftext|>": 1, "<|fim_pad|>": 2}, unk_token="[UNK]",
        ))
        config = {
            "model": {"name": "qwen3_dense", "config": hf_model_config(path)},
            "data": {"eos_token": "<|endoftext|>", "pad_token": "<|fim_pad|>"},
        }
        destination = str(Path(path) / "export")
        export_hf(model, config, tok, destination)
        restored = AutoModelForCausalLM.from_pretrained(destination).float().eval()
        ids = torch.randint(0, TINY.vocab_size, (2, 13))
        with torch.no_grad():
            torch.testing.assert_close(
                restored(ids).logits, reference(ids).logits, atol=1e-5, rtol=1e-5,
            )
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
    print("HF export: transformers logits match, tokenizer preserved, overwrite rejected")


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
    test_local()
    test_sharded_initialization()
    test_export()
    if args.repo != "none":
        test_hub(args.repo, args.device, stream=args.stream)
    print("all hf import tests passed")
