"""
load pretrained weights from a hugging face model repo, without transformers
or the safetensors package. hf:// uses the standard Hub download cache;
cached and local shards are memory-mapped. plain http(s), or hf:// with
--stream, reads only the needed byte ranges without a weight cache.

a .safetensors file is

    8 bytes     little-endian u64: N, the header's length
    N bytes     json: {name: {"dtype", "shape", "data_offsets": [start, end]}}
                (plus an optional "__metadata__")
    the rest    raw little-endian tensor bytes; offsets count from here

a repo holds one `model.safetensors`, or several files listed by
`model.safetensors.index.json` (its weight_map: tensor name -> file).

locations:
    hf://<org>/<name>[@<revision>]   a hub model repo; HF_TOKEN is sent if set
    https://host/prefix              any server that honors Range
    /abs/or/relative/dir             local disk

models: qwen3 (`qwen3_dense`) and llama (`llama3`: llama 3 / 3.1 / 3.2, tied
or untied head), picked by config.json's model_type. another model needs a
`<name>_config` (config.json -> model config) and a `<name>_key` (hf tensor
name -> state_dict name) in IMPORTERS, and its model_type in MODEL_TYPES.

run: uv run -m torchure.models.hf_import hf://Qwen/Qwen3-0.6B --prompt "The capital of France is"
     uv run -m torchure.models.hf_import hf://meta-llama/Llama-3.2-1B --prompt "The capital of France is"
"""

import itertools
import json
import math
import mmap
import re
import struct
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.errors import RemoteEntryNotFoundError
from huggingface_hub.utils import build_hf_headers
from torch import nn

from torchure.core.meta import materialize
from torchure.checkpoint.layout import ShardLayout, read_tensor
from torchure.dataloader.shards import Reader

DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
}


class _HubReader(Reader):
    def __init__(self, repo: str, revision: str):
        super().__init__(repo)
        self.revision = revision

    def local_path(self, path: str) -> str:
        try:
            filename = hf_hub_download(self.base, path, revision=self.revision)
        except RemoteEntryNotFoundError as exc:
            raise FileNotFoundError(path) from exc
        # The first metadata file resolves a branch/tag. Fetch the rest from
        # that same snapshots/<commit>/<path>, even if the branch moves.
        self.revision = Path(filename).parents[len(Path(path).parts) - 1].name
        return filename


def open_repo(location: str, *, stream: bool = False) -> Reader:
    if location.startswith("hf://"):
        repo, _, revision = location[len("hf://"):].partition("@")
        assert len(repo.split("/")) == 2, f"{location!r}: expected hf://<org>/<name>[@<revision>]"
        if not stream:
            return _HubReader(repo, revision or "main")
        # Resolve once so concurrent requests cannot mix two versions of a branch.
        commit = HfApi().model_info(repo, revision=revision or "main", expand=["sha"]).sha
        assert commit is not None
        reader = Reader(hf_hub_url(repo, "", revision=commit))
        reader.headers = build_hf_headers()
        return reader
    return Reader(location)


def read_header(reader: Reader, path: str) -> tuple[dict[str, dict], int]:
    """(a safetensors file's {tensor name: entry}, the byte its data starts at)."""
    (n,) = struct.unpack("<Q", reader.read(path, 0, 8))
    header = json.loads(reader.read(path, 8, n))
    header.pop("__metadata__", None)
    return header, 8 + n


def weight_files(reader: Reader, include: Callable[[str], bool] | None = None) -> list[str]:
    try:
        index = json.loads(reader.read("model.safetensors.index.json"))
    except FileNotFoundError:
        return ["model.safetensors"]
    return sorted({path for name, path in index["weight_map"].items()
                   if include is None or include(name)})


def _tensor(data, offset, entry):
    dtype, shape = DTYPES[entry["dtype"]], entry["shape"]
    count = math.prod(shape)
    start, end = entry["data_offsets"]
    if count * dtype.itemsize != end - start:
        raise ValueError(f"byte length {end - start} doesn't match {shape=} and {dtype=}")
    if not count:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)


def _mapped_tensors(paths, include):
    for path in paths:
        with open(path, "rb") as f:
            # Private writable mapping: tensor views keep it alive and writes
            # to them must never modify the shared Hub cache.
            data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        (n,) = struct.unpack_from("<Q", data)
        header = json.loads(data[8:8 + n])
        header.pop("__metadata__", None)
        for name, entry in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if include is None or include(name):
                yield name, _tensor(data, 8 + n + entry["data_offsets"][0], entry)


def read_tensors(reader: Reader, chunk_mb: float = 16, threads: int = 8, *,
                 include: Callable[[str], bool] | None = None):
    """
    an iterator of (name, tensor) over every tensor in the repo, in its
    stored dtype. hub downloads and http range reads start on return so
    model construction overlaps the transfer. for plain http(s), group
    neighbouring included tensors in ~chunk_mb reads.
    """
    files = weight_files(reader, include)
    if not reader.http:
        if isinstance(reader, _HubReader):
            pool = ThreadPoolExecutor(threads)
            paths = pool.map(reader.local_path, files)
            pool.shutdown(wait=False)  # futures hold only filenames, not weights
        else:
            paths = map(reader.local_path, files)
        return _mapped_tensors(paths, include)

    limit = int(chunk_mb * 2**20)
    if limit < 1:
        raise ValueError("chunk_mb must allow at least one byte per read")
    chunks = []  # (path, offset, length, [(name, entry, start within the chunk)])
    for path in files:
        header, base = read_header(reader, path)
        for name, entry in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if include is not None and not include(name):
                continue
            start, end = entry["data_offsets"]
            last = chunks[-1] if chunks else None
            if (last and last[0] == path and base + start == last[1] + last[2]
                    and base + end - last[1] <= limit):
                last[3].append((name, entry, base + start - last[1]))
                last[2] = base + end - last[1]
            else:
                chunks.append([path, base + start, end - start, [(name, entry, 0)]])

    # A single embedding can be hundreds of MB. Stripe that read too, rather
    # than stalling consumption/refill of the whole window behind one connection.
    spans = ((path, offset + pos, min(limit, length - pos))
             for path, offset, length, _ in chunks for pos in range(0, length, limit))
    pool = ThreadPoolExecutor(threads)

    # bounded in-flight reads (Executor.map's buffersize= is python 3.14+)
    def _bounded_reads():
        it = iter(spans)
        pending = deque(pool.submit(reader.read, *span)
                        for span in itertools.islice(it, 2 * threads))
        while pending:
            data = pending.popleft().result()
            if (span := next(it, None)) is not None:
                pending.append(pool.submit(reader.read, *span))
            yield data

    buffers = _bounded_reads()

    def tensors():
        try:
            for _, _, length, entries in chunks:
                if 0 < length <= limit:
                    data = bytearray(next(buffers))
                else:
                    data = bytearray(length)
                    for pos in range(0, length, limit):
                        data[pos:pos + limit] = next(buffers)
                for name, entry, start in entries:
                    yield name, _tensor(data, start, entry)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    return tensors()


# qwen3


class UnsupportedModel(ValueError, AssertionError):
    """
    a repo that is not one of the models here. raised from config.json alone,
    before any weights are read. (an AssertionError too: it used to be one.)
    """


def _require(ok, reason: str) -> None:
    if not ok:
        raise UnsupportedModel(reason)


def _rope(hf: dict, types: tuple[str, ...] = ("default",)) -> dict:
    # transformers 5 nests the rope settings; 4.x has them at the top level
    # (and older configs than that call rope_type `type`)
    rope = hf.get("rope_parameters")
    if not rope:
        scaling = hf.get("rope_scaling") or {}
        rope = {"rope_type": scaling.get("type", "default"), **scaling,
                "rope_theta": hf.get("rope_theta", 10_000.0)}
    _require(rope.get("rope_type", "default") in types, f"unsupported rope {rope}")
    return rope


def qwen3_config(hf: dict) -> dict:
    """a `qwen3_dense` model config from the repo's config.json."""
    _require(hf["model_type"] == "qwen3", f"model_type {hf['model_type']!r}, not qwen3")
    # what models/qwen3 hardcodes
    rope = _rope(hf)
    _require(rope["rope_theta"] == 1_000_000, f"unsupported rope {rope}")
    _require(hf["hidden_act"] == "silu", f"unsupported activation {hf['hidden_act']!r}")
    _require(not hf["attention_bias"], "models/qwen3 has no attention biases")
    _require(not hf.get("use_sliding_window"), "models/qwen3 has no sliding window")
    _require(hf["tie_word_embeddings"], "models/qwen3 ties lm_head to the embedding")
    return {
        "num_layers": hf["num_hidden_layers"],
        "num_heads": hf["num_attention_heads"],
        "num_kv_heads": hf["num_key_value_heads"],
        "emb_dim": hf["hidden_size"],
        "head_dim": hf["head_dim"],
        "vocab_size": hf["vocab_size"],
        "ffn_dim": hf["intermediate_size"],
        "norm_eps": hf["rms_norm_eps"],
    }


_QWEN3_LAYER = {
    "self_attn": "gqa", "mlp": "ffn",
    "input_layernorm": "norm1", "post_attention_layernorm": "norm2",
}


def qwen3_key(name: str) -> str | None:
    """an hf tensor name -> its models/qwen3 state_dict name; None = not loaded."""
    if name == "lm_head.weight":  # tied: the embedding is the head
        return None
    if name == "model.embed_tokens.weight":
        return "token_emb.weight"
    if name == "model.norm.weight":
        return "norm.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.(\w+)\.(.+)", name)
    assert m and m[2] in _QWEN3_LAYER, f"unexpected tensor {name!r}"
    return f"blocks.{m[1]}.{_QWEN3_LAYER[m[2]]}.{m[3]}"


# llama 3


def llama3_config(hf: dict) -> dict:
    """
    a `llama3` model config from the repo's config.json. models/llama3 takes
    the rope base, norm eps, mlp width and the tie as arguments, so any plain
    LlamaForCausalLM maps (3.2 1B / 3B tie the head, 3 / 3.1 8B do not), with
    plain rope or llama 3.1's scaled one.
    """
    _require(hf["model_type"] == "llama", f"model_type {hf['model_type']!r}, not llama")
    _require(hf["hidden_act"] == "silu", f"unsupported activation {hf['hidden_act']!r}")
    _require(not hf.get("attention_bias") and not hf.get("mlp_bias"), "models/llama3 has no biases")
    head_dim = hf["hidden_size"] // hf["num_attention_heads"]
    # models/llama3 has no separate head_dim (and no qk-norm)
    _require(hf.get("head_dim") in (None, head_dim), f"head_dim {hf.get('head_dim')} != {head_dim}")
    rope = _rope(hf, ("default", "llama3"))
    scaling = {}
    if rope.get("rope_type") == "llama3":  # 3.1 and later
        scaling = {"rope_scaling": {
            "factor": rope["factor"],
            "low_freq_factor": rope["low_freq_factor"],
            "high_freq_factor": rope["high_freq_factor"],
            "original_max": rope["original_max_position_embeddings"],
        }}
    return {
        "num_layers": hf["num_hidden_layers"],
        "num_heads": hf["num_attention_heads"],
        "num_kv_heads": hf.get("num_key_value_heads") or hf["num_attention_heads"],
        "emb_dim": hf["hidden_size"],
        "vocab_size": hf["vocab_size"],
        "ffn_dim": hf["intermediate_size"],
        "norm_eps": hf["rms_norm_eps"],
        "rope_base": rope["rope_theta"],
        "tie_embeddings": bool(hf.get("tie_word_embeddings", True)),
        **scaling,
    }


_LLAMA3_LAYER = {
    "self_attn": "attn", "mlp": "ffn",
    "input_layernorm": "norm1", "post_attention_layernorm": "norm2",
}


def llama3_key(name: str) -> str | None:
    """
    an hf tensor name -> its models/llama3 state_dict name. lm_head.weight
    keeps its name: an untied model has that parameter, a tied one does not
    (named_parameters lists the shared weight once, as token_emb.weight) and
    hf_weight_key drops it.
    """
    if name == "lm_head.weight":
        return "lm_head.weight"
    if name == "model.embed_tokens.weight":
        return "token_emb.weight"
    if name == "model.norm.weight":
        return "norm.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.(\w+)\.(.+)", name)
    assert m and m[2] in _LLAMA3_LAYER, f"unexpected tensor {name!r}"
    return f"blocks.{m[1]}.{_LLAMA3_LAYER[m[2]]}.{m[3]}"


# model name -> (config.json -> model config, hf tensor name -> state_dict name)
IMPORTERS = {
    "qwen3_dense": (qwen3_config, qwen3_key),
    "llama3": (llama3_config, llama3_key),
}
# config.json's model_type -> model name
MODEL_TYPES = {"qwen3": "qwen3_dense", "llama": "llama3"}


def hf_model_name(hf: dict) -> str:
    """the IMPORTERS entry for a repo's config.json."""
    model_type = hf.get("model_type")
    _require(model_type in MODEL_TYPES,
             f"no importer for model_type {model_type!r}; supported: {sorted(MODEL_TYPES)}")
    return MODEL_TYPES[model_type]


def hf_weight_key(name: str, model_name: str, params: dict) -> str | None:
    """
    the parameter of `params` an hf tensor fills, given what this process
    holds. a tied head is stored once, as the embedding: a pipeline stage
    that holds only the head takes it from there. a head tensor the model
    has no parameter for (tied, or another stage's) is not loaded.
    """
    key = IMPORTERS[model_name][1](name)
    if key == "token_emb.weight" and key not in params and "lm_head.weight" in params:
        return "lm_head.weight"
    if key == "lm_head.weight" and key not in params:
        return None
    return key


def hf_model_config(location: str, model_name: str | None = None) -> dict:
    """the model config for a repo; model_name None = by config.json's model_type."""
    hf = json.loads(open_repo(location).read("config.json"))
    return IMPORTERS[model_name or hf_model_name(hf)][0](hf)


def _model_tensors(reader: Reader, model_name: str):
    key_of = IMPORTERS[model_name][1]
    return read_tensors(reader, include=lambda name: key_of(name) is not None)


@torch.no_grad()
def load_hf_weights(model: nn.Module, location: str, model_name: str | None = None,
                    tensors=None, *, stream: bool = False,
                    layout: ShardLayout | None = None,
                    ignore_missing: set[str] | None = None) -> None:
    """
    copy the repo's weights into `model` (already built, any float dtype).
    every parameter (other than `ignore_missing`) must be filled exactly once,
    with the stored shape.
    `tensors`: a read_tensors() of the location that is already running.
    model_name None = by the repo's config.json.
    """
    if model_name is None:
        model_name = hf_model_name(json.loads(open_repo(location).read("config.json")))
    params = dict(model.named_parameters())  # a tied weight appears once
    ignore = set(ignore_missing) if ignore_missing else set()
    def key_of(name):
        return hf_weight_key(name, model_name, params)

    missing = set(params) - ignore
    # a head filled from the embedding (hf_weight_key). an untied repo also
    # stores the real lm_head.weight, which wins in either file order
    borrowed = set()
    layout = layout or ShardLayout()
    if tensors is None:
        tensors = read_tensors(
            open_repo(location, stream=stream), include=lambda name: key_of(name) in params
        )
    for name, tensor in tensors:
        key = key_of(name)
        if key is None:
            continue
        if key != IMPORTERS[model_name][1](name):
            if key not in missing:
                continue
            borrowed.add(key)
        elif key in borrowed:
            borrowed.remove(key)
            missing.add(key)
        assert key in missing, f"{name!r} -> {key!r}: not a parameter, or loaded twice"
        param = params[key]
        shape = layout.shapes.get(id(param), tuple(param.shape))
        assert shape == tuple(tensor.shape), (
            f"{name!r}: shape {tuple(tensor.shape)}, the model's {key!r} needs {shape}"
        )
        cuts = layout.splits.get(id(param), ())
        if cuts:
            tensor = read_tensor([tensor], lambda t: t, shape, (), (), cuts, layout)
        param.copy_(tensor)
        missing.remove(key)
    assert not missing, f"{location}: no weights for {sorted(missing)}"


def from_hf(location: str, model_name: str | None = None, *, stream: bool = False) -> nn.Module:
    """
    Build and fill the model; stream=True bypasses the Hub weight cache.
    model_name None = by config.json's model_type.
    """
    reader = open_repo(location, stream=stream)
    hf = json.loads(reader.read("config.json"))
    model_name = model_name or hf_model_name(hf)
    config = IMPORTERS[model_name][0](hf)
    tensors = _model_tensors(reader, model_name)
    # Importing the model implementations is appreciable on a cold process;
    # do it while the first network requests are already in flight.
    from torchure.models.builder import build_model

    # built on meta, then given uninitialized storage: torch's default init
    # in the module constructors is seconds per billion params on cpu, for
    # values the load overwrites. load_hf_weights checks every param is filled
    with torch.device("meta"):
        model = build_model(model_name, config)
    materialize(model, torch.device("cpu"))
    for module in model.modules():  # the buffers (rope's inv_freq)
        if hasattr(module, "init_buffers"):
            module.init_buffers()
    load_hf_weights(model, location, model_name, tensors)
    return model


if __name__ == "__main__":
    import argparse
    import time

    from torchure.utils import load_tokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("location", help="hf://<org>/<name>, a url prefix or a local dir")
    parser.add_argument("--tokenizer", default=None, help="default: the hf:// repo id")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--load-only", action="store_true", help="time loading without generation")
    parser.add_argument("--stream", action="store_true",
                        help="stream required hf:// weight ranges; do not use or populate the cache")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model = from_hf(args.location, stream=args.stream).eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"loaded {params / 1e6:.1f}M params in {time.perf_counter() - t0:.1f}s")
    if args.load_only:
        parser.exit()

    name = args.tokenizer or args.location.removeprefix("hf://").partition("@")[0]
    tokenizer = load_tokenizer(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    ids = torch.tensor([tokenizer.encode(args.prompt).ids], device=device)
    with torch.no_grad():
        for _ in range(args.tokens):  # greedy, no kv cache
            ids = torch.cat([ids, model(ids)[:, -1:].argmax(-1)], dim=1)
    print(tokenizer.decode(ids[0].tolist()))
