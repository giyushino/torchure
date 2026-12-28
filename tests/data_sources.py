"""
raw sources (torchure/dataloader/sources.py) on small synthetic files. cpu
only, no network: a word-level tokenizer is built in memory and the http
path runs against a local range-capable server.

every doc is unique ("f<file> d<index>" plus filler), so a doc's first two
tokens say exactly which doc it is.

    uv run tests/data_sources.py
"""

import functools
import gzip
import http.server
import io
import json
import os
import pickle
import random
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
try:
    from compression import zstd  # stdlib from python 3.14
except ImportError:
    from backports import zstd  # same api, pypi backports.zstd
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from torchure.dataloader.builder import build_dataloader
from torchure.dataloader.chat import FORMATS, InvalidConversation
from torchure.dataloader.mixture import CHAT_WORKERS, MixtureLoader
from torchure.dataloader.replay import cached_eval, eval_sources
from torchure.dataloader.shards import write_index
from torchure.dataloader.sources import RowConfig, Vision, open_source, source_manifest

SPECIALS = [
    "<|endoftext|>", "<|fim_pad|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
    "<|im_start|>", "<|im_end|>",
]
BLOCK_MB = 4096 / 2**20  # the jsonl minimum


def make_tokenizer() -> Tokenizer:
    words = ["[UNK]", "x", "é"] + [f"f{i}" for i in range(10)] + [f"d{i}" for i in range(5000)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(SPECIALS)
    return tok


TOK = make_tokenizer()
EOS = TOK.token_to_id("<|endoftext|>")
PAD = TOK.token_to_id("<|fim_pad|>")


def docs_for(file: int, n: int, rng: random.Random) -> list[str]:
    """doc lengths from 1 to ~3000 words (the long ones span several 4KB blocks)."""
    out = []
    for i in range(n):
        filler = rng.choice([0, 1, 5, 40, 300, 3000 if rng.random() < 0.05 else 2])
        out.append(" ".join([f"f{file}", f"d{i}"] + ["x"] * filler + (["é"] if i % 7 == 0 else [])))
    return out


def write_jsonl(path: str, docs: list[str], trailing_newline: bool = True) -> bytes:
    body = "\n".join(json.dumps({"text": d, "id": i}) for i, d in enumerate(docs))
    body = (body + ("\n" if trailing_newline else "")).encode()
    with open(path, "wb") as f:
        f.write(body)
    return body


def make_text_dir(root: str) -> dict[str, list[str]]:
    """a jsonl dir, a compressed dir and a parquet dir, each with its docs in file order."""
    rng = random.Random(0)
    out = {}
    os.makedirs(f"{root}/jsonl/sub")
    docs = []
    for f, (n, nl) in enumerate([(400, True), (250, False), (3, True)]):
        d = docs_for(f, n, rng)
        write_jsonl(f"{root}/jsonl/{'sub/' if f == 1 else ''}{f}.jsonl", d, nl)
        docs.append(d)
    # list order is sorted paths: 0.jsonl, 2.jsonl, sub/1.jsonl
    out["jsonl"] = docs[0] + docs[2] + docs[1]

    os.makedirs(f"{root}/zst")
    d0, d1 = docs_for(3, 120, rng), docs_for(4, 80, rng)
    write_jsonl(f"{root}/zst/a.jsonl", d0)
    write_jsonl(f"{root}/zst/b.jsonl", d1)
    for name, fn, ext in (("a", zstd.compress, ".zst"), ("b", gzip.compress, ".gz")):
        with open(f"{root}/zst/{name}.jsonl", "rb") as f:
            data = fn(f.read())
        os.remove(f"{root}/zst/{name}.jsonl")
        with open(f"{root}/zst/{name}.jsonl{ext}", "wb") as f:
            f.write(data)
    out["zst_mixed"] = d0 + d1

    os.makedirs(f"{root}/parquet")
    pdocs = []
    for f in range(3):
        d = docs_for(5 + f, 61 + 17 * f, rng)
        table = pa.table({"id": list(range(len(d))), "text": d})
        pq.write_table(table, f"{root}/parquet/part{f}.parquet", row_group_size=7)
        pdocs += d
    out["parquet"] = pdocs
    return out


def rows_cfg(seq_len: int = 32, vision: Vision | None = None) -> RowConfig:
    return RowConfig(seq_len, TOK, EOS, PAD, -100, vision)


def all_texts(src) -> list[str]:
    return [t for b in src.blocks for t in src.records(b)["text"]]


def test_jsonl_blocks(root: str, docs: dict) -> None:
    for block_mb in (BLOCK_MB, 3 * BLOCK_MB, 16):
        src = open_source(f"{root}/jsonl", rows_cfg(), block_mb, 1)
        assert all_texts(src) == docs["jsonl"], f"block_mb {block_mb}: lines lost or doubled"
    src = open_source(f"{root}/jsonl", rows_cfg(), BLOCK_MB, 1)
    assert len(src.blocks) > 20, len(src.blocks)
    # blocks inside one long line own nothing
    assert any(not src.records(b)["text"] for b in src.blocks)
    # min_blocks shrinks blocks
    small = open_source(f"{root}/jsonl", rows_cfg(), 16, 30)
    assert len(small.blocks) >= 30 and all_texts(small) == docs["jsonl"]
    # files glob
    sub = open_source({"path": f"{root}/jsonl", "files": "sub/*"}, rows_cfg(), BLOCK_MB, 1)
    assert all_texts(sub) == docs["jsonl"][403:]
    # a single file location
    one = open_source(f"{root}/jsonl/2.jsonl", rows_cfg(), BLOCK_MB, 1)
    assert all_texts(one) == docs["jsonl"][400:403]
    print("ok  jsonl: byte-range blocks own each line exactly once, any block size")


def test_conversations(root: str) -> None:
    messages = [
        {"role": "system", "content": "f0"},
        {"role": "user", "content": "f1"},
        {"role": "assistant", "content": "d42 é d43"},
        {"role": "user", "content": "f2"},
        {"role": "assistant", "content": "d44"},
    ]
    path = f"{root}/chat.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps({"messages": messages}) + "\n")
        f.write(json.dumps({"messages": messages}) + "\n")
    src = open_source({"path": path, "messages_field": "messages"}, rows_cfg(16), 16, 1)
    batch = src.fetch(src.blocks[0])
    ids, labels = batch["input_ids"].flatten(), batch["labels"].flatten()
    expected = TOK.encode("".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
    ), add_special_tokens=False).ids + [EOS]
    assert ids[:2 * len(expected)].tolist() == expected * 2
    end = TOK.token_to_id("<|im_end|>")
    assert labels[labels != -100].tolist() == [
        TOK.token_to_id("d42"), TOK.token_to_id("é"), TOK.token_to_id("d43"),
        end, TOK.token_to_id("d44"), end,
    ] * 2
    assert (labels[ids == PAD] == -100).all() and (labels[ids == EOS] == -100).all()
    # Parquet nested message columns must have the same interpretation.
    parquet = f"{root}/chat.parquet"
    pq.write_table(pa.Table.from_pylist([{"messages": messages}] * 2), parquet)
    other = open_source({"path": parquet, "messages_field": "messages"}, rows_cfg(16), 16, 1)
    assert all(np.array_equal(batch[k], other.fetch(other.blocks[0])[k]) for k in batch)
    print("ok  SFT: exact ChatML tokens, assistant-only labels, conversation boundaries and padding")


QWEN3_TEMPLATE = str(Path(__file__).parent / "fixtures" / "qwen3_chat_template.jinja")
TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "é forecast",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}}]
DOLCI = [
    {"role": "system", "functions": json.dumps(TOOLS), "function_calls": None,
     "content": "You are a helpful function-calling AI assistant. You are provided with "
                "function signatures within <functions></functions> XML tags."},
    {"role": "user", "content": "f1", "functions": None, "function_calls": "null"},
    {"role": "assistant", "content": None, "functions": None,
     "function_calls": 'weather(city="d7 é", days=2, hourly=true)\nGet Time(zone=None)'},
    {"role": "environment", "content": "d8", "functions": None, "function_calls": None},
    {"role": "assistant", "content": "d9", "functions": None, "function_calls": None},
]


def test_chat_templates(root: str) -> None:
    def source(records, seq_len=64, **spec):
        path = f"{root}/chat_{len(os.listdir(root))}.jsonl"
        with open(path, "w") as f:
            f.writelines(json.dumps({"messages": m}) + "\n" for m in records)
        return open_source({"path": path, "messages_field": "messages", **spec},
                           rows_cfg(seq_len), 16, 1)

    def supervised(src, record):
        text, spans = src.formatter.render(record)
        return text, [text[a:b] for a, b in spans]

    # the dolci adapter: tools from the system turn, python-style calls, environment -> tool
    messages, tools = FORMATS["dolci"](DOLCI)
    calls = [{"type": "function", "function": {"name": name, "arguments": arguments}}
             for name, arguments in (("weather", {"city": "d7 é", "days": 2, "hourly": True}),
                                     ("Get Time", {"zone": None}))]
    assert tools == TOOLS and messages == [
        {"role": "user", "content": "f1"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "content": "d8"},
        {"role": "assistant", "content": "d9"},
    ]
    plain = [{"role": "system", "content": "f0"}, {"role": "user", "content": "f1"},
             {"role": "assistant", "content": "d42"}, {"role": "user", "content": "f2"},
             {"role": "assistant", "content": "d43 é"}]
    src = source([DOLCI, plain], format="dolci", chat_template=QWEN3_TEMPLATE)
    # our rendering is transformers' rendering of the same template
    try:
        from transformers import PreTrainedTokenizerFast
    except ImportError:
        print("skip chat template parity: transformers is not installed (uv sync --extra hf)")
    else:
        with open(QWEN3_TEMPLATE) as f:
            reference = PreTrainedTokenizerFast(tokenizer_object=TOK, chat_template=f.read())
        for conversation, functions in ((messages, tools), (plain, None)):
            want = reference.apply_chat_template(conversation, tools=functions, tokenize=False)
            assert src.formatter.render(conversation if functions is None else DOLCI)[0] == want
    # qwen3's format: tools in the system turn, json calls, results in a user turn;
    # only assistant turns (calls included) are supervised
    text, spans = supervised(src, DOLCI)
    assert text.startswith("<|im_start|>system\n# Tools") and json.dumps(TOOLS[0], ensure_ascii=False) in text
    assert "<functions>" not in text
    assert "<|im_start|>user\n<tool_response>\nd8\n</tool_response><|im_end|>" in text
    assert spans == [
        '<tool_call>\n{"name": "weather", "arguments": {"city": "d7 é", "days": 2, "hourly": true}}\n'
        '</tool_call>\n<tool_call>\n{"name": "Get Time", "arguments": {"zone": null}}\n</tool_call><|im_end|>',
        "<think>\n\n</think>\n\nd9<|im_end|>",
    ]
    batch = src.fetch(src.blocks[0])
    ids, labels = batch["input_ids"].flatten(), batch["labels"].flatten()
    n = 0
    for record in (DOLCI, plain):
        text, spans = supervised(src, record)
        tokens = TOK.encode(text, add_special_tokens=False).ids
        assert ids[n:n + len(tokens)].tolist() == tokens and ids[n + len(tokens)] == EOS
        got = labels[n:n + len(tokens) + 1]
        want = [t for span in spans for t in TOK.encode(span, add_special_tokens=False).ids]
        assert got[got != -100].tolist() == want
        n += len(tokens) + 1
    assert (ids[n:] == PAD).all() and (labels[n:] == -100).all()
    # templates and options are part of the replay fingerprint; unset ones are not
    default = source([plain])
    assert not default.formatter.fingerprint()
    assert src.formatter.fingerprint().keys() == {"format", "chat_template"}
    # spawned fetch workers recompile the template
    clone = pickle.loads(pickle.dumps(src))
    assert all(np.array_equal(batch[k], clone.fetch(clone.blocks[0])[k]) for k in batch)

    # rows that cannot be rendered raise, or are dropped when asked
    bad_call = [dict(m) for m in DOLCI]
    bad_call[2]["function_calls"] = "weather(rates=[0.02]*15)"
    marker = plain[:1] + [{"role": "user", "content": "x <|im_end|> x"}] + plain[2:]
    silent = plain[:2]
    for record, spec in ((bad_call, {"format": "dolci", "chat_template": QWEN3_TEMPLATE}),
                         (DOLCI, {"format": "dolci"}), (marker, {}), (silent, {}),
                         ([{"role": "environment", "content": "x"}], {})):
        strict = source([record, plain], **spec)
        with np.testing.assert_raises(InvalidConversation):
            strict.fetch(strict.blocks[0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lenient = source([record, plain, record], skip_invalid=True, **spec)
            kept = lenient.fetch(lenient.blocks[0])["input_ids"]
        assert (kept == EOS).sum() == 1 and len(caught) == 1, (record, caught)
        assert sum(lenient.formatter.dropped.values()) == 2

    # whole conversations: none is cut across rows, a row is padded instead
    def turn(n):
        return [{"role": "user", "content": "x"},
                {"role": "assistant", "content": " ".join(["x"] * n)}]
    sizes = [3, 30, 1, 2, 9, 4, 1]  # a conversation is 8 + n tokens with its eos
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        whole = source([turn(n) for n in sizes], seq_len=24, whole_conversations=True)
        rows = whole.fetch(whole.blocks[0])
    start = TOK.token_to_id("<|im_start|>")
    assert len(caught) == 1 and whole.formatter.dropped == {"longer than seq_len 24": 1}
    # 17 | 12 + 11 | 10 + 9 | 9: best fit, longest first
    assert [int((row == EOS).sum()) for row in rows["input_ids"]] == [1, 2, 2, 1]
    assert [int((row != PAD).sum()) for row in rows["input_ids"]] == [17, 23, 19, 9]
    for row, labels in zip(rows["input_ids"], rows["labels"], strict=True):
        assert row[0] == start and row[row != PAD][-1] == EOS
        assert (labels[row == PAD] == -100).all()
    assert (rows["labels"] != -100).sum() == sum(n + 1 for n in sizes if n != 30)
    # the default packing still cuts: the same conversations fill rows without padding
    cut = source([turn(n) for n in sizes], seq_len=24)
    assert (cut.fetch(cut.blocks[0])["input_ids"][:-1] != PAD).all()
    # every conversation dropped: no rows, which the loader treats as an empty block
    none = source([turn(30)], seq_len=24, whole_conversations=True, skip_invalid=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert none.fetch(none.blocks[0])["input_ids"].shape == (0, 24)
    print("ok  SFT templates: transformers parity, dolci tools, supervised calls, "
          "invalid rows, whole-conversation packing")


def test_compressed(root: str, docs: dict) -> None:
    try:
        open_source(f"{root}/zst", rows_cfg(), BLOCK_MB, 1)
    except AssertionError as e:
        assert "mixed file kinds" in str(e)
    else:
        raise AssertionError("a .zst + .gz directory must be rejected")
    a = open_source({"path": f"{root}/zst", "files": "*.zst"}, rows_cfg(), BLOCK_MB, 1)
    b = open_source({"path": f"{root}/zst", "files": "*.gz"}, rows_cfg(), BLOCK_MB, 1)
    assert len(a.blocks) == 1 and a.window_blocks == 1
    assert all_texts(a) + all_texts(b) == docs["zst_mixed"]
    print("ok  compressed: zst and gz files are whole-file blocks")


def test_parquet(root: str, docs: dict) -> None:
    src = open_source(f"{root}/parquet", rows_cfg(), 16, 1)
    assert len(src.blocks) == sum(-(-n // 7) for n in (61, 78, 95))
    reads = []
    real = src.reader.read
    src.reader.read = lambda *a, **k: reads.append(a) or real(*a, **k)
    assert all_texts(src) == docs["parquet"]
    assert len(reads) == len(src.blocks), "one range read per row group"
    print("ok  parquet: row-group blocks, one range read each")


def test_pack(root: str) -> None:
    """rows are the block's docs + eos, concatenated, cut at seq_len, tail dropped."""
    src = open_source(f"{root}/jsonl", rows_cfg(seq_len=32), BLOCK_MB, 1)
    for b in src.blocks[:30]:
        texts = src.records(b)["text"]
        flat = [t for enc in TOK.encode_batch(texts) for t in enc.ids + [EOS]]
        n = len(flat) // 32
        got = src.fetch(b)["input_ids"]
        assert got.shape == (n, 32) and got.dtype == np.uint16
        assert got.ravel().tolist() == flat[:n * 32]
    print("ok  pack: rows match tokenize + eos + cut")


def make_caption_parquet(root: str, n: int = 23) -> list[tuple[str, np.ndarray]]:
    os.makedirs(f"{root}/coco")
    rng = np.random.default_rng(0)
    caps, imgs, ref = [], [], []
    for i in range(n):
        h, w = (48, 64) if i % 2 else (40, 33)
        arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG" if i % 3 else "PNG")
        caption = " ".join(["d" + str(i)] + ["x"] * (i % 9))
        caps.append(caption)
        imgs.append({"bytes": buf.getvalue(), "path": None})
        ref.append(buf.getvalue())
    table = pa.table({"image": imgs, "caption": caps})
    pq.write_table(table, f"{root}/coco/train.parquet", row_group_size=5)
    return list(zip(caps, ref, strict=True))


def test_captions(root: str) -> None:
    data = make_caption_parquet(root)
    vision = Vision(image_size=16, num_image_tokens=4)
    seq_len = 12
    spec = {"path": f"{root}/coco", "text_field": "caption", "image_field": "image"}
    src = open_source(spec, rows_cfg(seq_len, vision), 16, 1)
    assert src.keys == ("input_ids", "labels", "pixel_values")
    out = [src.fetch(b) for b in src.blocks]
    ids = np.concatenate([o["input_ids"] for o in out])
    labels = np.concatenate([o["labels"] for o in out])
    pixels = np.concatenate([o["pixel_values"] for o in out])
    prefix = [TOK.token_to_id("<|vision_start|>")] + [TOK.token_to_id("<|image_pad|>")] * 4 \
        + [TOK.token_to_id("<|vision_end|>")]
    for i, (caption, raw) in enumerate(data):
        seq = (prefix + TOK.encode(caption, add_special_tokens=False).ids + [EOS])[:seq_len]
        want = seq + [PAD] * (seq_len - len(seq))
        assert ids[i].tolist() == want, (i, ids[i], want)
        want_labels = [-100] * 6 + seq[6:] + [-100] * (seq_len - len(seq))
        assert labels[i].tolist() == want_labels
        image = Image.open(io.BytesIO(raw))
        image.draft("RGB", (16, 16))
        image = image.convert("RGB").resize((16, 16), Image.Resampling.BICUBIC)
        assert np.array_equal(pixels[i], np.asarray(image).transpose(2, 0, 1))
    try:
        open_source(spec, rows_cfg(seq_len, None), 16, 1)
    except AssertionError as e:
        assert "vision tower" in str(e)
    else:
        raise AssertionError("image_field without a vision model must be rejected")
    print("ok  captions: prefix + caption + eos + pad, labels masked, pixels decoded")

    cfg = loader_cfg(spec, seq_len=seq_len, global_batch_size=4, micro_batch_size=2)
    loader = MixtureLoader(cfg, 0, 1, 10, tokenizer=TOK, vision=vision, pin_memory=False)
    batch = next(loader)
    loader.close()
    assert batch["pixel_values"].dtype == torch.uint8
    assert batch["pixel_values"].shape == (2, 3, 16, 16)
    assert batch["labels"].dtype == torch.int64 and (batch["labels"][:, :6] == -100).all()
    print("ok  captions: loader batches carry uint8 pixel_values and masked labels")


def loader_cfg(source=None, mix=None, **kw) -> dict:
    cfg = {"source": source, "mix": mix, "seq_len": 32, "global_batch_size": 8,
           "micro_batch_size": 2, "seed": 3, "block_mb": BLOCK_MB, "window_blocks": 2,
           "prefetch_windows": 2, "fetch_threads": 4, "eos_token": "<|endoftext|>",
           "pad_token": "<|fim_pad|>"}
    return cfg | kw


def run(loader, n: int) -> list[dict]:
    return [next(loader) for _ in range(n)]


def test_replay(root: str) -> None:
    docs = [f"d{i}" for i in range(300)]
    raw = write_jsonl(f"{root}/fixed.jsonl", docs)
    path = Path(root) / "fixed.jsonl.zst"
    path.write_bytes(zstd.compress(raw))
    cache = Path(root) / "cache"
    opts = {"cache_dir": str(cache), "subset_seed": 7, "shuffle_seed": 9, "tokens": 47}
    cfg = loader_cfg(source=str(path), seq_len=4, replay=opts)

    def loader(rank=0, dp=1, **changes):
        return build_dataloader(cfg | changes, TOK, -100, rank, dp, 10)

    small = loader()
    large = loader(replay=opts | {"tokens": 600})
    expected = np.array([[TOK.token_to_id(d), EOS] for d in docs], dtype=np.uint32)
    assert np.array_equal(large.rows, expected.reshape(-1, 4))
    assert np.array_equal(small.rows, large.rows[:11])
    assert not small.rows.flags.writeable
    assert len(list(cache.glob("*.bin"))) == 1
    with patch("torchure.dataloader.replay._build", side_effect=AssertionError("cache miss")):
        assert np.array_equal(loader(seq_len=2).rows, expected[:23])

    # Compare logical batches across rank layouts, including partial epochs.
    def batches(dp, micro, steps, state=None):
        ranks = [loader(r, dp, micro_batch_size=micro, workers=dp) for r in range(dp)]
        if state:
            for rank in ranks:
                rank.load_state_dict(state)
        return torch.cat([next(rank)["input_ids"] for _ in range(steps * 8 // (dp * micro))
                          for rank in ranks])

    reference = batches(1, 8, 6)
    for epoch in range(4):
        assert sorted(reference[epoch * 11:(epoch + 1) * 11].tolist()) == sorted(small.rows.tolist())
    for dp, micro in ((2, 2), (4, 1), (8, 1)):
        assert torch.equal(reference, batches(dp, micro, 6))
    run(small, 9)  # 16 consumed rows plus a held microbatch
    state = small.state_dict(prefetched=True)
    assert torch.equal(reference[16:], batches(4, 2, 4, state))
    with np.testing.assert_raises(ValueError):
        large.load_state_dict(state)
    with np.testing.assert_raises(ValueError):
        loader(replay=opts | {"tokens": 601})
    assert np.array_equal(loader().rows, small.rows)
    # Every document occurs once across uncompressed byte-range boundaries.
    raw_loader = loader(source=f"{root}/fixed.jsonl", replay=opts | {"tokens": 600})
    assert sorted(raw_loader.rows.reshape(-1, 2).tolist()) == sorted(expected.tolist())
    print("ok  replay: zstd, JSONL, nested prefixes, global batches and elastic restore")


def test_balanced_replay(root: str) -> None:
    path = Path(root) / "balanced"
    path.mkdir()
    for i in range(4):
        docs = [f"f{i} d{j}" for j in range(300)]
        raw = b"".join(json.dumps({"text": d}).encode() + b"\n" for d in docs)
        (path / f"{i}.jsonl.zst").write_bytes(zstd.compress(raw))
    opts = {"cache_dir": f"{root}/balanced_cache", "tokens": 120, "sample_blocks": 4,
            "validation_tokens": 60, "validation_blocks": 4, "shuffle_documents": True}
    cfg = loader_cfg(source=str(path), seq_len=4, replay=opts)

    def load(rank=0, dp=1, **overrides):
        return build_dataloader(cfg | {"replay": opts | overrides}, TOK, -100, rank, dp, 10)

    small = load()
    large = load(tokens=240)
    assert np.array_equal(small.rows, large.rows[:30])
    nested = load()
    assert np.array_equal(nested.rows, small.rows)
    assert nested.manifests == small.manifests
    docs = small.rows.reshape(-1, 3)
    assert np.all(docs[:, 2] == EOS)
    assert np.all(np.unique(docs[:, 0], return_counts=True)[1] == 10)
    assert len(set(map(tuple, docs))) == 40
    assert max(docs[:, 1]) > TOK.token_to_id("d100")  # not contiguous shard prefixes
    held = cached_eval({"data": cfg, "eval": {"tokens": None}}, None, TOK, -100, 0, 1)
    assert not set(map(tuple, docs)).intersection(map(tuple, held.tokens.reshape(-1, 3)))
    assert load(sample_blocks=2).manifests != small.manifests
    with np.testing.assert_raises(ValueError):
        load(sample_blocks=5)
    with np.testing.assert_raises(ValueError):
        load(tokens=4000)

    # Thirty rows per epoch: a two-rank stripe crosses the epoch boundary.
    expected = torch.cat([b["input_ids"] for b in run(small, 30)])
    a, b = expected.reshape(2, 40, 3).numpy()
    assert not np.array_equal(a, b)
    assert sorted(a.tolist()) == sorted(b.tolist()) == sorted(docs.tolist())
    ranks = [load(r, 2) for r in range(2)]
    assert torch.equal(expected, torch.cat([next(r)["input_ids"] for _ in range(15) for r in ranks]))
    with np.testing.assert_raises(ValueError):
        load(shuffle_documents=False).load_state_dict(small.state_dict())
    clipped = load(tokens=124)
    epoch = torch.cat([b["input_ids"] for b in run(clipped, 16)]).flatten()[:124]
    assert epoch[-1] == clipped.rows[-1, -1]
    assert sorted(epoch.tolist()) == sorted(clipped.rows.flatten().tolist())
    print("ok  balanced replay: nested budgets, document shuffling, split and rank invariance")


def test_validation(root: str) -> None:
    path = f"{root}/duplicate.jsonl"
    docs = [f"d{i}" for i in range(1000)]
    write_jsonl(path, docs + docs[::-1])
    opts = {"tokens": 3200, "validation_tokens": 300, "split_seed": 19,
            "cache_dir": f"{root}/splits"}
    cfg = loader_cfg(source=path, seq_len=4, replay=opts)
    ev = {"source": None, "sources": {}, "tokens": 293, "seed": 8}
    config = {"data": cfg, "eval": ev}
    assert eval_sources(config) == {"heldout": None}
    train = build_dataloader(cfg, TOK, -100, 0, 1, 10)
    held = cached_eval(config, None, TOK, -100, 0, 1)
    assert not set(train.rows[:, ::2].flat).intersection(held.tokens[::2])
    changed = cfg | {"replay": opts | {"tokens": 400, "subset_seed": 20}}
    other = cached_eval(config | {"data": changed}, None, TOK, -100, 0, 1)
    assert np.array_equal(other.tokens, held.tokens)
    assert other.manifest["cache_key"] == held.manifest["cache_key"]
    ranks = [cached_eval(config, None, TOK, -100, rank, 4) for rank in range(4)]
    labels = torch.cat([b["labels"] for stripe in zip(*ranks, strict=True) for b in stripe])
    assert np.array_equal(labels[labels != -100].numpy(), held.tokens)
    assert len(held.tokens) == 293
    fixed = {"path": path, "tokens": 100, "block_mb": BLOCK_MB}
    adjusted = config | {"data": cfg | {"block_mb": 16}}
    assert cached_eval(config, fixed, TOK, -100, 0, 1).manifest == cached_eval(
        adjusted, fixed, TOK, -100, 0, 1).manifest
    assert cached_eval(config, {"path": path, "tokens": 50}, TOK, -100, 0, 1).manifest[
        "eval_tokens"] == 50
    print("ok  validation: document isolation, stable holdout, global budget and padding")


def test_chat_replay(root: str) -> None:
    """fixed subsets and token-budgeted eval of a conversation source keep its supervision."""
    rng = random.Random(4)
    records = []
    for i in range(120):
        turns = [{"role": "system", "content": "f0"}] if i % 3 == 0 else []
        for t in range(rng.randint(1, 3)):
            turns.append({"role": "user", "content": " ".join(["x"] * rng.randint(1, 6))})
            turns.append({"role": "assistant", "content": f"d{i} d{1000 + t}"})
        records.append({"messages": turns})
    path = f"{root}/chat_replay.jsonl"
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    spec = {"path": path, "messages_field": "messages"}
    # the streaming source's own tokens and labels, one conversation after another
    src = open_source(spec, rows_cfg(8), 16, 1)
    ids, keeps = src.formatter.encode([r["messages"] for r in records])
    want_ids, want_keep = np.concatenate(ids), np.concatenate(keeps)
    assert 0 < want_keep.sum() < len(want_keep)
    cache = f"{root}/chat_cache"
    opts = {"cache_dir": cache, "tokens": 1600, "shuffle_seed": 9}
    cfg = loader_cfg(source=spec, seq_len=8, replay=opts, block_mb=16)

    def loader(rank=0, dp=1, **changes):
        return build_dataloader(cfg | changes, TOK, -100, rank, dp, 10)

    def check(batch):
        ids, labels = batch["input_ids"], batch["labels"]
        assert labels is not ids and ((labels == ids) | (labels == -100)).all()

    one = loader()
    assert one.keys == ("input_ids", "labels")
    # one block, so the cached prefix is the file's conversations in order
    assert np.array_equal(one.rows.reshape(-1), want_ids[:1600])
    assert np.array_equal(one.mask.reshape(-1), want_keep[:1600])
    epoch = [next(one) for _ in range(len(one.rows) // 2)]
    for batch in epoch:
        check(batch)
    got = {(tuple(i.tolist()), tuple(lab.tolist())) for b in epoch
           for i, lab in zip(b["input_ids"], b["labels"], strict=True)}
    want = {(tuple(i.tolist()), tuple(np.where(k, i, -100).tolist()))
            for i, k in zip(want_ids[:1600].reshape(-1, 8), want_keep[:1600].reshape(-1, 8),
                            strict=True)}
    assert got == want, "an epoch is the cached rows, each with its own labels"
    # the same global batches on any mesh, labels included
    ranks = [loader(r, 2, micro_batch_size=1) for r in range(2)]
    one = loader()
    for _ in range(12):
        a = next(one)
        b = [next(r) for r in ranks]
        assert all(torch.equal(a[k], torch.cat([x[k] for x in b])) for k in a)
    # shuffled documents keep each conversation's supervision with its tokens
    docs = loader(replay=opts | {"shuffle_documents": True})
    batches = [next(docs) for _ in range(len(docs.rows) // 2)]
    for batch in batches:
        check(batch)
    supervised = sum(int((b["labels"] != -100).sum()) for b in batches)
    assert supervised == int(want_keep[:1600].sum())
    flat_ids = torch.cat([b["input_ids"].flatten() for b in batches]).numpy()
    flat_lab = torch.cat([b["labels"].flatten() for b in batches]).numpy()
    bounds = np.flatnonzero(flat_ids == EOS) + 1
    shuffled = {(tuple(i.tolist()), tuple(lab.tolist()))
                for i, lab in zip(np.split(flat_ids, bounds), np.split(flat_lab, bounds),
                                  strict=True)}
    whole = {(tuple(i.tolist()), tuple(np.where(k, i, -100).tolist()))
             for i, k in zip(ids, keeps, strict=True)}
    assert len(shuffled & whole) >= len(shuffled) - 1, "all but the clipped last conversation"

    # token-budgeted eval: the same masking, padding past the budget
    config = {"data": cfg | {"replay": None},
              "eval": {"tokens": 100, "seed": 1, "source": None, "sources": {}}}
    rows = cached_eval(config, spec, TOK, -100, 0, 1)
    scored = torch.cat([b["labels"].flatten() for b in rows])
    assert (scored != -100).sum() == want_keep[:100].sum() and (scored[100:] == -100).all()
    assert scored[:100][torch.from_numpy(want_keep[:100])].tolist() == \
        want_ids[:100][want_keep[:100]].tolist()
    assert "supervised_sha256" in rows.manifest
    # the heldout split never shares a conversation with the training subset
    split = cfg | {"replay": {"cache_dir": cache, "tokens": 800, "validation_tokens": 96}}
    train = build_dataloader(split, TOK, -100, 0, 1, 10)
    held = cached_eval({"data": split, "eval": {"tokens": None}}, None, TOK, -100, 0, 1)

    def conversations(tokens):
        flat = np.asarray(tokens).reshape(-1)
        return {tuple(c.tolist()) for c in np.split(flat, np.flatnonzero(flat == EOS) + 1)[:-1]}

    assert conversations(held.tokens) and not conversations(held.tokens) & conversations(train.rows)
    assert any((b["labels"] != -100).any() for b in held)
    try:
        loader(source=spec | {"whole_conversations": True})
    except ValueError as e:
        assert "whole_conversations" in str(e)
    else:
        raise AssertionError("whole_conversations has no token stream to cache")
    print("ok  conversation replay + eval: cached supervision mask, mesh-invariant labels, "
          "document shuffle, heldout split")


def test_tokenize_shuffle(root: str) -> None:
    """tokenize_shards --shuffle: the same docs, in an order unrelated to the source's."""
    from torchure.dataloader import tokenize_shards

    os.makedirs(f"{root}/sorted")
    docs = [f"d{i} " + " ".join(["x"] * (i % 7)) for i in range(3000)]
    for f in range(3):
        write_jsonl(f"{root}/sorted/{f}.jsonl", docs[f * 1000:(f + 1) * 1000])
    tok_path = f"{root}/tokenizer.json"
    TOK.save(tok_path)

    def build(name: str, *extra: str) -> tuple[list[list[int]], dict]:
        out = f"{root}/{name}"
        tokenize_shards.main(["--source", f"{root}/sorted", "--tokenizer", tok_path,
                              "--eos-token", "<|endoftext|>", "--out", out,
                              "--shard-tokens", "2000", "--threads", "2", *extra])
        with open(f"{out}/index.json") as f:
            index = json.load(f)
        assert not [n for n in os.listdir(out) if n.endswith(".tmp")], "buckets are removed"
        result = []
        for file in index["files"]:
            flat = np.fromfile(f"{out}/{file['path']}", dtype=index["dtype"])
            assert len(flat) == file["num_tokens"] and flat[-1] == EOS, "docs never straddle files"
            result += [d.tolist() for d in np.split(flat, np.flatnonzero(flat == EOS) + 1)[:-1]]
        return result, index

    plain, index = build("plain")
    assert [d[0] for d in plain] == [TOK.token_to_id(f"d{i}") for i in range(3000)]
    assert "shuffled" not in index and index["num_docs"] == 3000
    mixed, index = build("mixed", "--shuffle", "--shuffle-seed", "5", "--shuffle-buckets", "7")
    assert index["shuffled"] == {"seed": 5, "buckets": 7} and index["num_docs"] == 3000
    assert len(index["files"]) > 3
    assert sorted(mixed) == sorted(plain) and mixed != plain, "the same docs, another order"
    # where each source doc landed: no trace of the source order, nor of the buckets
    first = TOK.token_to_id("d0")
    landed = np.argsort([d[0] - first for d in mixed])
    r = np.corrcoef(np.arange(3000), landed)[0, 1]
    assert abs(r) < 0.08, f"output position still follows source position (r={r:.3f})"
    near = np.abs(np.diff([d[0] - first for d in mixed])) < 30
    assert near.mean() < 0.05, "neighbors in the output were neighbors in the source"
    again, _ = build("again", "--shuffle", "--shuffle-seed", "5", "--shuffle-buckets", "7")
    other, _ = build("other", "--shuffle", "--shuffle-seed", "6", "--shuffle-buckets", "7")
    assert again == mixed and other != mixed
    one, _ = build("one", "--shuffle")  # default bucket count: 1 for a small source
    assert sorted(one) == sorted(plain)
    # the loader reads it like any token-shard source
    loader = MixtureLoader(loader_cfg(source=f"{root}/mixed", seq_len=8, tokenizer=tok_path,
                                      block_mb=0.001), 0, 1, 10, tokenizer=TOK, pin_memory=False)
    assert next(loader)["input_ids"].shape == (2, 8)
    loader.close()
    print("ok  tokenize_shards --shuffle: every doc once, order unrelated to the source, seeded")


def test_mix_resume(root: str) -> None:
    mix = f"{root}/mix.py"
    with open(mix, "w") as f:
        f.write(f"SOURCES = {{'web': {f'{root}/jsonl'!r}, 'pq': {f'{root}/parquet'!r}}}\n\n"
                "def weights(step, total_steps):\n"
                "    return {'web': 0.75, 'pq': 0.25} if step < 5 else {'web': 0.25, 'pq': 0.75}\n")
    cfg = loader_cfg(mix=mix)
    ref_loader = MixtureLoader(cfg, 1, 2, 20, tokenizer=TOK, pin_memory=False)
    ref = run(ref_loader, 120)
    ref_loader.close()
    for cut in (1, 2, 37, 101):
        a = MixtureLoader(cfg, 1, 2, 20, tokenizer=TOK, pin_memory=False)
        head = run(a, cut)
        state = a.state_dict()
        a.close()
        b = MixtureLoader(cfg, 1, 2, 20, tokenizer=TOK, pin_memory=False)
        b.load_state_dict(state)
        tail = run(b, 120 - cut)
        b.close()
        for i, (x, y) in enumerate(zip(head + tail, ref, strict=True)):
            assert torch.equal(x["input_ids"], y["input_ids"]), f"cut {cut}: batch {i}"
    # the parquet source wrapped epochs within those 120 micro batches
    print("ok  mix: raw jsonl + parquet sources resume to identical batches")


def test_workers(root: str) -> None:
    """worker processes yield exactly the thread path's batches, across a resume too."""
    spec = {"path": f"{root}/coco", "text_field": "caption", "image_field": "image"}
    vision = Vision(image_size=16, num_image_tokens=4)
    for cfg, kw in ((loader_cfg(source=f"{root}/jsonl"), {}),
                    (loader_cfg(source=f"{root}/jsonl", shuffle_buffer_rows=23), {}),
                    (loader_cfg(source=spec, seq_len=12, global_batch_size=4,
                                micro_batch_size=2, shuffle_buffer_rows=7), {"vision": vision})):
        threads = MixtureLoader(cfg, 0, 2, 10, tokenizer=TOK, pin_memory=False, **kw)
        ref = run(threads, 30)
        threads.close()
        procs = MixtureLoader(cfg | {"workers": 2}, 0, 2, 10, tokenizer=TOK, pin_memory=False, **kw)
        head = run(procs, 11)
        state = procs.state_dict()
        workers = list(procs.workers._processes.values())
        procs.close()
        # killed; is_alive() can lag while the executor's own thread reaps them
        deadline = time.monotonic() + 10
        while any(p.is_alive() for p in workers) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(p.is_alive() for p in workers), "close() must stop the workers"
        resumed = MixtureLoader(cfg | {"workers": 2}, 0, 2, 10, tokenizer=TOK, pin_memory=False,
                                **kw)
        resumed.load_state_dict(state)
        tail = run(resumed, 19)
        resumed.close()
        for i, (x, y) in enumerate(zip(head + tail, ref, strict=True)):
            assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x), i
    # the default (null): processes for conversations, threads for plain text
    chat = f"{root}/chat_workers.jsonl"
    with open(chat, "w") as f:
        for i in range(400):
            f.write(json.dumps({"messages": [{"role": "user", "content": f"d{i}"},
                                             {"role": "assistant", "content": f"d{i + 1} d{i + 2}"}]}) + "\n")
    cfg = loader_cfg(source={"path": chat, "messages_field": "messages", "whole_conversations": True})
    batches = []
    for workers, want in ((0, None), (None, CHAT_WORKERS)):
        loader = MixtureLoader(cfg | {"workers": workers}, 0, 2, 10, tokenizer=TOK, pin_memory=False)
        assert (loader.workers and loader.workers._max_workers) == want
        batches.append(run(loader, 20))
        loader.close()
    for x, y in zip(*batches, strict=True):
        assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    text = MixtureLoader(loader_cfg(source=f"{root}/jsonl", workers=None), 0, 2, 10,
                         tokenizer=TOK, pin_memory=False)
    assert text.workers is None
    text.close()
    print("ok  workers: process workers match threads batch for batch, through a resume; "
          "on by default for conversations")


def test_ranks_disjoint(root: str, buffer_rows: int = 0) -> None:
    """one epoch over 4 ranks sees every doc start (f, d) once, from rows."""
    cfg = loader_cfg(source=f"{root}/parquet", seq_len=8, window_blocks=3,
                     shuffle_buffer_rows=buffer_rows)
    seen = []
    for rank in range(4):
        loader = MixtureLoader(cfg, rank, 4, 10, tokenizer=TOK, pin_memory=False)
        stream = loader.streams["data"]
        while stream.epoch == 0:
            seen.append(tuple(stream.take()["input_ids"].tolist()))
        loader.close()
    src = open_source(f"{root}/parquet", rows_cfg(8), 16, 4)
    want = [tuple(r) for b in src.blocks for r in src.fetch(b)["input_ids"].tolist()]
    assert sorted(seen) == sorted(want), "an epoch over 4 ranks must cover each row once"
    print("ok  ranks: 4 ranks split a raw source's rows exactly once per epoch")


def test_empty_windows(root: str) -> None:
    """seq_len longer than most blocks' text: empty windows are skipped, not fatal."""
    cfg = loader_cfg(source=f"{root}/jsonl", seq_len=600, window_blocks=1,
                     global_batch_size=2, micro_batch_size=2)
    loader = MixtureLoader(cfg, 0, 1, 10, tokenizer=TOK, pin_memory=False)
    batches = run(loader, 20)
    loader.close()
    assert all(b["input_ids"].shape == (2, 600) for b in batches)
    rolling = MixtureLoader(cfg | {"shuffle_buffer_rows": 9}, 0, 1, 10, tokenizer=TOK)
    stream = rolling.streams["data"]
    source = rolling.sources["data"]
    expected = sorted(tuple(row) for block in source.blocks
                      for row in source.fetch(block)["input_ids"].tolist())
    for epoch in range(2):
        actual = [tuple(stream.take()["input_ids"].tolist()) for _ in expected]
        assert sorted(actual) == expected
        assert stream.epoch == epoch + 1
    rolling.close()
    print("ok  empty windows: skipped")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """
    a range-capable static server. /hub/<path> mimics the hub: a 302 to
    /<path>?sig=<n>, and a signature serves 3 requests before it 403s
    (expired), so the reader must resolve the redirect again.
    """
    sig = 0
    uses: dict = {}
    redirects = 0
    lock = threading.Lock()
    # the hub's api, for test_manifest_cache: every request path, and the
    # files each revision of the fake repo org/name leaves out
    seen: list = []
    hidden: dict = {}

    def log_message(self, *args):
        pass

    def hub_tree(self) -> None:
        """/api/datasets/org/name/tree/<rev>/<subdir>?recursive=true&page=<n>, 2 files a page."""
        path, _, query = self.path.partition("?")
        rev, *sub = path.split("/")[6:]
        base = os.path.join(self.directory, *sub)
        files = sorted(
            os.path.relpath(os.path.join(d, name), self.directory)
            for d, _, names in os.walk(base) for name in names
        )
        files = [f for f in files if f not in RangeHandler.hidden.get(rev, ())]
        page = int(query.rpartition("page=")[2]) if "page=" in query else 0
        body = json.dumps([
            {"type": "file", "path": f, "size": os.path.getsize(os.path.join(self.directory, f))}
            for f in files[2 * page:2 * page + 2]
        ]).encode()
        self.send_response(200)
        if 2 * page + 2 < len(files):
            host = self.headers["Host"]
            self.send_header("Link", f'<http://{host}{path}?recursive=true&page={page + 1}>; '
                                     'rel="next"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        cls = RangeHandler
        with cls.lock:
            cls.seen.append(self.path)
        if self.path.startswith("/api/datasets/"):
            return self.hub_tree()
        if self.path.startswith("/datasets/org/name/resolve/"):
            # /datasets/org/name/resolve/<rev>/<path>: the same files at every revision
            self.path = "/" + self.path.split("/", 6)[6]
        if self.path.startswith("/hub/"):
            with cls.lock:
                cls.sig += 1
                cls.redirects += 1
                sig = cls.sig
            self.send_response(302)
            self.send_header("Location", f"/{self.path[5:]}?sig={sig}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if "?sig=" in self.path:
            self.path, sig = self.path.split("?sig=")
            with cls.lock:
                cls.uses[sig] = cls.uses.get(sig, 0) + 1
                expired = cls.uses[sig] > 3
            if expired:
                self.send_error(403)
                return
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        with open(path, "rb") as f:
            data = f.read()
        rng = self.headers.get("Range")
        if rng:
            lo, hi = rng.removeprefix("bytes=").split("-")
            lo, hi = int(lo), min(int(hi) if hi else len(data) - 1, len(data) - 1)
            body = data[lo:hi + 1]
            self.send_response(206)
            self.send_header("content-range", f"bytes {lo}-{hi}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_http(root: str) -> None:
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(RangeHandler, directory=root)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        for rel, block_mb in (("jsonl/0.jsonl", BLOCK_MB), ("parquet/part1.parquet", 16),
                              ("zst/a.jsonl.zst", 16)):
            local = open_source(f"{root}/{rel}", rows_cfg(), block_mb, 1)
            remote = open_source(f"{base}/{rel}", rows_cfg(), block_mb, 1)
            assert local.blocks == remote.blocks
            for b in local.blocks:
                assert np.array_equal(local.fetch(b)["input_ids"], remote.fetch(b)["input_ids"])
        # through redirects whose targets expire: same bytes, re-resolved
        local = open_source(f"{root}/jsonl/0.jsonl", rows_cfg(), BLOCK_MB, 1)
        hub = open_source(f"{base}/hub/jsonl/0.jsonl", rows_cfg(), BLOCK_MB, 1)
        for b in local.blocks:
            assert np.array_equal(local.fetch(b)["input_ids"], hub.fetch(b)["input_ids"])
        assert RangeHandler.redirects >= len(local.blocks) // 3, RangeHandler.redirects
        assert RangeHandler.redirects < len(local.blocks), "redirects must be cached"
        try:
            open_source(f"{base}/jsonl", rows_cfg(), 16, 1)
        except AssertionError as e:
            assert "can't list files" in str(e)
        else:
            raise AssertionError("a plain-http directory must be rejected")
    finally:
        server.shutdown()
    print("ok  http: jsonl / parquet / zst over range requests match local reads, "
          "through cached redirects that expire")


def test_manifest_cache(root: str) -> None:
    """N ranks starting at once fetch a hub source's listing and footers once between them."""
    import torchure.dataloader.shards as shards

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(RangeHandler, directory=root)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    rev, moved = "a" * 40, "b" * 40
    RangeHandler.hidden = {moved: {"parquet/part2.parquet"}}
    local = open_source(f"{root}/parquet", rows_cfg(), 16, 1, cache_dir="off")

    def start(location: str, cache_dir: str, ranks: int = 4) -> tuple[list, list[str]]:
        """open the source on `ranks` threads at once; the sources and the requests made."""
        RangeHandler.seen = []
        gate = threading.Barrier(ranks)

        def one(_):
            gate.wait()
            return open_source(location, rows_cfg(), 16, 1, cache_dir=cache_dir)

        with ThreadPoolExecutor(ranks) as pool:
            return list(pool.map(one, range(ranks))), list(RangeHandler.seen)

    def count(seen: list[str]) -> tuple[int, int]:
        return (sum(p.startswith("/api/") for p in seen),
                sum(p.endswith(".parquet") for p in seen))

    with tempfile.TemporaryDirectory() as cache, patch.object(shards, "HUB", base):
        hub = f"hf://datasets/org/name@{rev}/parquet"
        srcs, seen = start(hub, "off")
        # 3 files, 2 a page: 2 listing requests and 3 footers per rank
        assert count(seen) == (8, 12), count(seen)
        srcs, seen = start(hub, cache)
        assert count(seen) == (2, 3), f"4 ranks must share one fetch, made {count(seen)}"
        for src in srcs:
            assert src.files == local.files and src.blocks == local.blocks
            assert source_manifest(src)["fingerprint"] == source_manifest(srcs[0])["fingerprint"]
        block = local.blocks[5]
        assert np.array_equal(srcs[2].fetch(block)["input_ids"], local.fetch(block)["input_ids"])
        srcs, seen = start(hub, cache)
        assert count(seen) == (0, 0), f"a restart must read the cache, made {count(seen)}"
        assert srcs[0].blocks == local.blocks
        assert not [f for f in os.listdir(cache) if not f.endswith((".bin", ".lock"))], (
            "temp files must be renamed away")

        # a branch is resolved to a commit before anything is opened: when it
        # moves, the key moves with it
        from types import SimpleNamespace
        branch = "hf://datasets/org/name/parquet"
        with patch("huggingface_hub.HfApi.dataset_info", return_value=SimpleNamespace(sha=rev)):
            srcs, seen = start(branch, cache)
            assert count(seen) == (0, 0) and srcs[0].blocks == local.blocks
        with patch("huggingface_hub.HfApi.dataset_info", return_value=SimpleNamespace(sha=moved)):
            srcs, seen = start(branch, cache)
            assert count(seen) == (1, 2), count(seen)
            assert srcs[0].files == local.files[:2], "the moved branch has one file fewer"
            assert len(srcs[0].blocks) < len(local.blocks)

        # a token-shard index is cached too; an unpinned plain url never is
        os.makedirs(f"{root}/shards")
        np.arange(640, dtype=np.uint32).tofile(f"{root}/shards/000000.bin")
        write_index(f"{root}/shards", dtype="uint32", tokenizer="test/tokenizer", eos_id=EOS,
                    files=[{"path": "000000.bin", "num_tokens": 640}])
        tokens = f"hf://datasets/org/name@{rev}/shards"
        srcs, seen = start(tokens, cache)
        assert sum(p.endswith("index.json") for p in seen) == 1, seen
        srcs, seen = start(tokens, cache)
        assert not seen and srcs[0].num_rows == 20, seen
        srcs, seen = start(f"{base}/parquet/part1.parquet", cache, ranks=2)
        assert sum(p.endswith(".parquet") for p in seen) == 4, "plain http: size + footer per rank"

        # local files: keyed by size and mtime, so an edit is seen
        entries = len(os.listdir(cache))
        first = open_source(f"{root}/parquet", rows_cfg(), 16, 1, cache_dir=cache)
        assert first.blocks == local.blocks and len(os.listdir(cache)) == entries + 2
        with patch.object(shards.Reader, "read", side_effect=AssertionError("footer was cached")):
            again = open_source(f"{root}/parquet", rows_cfg(), 16, 1, cache_dir=cache)
        assert again.blocks == local.blocks and len(os.listdir(cache)) == entries + 2
        texts = all_texts(local)
        table = pq.read_table(f"{root}/parquet/part0.parquet")
        pq.write_table(table, f"{root}/parquet/part0.parquet", row_group_size=5)
        edited = open_source(f"{root}/parquet", rows_cfg(), 16, 1, cache_dir=cache)
        assert len(edited.blocks) > len(local.blocks), "a rewritten file must not hit the cache"
        assert all_texts(edited) == texts
        pq.write_table(table, f"{root}/parquet/part0.parquet", row_group_size=7)
    server.shutdown()
    print("ok  manifest cache: 4 ranks share one listing + footer fetch, restarts fetch none, "
          "moved revisions and edited local files miss")


def main() -> None:
    # shared startup metadata (manifest.py) goes to a scratch dir, not ~/.cache
    scratch = tempfile.TemporaryDirectory()
    os.environ["TORCHURE_METADATA_CACHE"] = scratch.name
    with tempfile.TemporaryDirectory() as root:
        docs = make_text_dir(root)
        test_jsonl_blocks(root, docs)
        test_compressed(root, docs)
        test_parquet(root, docs)
        test_pack(root)
        test_conversations(root)
        test_chat_templates(root)
        test_captions(root)
        test_replay(root)
        test_balanced_replay(root)
        test_validation(root)
        test_chat_replay(root)
        test_tokenize_shuffle(root)
        test_mix_resume(root)
        test_workers(root)
        test_ranks_disjoint(root)
        test_ranks_disjoint(root, buffer_rows=10000)
        test_empty_windows(root)
        test_http(root)
        test_manifest_cache(root)
    scratch.cleanup()
    print("all data source tests passed")


if __name__ == "__main__":
    main()
