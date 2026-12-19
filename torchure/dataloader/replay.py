"""
Fixed text subsets: cache a token prefix once, then shuffle global rows.

A conversation source (`messages_field`) caches a second file next to its
tokens: one byte per token, 1 where the token is supervised (an assistant
turn). Rows are cut from the one token stream, so a conversation can
continue on the next row, as in the streaming loader's default packing;
`whole_conversations` (padded best-fit rows) has no such stream and is
refused.
"""

import contextlib
import fcntl
import gzip
import hashlib
import heapq
import io
import itertools
import json
import os
import tempfile
try:
    from compression import zstd  # stdlib from python 3.14
except ImportError:
    from backports import zstd  # same api, pypi backports.zstd
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from torchure.dataloader.chat import ChatRows
from torchure.dataloader.sources import (
    CompressedJsonlSource,
    RawSource,
    RowConfig,
    open_source,
    parse_spec,
    pin_location,
    spec_identity,
)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _permutation(n, seed):
    """Lazy Fisher-Yates: drawing k ranges from a huge corpus costs O(k)."""
    rng = np.random.default_rng(seed)
    swaps = {}
    for i in range(n):
        j = int(rng.integers(i, n))
        chosen = swaps.get(j, j)
        swaps[j] = swaps.pop(i, i)
        yield chosen


def _documents(source, block):
    if isinstance(source, CompressedJsonlSource):
        path = source.files[block.file]
        opener = zstd.open if path.endswith(".zst") else gzip.open
        # Stream decoded lines; only balanced sampling collects a block's texts.
        with opener(io.BytesIO(source.reader.read(path)), "rb") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)[source.field]
    else:
        yield from source.records(block)[source.field]


def _eligible(source, index, split):
    docs = _documents(source, source.blocks[index])
    if not split:
        yield from docs
        return
    salt = str(split["seed"]).encode() + b":"
    for text in docs:
        # Membership must not depend on budgets, order, or block boundaries.
        key = text.encode() if isinstance(text, str) else json.dumps(
            text, sort_keys=True, ensure_ascii=False).encode()
        digest = hashlib.sha256(salt + key).digest()
        heldout = int.from_bytes(digest[:8], "little") % split["modulus"] == 0
        if heldout == split["heldout"]:
            yield text


def _batches(documents):
    texts, chars = [], 0
    for text in documents:
        texts.append(text)
        chars += len(text if isinstance(text, str) else str(text))
        if chars >= 1 << 20 or len(texts) >= 4096:
            yield texts
            texts, chars = [], 0
    if texts:
        yield texts


def _encode(source, docs):
    """Per document: (tokens ending in eos, supervised mask or None when every token is)."""
    if source.spec.messages_field:
        ids, keeps = source.formatter.encode(docs)
        return [(tokens.astype(source.dtype), keep) for tokens, keep in zip(ids, keeps, strict=True)]
    return [(np.asarray([*enc.ids, source.eos_id], dtype=source.dtype), None)
            for enc in source.rows.tokenizer.encode_batch(docs)]


def _encode_flat(source, docs):
    if not source.spec.messages_field:
        return source.tokenize(docs), None
    parts = _encode(source, docs)
    if not parts:  # every conversation of the batch was invalid and skipped
        return np.empty(0, dtype=source.dtype), np.empty(0, dtype=bool)
    return np.concatenate([t for t, _ in parts]), np.concatenate([k for _, k in parts])


def _balanced_block(source, index, seed, split, quota):
    # Materialize one block at a time (not all N decompressed shards). Only
    # the selected token prefixes survive until the merge.
    docs = list(_eligible(source, index, split))
    np.random.default_rng([seed, index]).shuffle(docs)
    selected = []
    total = 0
    for texts in _batches(docs):
        for tokens, keep in _encode(source, texts):
            selected.append((total, tokens, keep))
            total += len(tokens)
            if total >= quota:
                return selected
    raise ValueError(f"replay block {index} yielded {total} eligible tokens, needs {quota}; "
                     "increase block size or block count, or lower the token budget")


def _chunks(source, seed, split, budget, blocks):
    order = _permutation(len(source.blocks), seed)
    if blocks is None:
        docs = (text for i in order for text in _eligible(source, i, split))
        for texts in _batches(docs):
            yield _encode_flat(source, texts)
        return
    if blocks > len(source.blocks):
        raise ValueError(f"requested {blocks} replay blocks, source has {len(source.blocks)}")
    # Always take the next whole document from the least-represented block.
    # Neither its order nor tie-breaking depends on the requested token budget.
    quota = -(-budget // blocks)
    parts = [_balanced_block(source, i, seed, split, quota)
             for i in itertools.islice(order, blocks)]
    for _, tokens, keep in heapq.merge(*parts, key=lambda item: item[0]):
        yield tokens, keep


def _mask_path(path):
    return path.with_suffix(".mask")


def _build(path, source, seed, budget, split, blocks):
    if not isinstance(source, RawSource):
        raise TypeError("data.replay needs raw text, not token shards")
    written = 0
    with contextlib.ExitStack() as stack:
        tmp = stack.enter_context(
            tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False))
        masks = stack.enter_context(
            tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False)
        ) if source.spec.messages_field else None
        for chunk, keep in _chunks(source, seed, split, budget, blocks):
            part = chunk[:budget - written]
            part.astype("<u4", copy=False).tofile(tmp)
            if masks is not None:
                keep[:len(part)].astype("u1").tofile(masks)
            written += len(part)
            if written == budget:
                break
        if written < budget:
            raise ValueError(f"requested {budget} tokens, source yielded {written} for split {split}")
        tmp.close()
        if masks is not None:
            # First: the token file is what marks the pair complete.
            masks.close()
            os.replace(masks.name, _mask_path(path))
        # Existing mappings keep their old inode when a larger sweep replaces it.
        os.replace(tmp.name, path)


def _cache(cfg, rows, tokenizer_hash, *, heldout=False):
    opts = cfg["replay"]
    budget = opts["tokens"]
    seed = opts.get("subset_seed", cfg["seed"])
    spec = parse_spec(cfg["source"])
    if cfg.get("mix") or spec.image_field:
        raise ValueError("data.replay requires one text or conversation source")
    chat = bool(spec.messages_field)
    if spec.whole_conversations:
        raise ValueError(
            "a fixed token subset cuts rows from one token stream, so it cannot keep "
            "whole_conversations; drop the option or use the streaming loader")
    location = pin_location(spec.path)
    remote = location.startswith(("hf://", "http://", "https://"))
    spec = replace(spec, path=location if remote else os.path.abspath(location), window_blocks=None)
    identity = {
        "version": 1, "source": spec_identity(spec), "subset_seed": seed,
        "tokenizer": tokenizer_hash, "eos_id": rows.eos_id, "block_mb": cfg["block_mb"],
    }
    if chat:
        # Rendering depends on the template and the pad token's text.
        identity["chat"] = ChatRows(rows, spec, np.uint32, cfg.get("tokenizer")).fingerprint()
        identity["pad_id"] = rows.pad_id
    split = None
    blocks = opts.get("validation_blocks" if heldout else "sample_blocks")
    if blocks is not None:
        identity["sample_blocks"] = blocks
    if opts.get("validation_tokens"):
        split = {"seed": opts.get("split_seed", 2026), "heldout": heldout, "modulus": 10}
        identity["split"] = split
        if heldout:
            budget = opts["validation_tokens"]
            seed = identity["subset_seed"] = split["seed"]

    def open_text():
        return open_source(asdict(spec), rows, cfg["block_mb"], min_blocks=0,
                           tokenizer_name=cfg.get("tokenizer") if chat else None)

    # Pinned Hub hits need no network. Plain HTTP URLs must be immutable.
    source = None
    if not remote:
        source = open_text()
        files = []
        for name in source.files:
            stat = os.stat(source.reader.local_path(name))
            files.append((name, stat.st_size, stat.st_mtime_ns))
        identity["files_sha256"] = _digest(files)
    key = _digest(identity)
    root = Path(opts.get("cache_dir", "~/.cache/torchure/replay")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.bin"
    with (root / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists() or path.stat().st_size < 4 * budget:
            _build(path, source or open_text(), seed, budget, split, blocks)
        tokens = np.memmap(path, dtype="<u4", mode="r", shape=(budget,))
        mask = np.memmap(_mask_path(path), dtype="u1", mode="r", shape=(budget,)) if chat else None
    manifest = {
        **identity, "cache_key": key, "tokens": budget,
        "tokens_sha256": hashlib.sha256(tokens).hexdigest(),
    }
    if chat:
        manifest["supervised_sha256"] = hashlib.sha256(mask).hexdigest()
    return tokens, manifest, mask


def _rows(cfg, tokenizer, ignore_id=-100):
    pad = cfg.get("pad_token")
    return RowConfig(cfg["seq_len"], tokenizer, tokenizer.token_to_id(cfg["eos_token"]),
                     tokenizer.token_to_id(pad) if pad else None, ignore_id)


def eval_sources(config):
    """None denotes the internal holdout, never a fallback to training data."""
    ev = config["eval"]
    sources = dict(ev["sources"])
    if ev["source"] is not None:
        sources["default"] = ev["source"]
    if (config["data"].get("replay") or {}).get("validation_tokens"):
        sources["heldout"] = None
    return sources


class EvalRows:
    """Finite global token prefix. Keep ranks in lockstep with unscored padding."""

    def __init__(self, tokens, manifest, cfg, ignore_id, rank, dp, mask=None):
        self.tokens = tokens
        # conversations: 1 where a token is supervised; None scores every token
        self.mask = mask
        self.manifest = {**manifest, "eval_tokens": len(tokens)}
        self.shape = (cfg["micro_batch_size"], cfg["seq_len"])
        self.size = self.shape[0] * self.shape[1]
        self.width = self.size * dp
        self.offset = self.size * rank
        self.ignore_id = ignore_id

    def __len__(self):
        return -(-len(self.tokens) // self.width)

    def __iter__(self):
        for i in range(len(self)):
            start = i * self.width + self.offset
            part = self.tokens[start:start + self.size]
            ids = torch.full(self.shape, self.manifest["eos_id"], dtype=torch.long)
            ids.numpy().reshape(-1)[:len(part)] = part
            labels = ids
            if len(part) < self.size or self.mask is not None:
                labels = ids.clone()
                labels.view(-1)[len(part):] = self.ignore_id
            if self.mask is not None:
                keep = torch.from_numpy(np.array(self.mask[start:start + len(part)], dtype=bool))
                labels.view(-1)[:len(part)][~keep] = self.ignore_id
            yield {"input_ids": ids, "labels": labels}


def cached_eval(config, source, tokenizer, ignore_id, rank, dp, *, pinned_source=None):
    """Return None for legacy external eval.batches, otherwise a reusable mmap view."""
    cfg, ev = config["data"], config["eval"]
    opts = cfg.get("replay") or {}
    budget = ev["tokens"]
    heldout = source is None
    if heldout:
        cfg = cfg | {"source": pinned_source or cfg["source"]}
        budget = min(budget or opts["validation_tokens"], opts["validation_tokens"])
    else:
        spec = {"path": source} if isinstance(source, str) else dict(source)
        budget = spec.pop("tokens", budget)
        if budget is None:
            return None
        replay = {"tokens": budget, "subset_seed": spec.pop("seed", ev["seed"])}
        if "cache_dir" in opts:
            replay["cache_dir"] = opts["cache_dir"]
        block_mb = spec.pop("block_mb", cfg["block_mb"])
        cfg = cfg | {"source": spec, "mix": None, "replay": replay, "block_mb": block_mb}
    rows = _rows(cfg, tokenizer, ignore_id)
    fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
    tokens, manifest, mask = _cache(cfg, rows, fingerprint, heldout=heldout)
    return EvalRows(tokens[:budget], manifest, cfg, ignore_id, rank, dp,
                    None if mask is None else mask[:budget])


class ReplayLoader:
    names = ("data",)
    keys = ("input_ids",)
    mix_text = None

    def __init__(self, cfg, tokenizer, dp_rank, dp_size, ignore_id=-100):
        self.eos_id = tokenizer.token_to_id(cfg["eos_token"])
        if self.eos_id is None:
            raise ValueError("data.eos_token is not in the tokenizer vocabulary")
        self.tokenizer_fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
        rows = _rows(cfg, tokenizer, ignore_id)
        tokens, manifest, mask = _cache(cfg, rows, self.tokenizer_fingerprint)
        n = len(tokens) // rows.seq_len
        self.rows = tokens[:n * rows.seq_len].reshape(n, rows.seq_len)
        # conversations: which tokens are supervised, row for row
        self.mask = None if mask is None else mask[:n * rows.seq_len].reshape(n, rows.seq_len)
        self.ignore_id = ignore_id
        if mask is not None:
            self.keys = ("input_ids", "labels")
        self.manifests = {"data": manifest}
        self.global_batch = cfg["global_batch_size"]
        self.micro = cfg["micro_batch_size"]
        self.width = dp_size * self.micro
        self.offset = dp_rank * self.micro
        assert n and self.global_batch % self.width == 0
        self.seed = cfg["replay"].get("shuffle_seed", cfg["seed"])
        self.shuffle_documents = cfg["replay"].get("shuffle_documents", False)
        identity = (manifest, rows.seq_len, self.global_batch, self.seed)
        if self.shuffle_documents:
            identity += ("documents",)
            # The clipped final document stays last, so it never joins a new
            # neighbor without EOS. Store offsets, not another copy of the pool.
            ends = np.flatnonzero(self.rows.reshape(-1) == self.eos_id) + 1
            self._lengths = np.diff(ends, prepend=0)
            self._starts = np.r_[0, ends]
        self.identity = _digest(identity)
        self.pin_memory = torch.cuda.is_available()
        self.cursor = 0
        self._epoch = None

    def __iter__(self):
        return self

    def _shuffle(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        if self.shuffle_documents:
            order = rng.permutation(len(self._lengths))
            self._offsets = np.cumsum(self._lengths[order])
            self._order = np.r_[order, len(order)]
        else:
            self._order = rng.permutation(len(self.rows))
        self._epoch = epoch

    def _copy_documents(self, dest, start, tokens):
        """Read a contiguous span of virtual packed rows across shuffled documents."""
        pos = start * self.rows.shape[1]
        doc = self._offsets.searchsorted(pos, side="right")
        written = 0
        while written < len(dest):
            offset = pos - (self._offsets[doc - 1] if doc else 0)
            end = self._offsets[doc] if doc < len(self._offsets) else len(tokens)
            count = min(end - pos, len(dest) - written)
            src = self._starts[self._order[doc]] + offset
            dest[written:written + count] = tokens[src:src + count]
            written += count
            pos += count
            doc += 1

    def __next__(self):
        # Each microstep consumes one global stripe, even across epoch boundaries.
        batch = torch.empty((self.micro, self.rows.shape[1]), dtype=torch.long,
                            pin_memory=self.pin_memory)
        out = batch.numpy()
        keep = None if self.mask is None else np.empty(out.shape, dtype=bool)
        i = 0
        while i < self.micro:
            epoch, start = divmod(self.cursor + self.offset + i, len(self.rows))
            if epoch != self._epoch:
                self._shuffle(epoch)
            count = min(self.micro - i, len(self.rows) - start)
            if self.shuffle_documents:
                self._copy_documents(out[i:i + count].reshape(-1), start, self.rows.reshape(-1))
                if keep is not None:
                    self._copy_documents(keep[i:i + count].reshape(-1), start,
                                         self.mask.reshape(-1))
            else:
                out[i:i + count] = self.rows[self._order[start:start + count]]
                if keep is not None:
                    keep[i:i + count] = self.mask[self._order[start:start + count]]
            i += count
        self.cursor += self.width
        if keep is None:
            return {"input_ids": batch, "labels": batch}
        labels = batch.clone()
        labels[torch.from_numpy(~keep)] = self.ignore_id
        return {"input_ids": batch, "labels": labels}

    def state_dict(self, *, prefetched=False):
        cursor = self.cursor - (self.width if prefetched else 0)
        return {"identity": self.identity, "seed": self.seed, "cursor": cursor}

    def load_state_dict(self, state):
        if state["identity"] != self.identity:
            raise ValueError("replay data, tokenizer, sequence length or global batch changed")
        self.seed = state["seed"]
        self.cursor = state["cursor"]
        self._epoch = None

    def reseed(self, seed, step=0):
        self.seed = seed
        self.cursor = 0
        self._epoch = None

    def epochs(self):
        return {"data": self.cursor / len(self.rows)}

    def close(self):
        self.rows = None
