"""Fixed text subsets: cache a token prefix once, then shuffle global rows."""

import fcntl
import gzip
import hashlib
import io
import json
import os
import tempfile
from compression import zstd
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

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
        # Keep at most one compressed shard, not all its decoded documents.
        with opener(io.BytesIO(source.reader.read(path)), "rb") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)[source.field]
    else:
        yield from source.records(block)[source.field]


def _chunks(source, seed, split):
    texts, chars = [], 0
    if split:
        salt = str(split["seed"]).encode() + b":"
    for i in _permutation(len(source.blocks), seed):
        for text in _documents(source, source.blocks[i]):
            if split:
                # Membership must not depend on budgets, order, or block boundaries.
                digest = hashlib.sha256(salt + text.encode()).digest()
                heldout = int.from_bytes(digest[:8], "little") % split["modulus"] == 0
                if heldout != split["heldout"]:
                    continue
            texts.append(text)
            chars += len(text)
            if chars >= 1 << 20 or len(texts) >= 4096:
                yield source.tokenize(texts)
                texts, chars = [], 0
    if texts:
        yield source.tokenize(texts)


def _build(path, source, seed, budget, split):
    if not isinstance(source, RawSource):
        raise TypeError("data.replay needs raw text, not token shards")
    written = 0
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        for chunk in _chunks(source, seed, split):
            part = chunk[:budget - written]
            part.astype("<u4", copy=False).tofile(tmp)
            written += len(part)
            if written == budget:
                break
        if written < budget:
            raise ValueError(f"requested {budget} tokens, source yielded {written} for split {split}")
        tmp.close()
        # Existing mappings keep their old inode when a larger sweep replaces it.
        os.replace(tmp.name, path)


def _cache(cfg, rows, tokenizer_hash, *, heldout=False):
    opts = cfg["replay"]
    budget = opts["tokens"]
    seed = opts.get("subset_seed", cfg["seed"])
    spec = parse_spec(cfg["source"])
    if cfg.get("mix") or spec.image_field or spec.messages_field:
        raise ValueError("data.replay requires one plain text source")
    location = pin_location(spec.path)
    remote = location.startswith(("hf://", "http://", "https://"))
    spec = replace(spec, path=location if remote else os.path.abspath(location), window_blocks=None)
    identity = {
        "version": 1, "source": spec_identity(spec), "subset_seed": seed,
        "tokenizer": tokenizer_hash, "eos_id": rows.eos_id, "block_mb": cfg["block_mb"],
    }
    split = None
    if opts.get("validation_tokens"):
        split = {"seed": opts.get("split_seed", 2026), "heldout": heldout, "modulus": 10}
        identity["split"] = split
        if heldout:
            budget = opts["validation_tokens"]
            seed = identity["subset_seed"] = split["seed"]

    def open_text():
        return open_source(asdict(spec), rows, cfg["block_mb"], min_blocks=0)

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
            _build(path, source or open_text(), seed, budget, split)
        tokens = np.memmap(path, dtype="<u4", mode="r", shape=(budget,))
    manifest = {
        **identity, "cache_key": key, "tokens": budget,
        "tokens_sha256": hashlib.sha256(tokens).hexdigest(),
    }
    return tokens, manifest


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

    def __init__(self, tokens, manifest, cfg, ignore_id, rank, dp):
        self.tokens = tokens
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
            if len(part) < self.size:
                labels = ids.clone()
                labels.view(-1)[len(part):] = self.ignore_id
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
        cfg = cfg | {"source": spec, "mix": None, "replay": replay}
    rows = RowConfig(cfg["seq_len"], tokenizer, tokenizer.token_to_id(cfg["eos_token"]))
    fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
    tokens, manifest = _cache(cfg, rows, fingerprint, heldout=heldout)
    return EvalRows(tokens[:budget], manifest, cfg, ignore_id, rank, dp)


class ReplayLoader:
    names = ("data",)
    keys = ("input_ids",)
    mix_text = None

    def __init__(self, cfg, tokenizer, dp_rank, dp_size):
        self.eos_id = tokenizer.token_to_id(cfg["eos_token"])
        if self.eos_id is None:
            raise ValueError("data.eos_token is not in the tokenizer vocabulary")
        self.tokenizer_fingerprint = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
        rows = RowConfig(cfg["seq_len"], tokenizer, self.eos_id)
        tokens, manifest = _cache(cfg, rows, self.tokenizer_fingerprint)
        n = len(tokens) // rows.seq_len
        self.rows = tokens[:n * rows.seq_len].reshape(n, rows.seq_len)
        self.manifests = {"data": manifest}
        self.global_batch = cfg["global_batch_size"]
        self.micro = cfg["micro_batch_size"]
        self.width = dp_size * self.micro
        self.offset = dp_rank * self.micro
        assert n and self.global_batch % self.width == 0
        self.seed = cfg["replay"].get("shuffle_seed", cfg["seed"])
        self.identity = _digest((manifest, rows.seq_len, self.global_batch, self.seed))
        self.pin_memory = torch.cuda.is_available()
        self.cursor = 0
        self._epoch = None

    def __iter__(self):
        return self

    def __next__(self):
        # Each microstep consumes one global stripe, even across epoch boundaries.
        batch = torch.empty((self.micro, self.rows.shape[1]), dtype=torch.long,
                            pin_memory=self.pin_memory)
        out = batch.numpy()
        i = 0
        while i < self.micro:
            epoch, start = divmod(self.cursor + self.offset + i, len(self.rows))
            if epoch != self._epoch:
                self._order = np.random.default_rng([self.seed, epoch]).permutation(len(self.rows))
                self._epoch = epoch
            count = min(self.micro - i, len(self.rows) - start)
            out[i:i + count] = self.rows[self._order[start:start + count]]
            i += count
        self.cursor += self.width
        return {"input_ids": batch, "labels": batch}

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
