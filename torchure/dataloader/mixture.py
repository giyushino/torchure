"""
the dataloader: a weighted mixture of sources, scheduled by a python script.
a single dataset (`data.source`) is the special case: a mix of one at
weight 1.

sources (sources.py) are raw jsonl / parquet tokenized on the fly, or
pre-tokenized token shards. each is a local path, an http(s) url or
hf://datasets/<org>/<name>[/<subdir>]. the mix script (config `data.mix`)
is plain python:

    SOURCES = {
        "web": "hf://datasets/OptimalScale/ClimbMix",
        "edu": {"path": "hf://datasets/HuggingFaceFW/fineweb-edu", "files": "sample/10BT/*"},
        "code": "/nvme/stack-qwen3",   # token shards (tokenize_shards.py)
    }

    def weights(step: int, total_steps: int) -> dict[str, float]:
        return {"web": 0.8, "code": 0.2} if step < 0.9 * total_steps else {"web": 0.5, "code": 0.5}

weights are relative (normalized here); a source left out gets 0. weights()
is called once per optimizer step and must be a pure function of its
arguments: every rank calls it independently and a resume calls it again,
so anything else (randomness, wall clock, files) desyncs the ranks.

per step:
  1. each source gets weights(step) * global_batch_size rows, rounded
     (largest remainder) so the counts sum to exactly global_batch_size.
     the rounding error carries over to the next step as a per-source
     credit, so a source at weight 0.001 still gets its share over time
     instead of rounding to 0 every step.
  2. the global batch's source labels are shuffled with rng(seed, step), and
     rank r's micro batch m reads positions [(m*dp + r)*b, +b). every rank
     computes the whole (cheap) plan, so the ranks need no communication.
  3. each rank reads each source from its own stream (SourceStream): the
     source's blocks are permuted per epoch and dealt round-robin to the dp
     ranks (disjoint, so each rank downloads 1/dp of the data), and rows are
     shuffled within windows of `window_blocks` blocks. the next window
     downloads in the background while the current one is consumed.

by default resume refetches just the current window. optional rolling
shuffle also checkpoints (block, row) references, not the buffered data.

a checkpoint's position is per rank (each rank is somewhere in its own
share), and resumes bit-identically on the same number of dp ranks. on a
different number, load_states takes every old rank's state and deals what
they had not consumed to the new ranks: each row of the epochs in progress
is still read exactly once, in a new order (remesh.py, docs/data.md).

no torch DataLoader. for text (`workers: 0`) blocks are fetched, tokenized
and decoded on `fetch_threads` threads in the trainer's process, and the
trainer's thread only gathers rows into a batch. with `workers: N`, N
processes do that work instead. that pays off for images (decoding,
notes/DATA_LOADING.md) and conversations (template rendering and packing,
notes/SFT_H100.md), which slow the training loop when they share its
process; text tokenizing doesn't. so the config default (`workers: null`) is
0 for text sources, IMAGE_WORKERS for image sources and CHAT_WORKERS for
conversation sources. either way a block is fetched once, by one rank.
"""

import importlib.util
import hashlib
import itertools
import json
import multiprocessing
import multiprocessing.connection
import threading
import os
import signal
import types
import warnings
import zlib
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch

from torchure.dataloader.remesh import dealt, remainder
from torchure.dataloader.sources import RowConfig, Vision, open_source, source_manifest


# worker processes for image / conversation sources when `data.workers` is left unset
IMAGE_WORKERS = 8
CHAT_WORKERS = 4


def load_mix(path: str, text: str | None = None):
    """the mix script as a module, checked for SOURCES and weights()."""
    spec = importlib.util.spec_from_file_location("torchure_mix", path)
    assert spec is not None and spec.loader is not None, f"can't load mix script {path!r}"
    module = importlib.util.module_from_spec(spec)
    if text is None:
        with open(path) as f:
            text = f.read()
    # execute exactly what the checkpoint records, even after a same-size
    # edit within the timestamp granularity of python's bytecode cache
    exec(compile(text, path, "exec"), module.__dict__)
    assert isinstance(getattr(module, "SOURCES", None), dict) and module.SOURCES, (
        f"{path}: needs SOURCES = {{name: location}}"
    )
    assert callable(getattr(module, "weights", None)), (
        f"{path}: needs def weights(step, total_steps) -> {{name: weight}}"
    )
    return module


def normalize(raw: dict, names: list[str], step: int) -> np.ndarray:
    """weights() output as a probability vector in `names` order."""
    unknown = set(raw) - set(names)
    assert not unknown, f"mix weights at step {step} name unknown sources {sorted(unknown)}"
    w = np.array([float(raw.get(name, 0.0)) for name in names], dtype=np.float64)
    assert np.all(np.isfinite(w)) and np.all(w >= 0), f"mix weights at step {step}: {raw}"
    assert w.sum() > 0, f"mix weights at step {step} are all zero"
    return w / w.sum()


def allocate(credit: np.ndarray, weights: np.ndarray, total: int) -> tuple[np.ndarray, np.ndarray]:
    """
    returns (counts, credit carried forward). counts are non-negative and
    sum to `total`. the credit is what each source is still owed (negative:
    it got ahead); it stays within about one row per source.
    """
    owed = credit + weights * total
    counts = np.maximum(np.floor(owed), 0).astype(np.int64)
    short = total - int(counts.sum())
    if short > 0:
        # most owed first; ties to the earlier source
        order = np.argsort(-(owed - counts), kind="stable")
        counts[order[:short]] += 1
    elif short < 0:
        # least owed first, among sources that have rows to give back
        order = [i for i in np.argsort(owed - counts, kind="stable") if counts[i] > 0]
        counts[order[:-short]] -= 1
    return counts, owed - counts


def _rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in keys])


def _source_key(name: str) -> int:
    """stable per-name seed, so adding a source doesn't reshuffle the others."""
    return zlib.crc32(name.encode())


class SourceStream:
    """
    one rank's endless, shuffled row stream over one source. its position is
    (epoch, window, pos): the window's rows are permuted and pos indexes
    that permutation. rows are dicts of arrays (input_ids, plus labels and
    pixel_values for caption sources).

    `taken`, if given, is a list every take() appends the row's origin to
    (resolved by `origin`); the loader clears it per batch. it is how a
    checkpoint knows which rows the prefetcher's held batch is made of.
    """

    def __init__(self, source, name: str, seed: int, dp_rank: int, dp_size: int,
                 window_blocks: int, submit: Callable[[object], Future],
                 prefetch_windows: int = 1, shuffle_buffer_rows: int = 0,
                 taken: list | None = None):
        self.source = source
        self.name = name
        self.key = _source_key(name)
        self.seed = seed
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.window_blocks = window_blocks
        self.manifest = source_manifest(source)
        self.prefetch_windows = prefetch_windows
        # block -> future of source.fetch(block), on a thread or a worker process
        self.submit = submit
        self.taken = taken
        self.epoch = 0
        self.window = 0
        self.pos = 0
        # (epoch, window) -> futures of that window's blocks
        self._pending: dict[tuple[int, int], list[Future]] = {}
        # current window: its blocks' rows, unconcatenated (a window is up to
        # hundreds of MB; copying it would stall the training thread)
        self._parts: list[dict[str, np.ndarray]] | None = None
        self._order: np.ndarray | None = None              # permutation of its rows
        self._where: np.ndarray | None = None              # window row -> (part, row)
        # (epoch, block ids, row subsets, where) of the current window
        self._win: tuple | None = None
        # epoch -> (this rank's blocks, {index: rows of a partly read block})
        self._blocks: dict[int, tuple[list[int], dict[int, np.ndarray]]] = {}
        # epochs a mesh-changing resume dealt explicitly (remesh.py)
        self._deal: dict[int, dict] = {}
        self.capacity = shuffle_buffer_rows
        self._refs: list[tuple[int, int]] = []
        self._buffer: list[dict[str, np.ndarray]] = []
        self._shuffle_rng = None
        self._draining = False

    def _dealt(self, epoch: int) -> tuple[list[int], dict[int, np.ndarray]]:
        if epoch not in self._blocks:
            self._blocks[epoch] = dealt(self.seed, self.key, len(self.source.blocks),
                                        self.dp_rank, self.dp_size, epoch, self._deal)
            # prefetching crosses at most one epoch boundary
            for old in [e for e in self._blocks if e < epoch - 1]:
                del self._blocks[old]
        return self._blocks[epoch]

    def _my_blocks(self, epoch: int) -> list[int]:
        """this rank's blocks in epoch order: a per-epoch permutation, dealt round-robin."""
        return self._dealt(epoch)[0]

    def _num_windows(self, epoch: int) -> int:
        n = len(self._my_blocks(epoch))
        return -(-n // self.window_blocks)

    def _next(self, epoch: int, window: int) -> tuple[int, int]:
        window += 1
        if window >= self._num_windows(epoch):
            epoch, window = epoch + 1, 0
            # only an epoch dealt by a mesh-changing resume can leave a rank nothing
            while epoch in self._deal and self._num_windows(epoch) == 0:
                epoch += 1
        return epoch, window

    def _submit(self, epoch: int, window: int) -> None:
        if (epoch, window) in self._pending:
            return
        blocks = self._my_blocks(epoch)
        mine = blocks[window * self.window_blocks:(window + 1) * self.window_blocks]
        self._pending[(epoch, window)] = [
            self.submit(self.source.blocks[b]) for b in mine
        ]

    def _advance_window(self) -> None:
        epoch, window = self._next(self.epoch, self.window)
        if epoch != self.epoch and self._refs:
            # Keep epoch ownership until every buffered row has been emitted.
            self._draining = True
        else:
            self.epoch, self.window = epoch, window
        self.pos = 0
        self._parts = self._order = self._where = self._win = None

    def _load(self) -> None:
        """
        make the current window resident and keep the next prefetch_windows
        downloading. a window can come out empty (raw text blocks shorter than
        seq_len); it is skipped, as if its rows had been consumed.
        """
        skipped = 0
        while True:
            self._submit(self.epoch, self.window)
            futures = self._pending.pop((self.epoch, self.window))
            parts = [f.result() for f in futures]
            ahead = (self.epoch, self.window)
            for _ in range(self.prefetch_windows):
                ahead = self._next(*ahead)
                self._submit(*ahead)
            blocks, subsets = self._dealt(self.epoch)
            lo = self.window * self.window_blocks
            ids = blocks[lo:lo + self.window_blocks]
            maps = [subsets.get(lo + p) for p in range(len(ids))] if subsets else None
            if maps is not None:
                # a block another mesh read part of: keep only what it left
                parts = [part if rows is None else {k: v[rows] for k, v in part.items()}
                         for part, rows in zip(parts, maps, strict=True)]
            n = sum(len(p["input_ids"]) for p in parts)
            if n:
                break
            skipped += 1
            assert skipped <= self._num_windows(self.epoch) + 1, (
                f"{self.source.location}: a whole epoch of this rank's blocks yielded "
                f"no rows of seq_len {self.source.seq_len}"
            )
            self._advance_window()
            if self._draining:
                return
        sizes = [len(p["input_ids"]) for p in parts]
        self._parts = parts
        self._where = np.stack([np.repeat(np.arange(len(parts)), sizes),
                                np.concatenate([np.arange(k) for k in sizes])], axis=1)
        self._win = (self.epoch, ids, maps, self._where)
        self._order = _rng(
            self.seed, self.key, self.epoch, self.dp_rank, self.window
        ).permutation(n)

    def take(self) -> dict[str, np.ndarray]:
        if self.capacity:
            return self._rolling()
        if self._parts is None:
            self._load()
        j = self._order[self.pos]
        part, i = self._where[j]
        row = {k: v[i] for k, v in self._parts[part].items()}
        if self.taken is not None:
            self.taken.append((self, self._win, j))
        self.pos += 1
        if self.pos == len(self._order):
            self._advance_window()
        return row

    def _rolling(self) -> dict[str, np.ndarray]:
        if self._shuffle_rng is None:
            self._shuffle_rng = _rng(self.seed, self.key, self.epoch, self.dp_rank, 0xB0FF)
        while not self._draining:
            if self._parts is None:
                self._load()
                if self._draining:  # empty trailing windows
                    break
            part, i = self._where[self._order[self.pos]]
            _, ids, maps, _ = self._win
            # A view here would pin a whole old block for a single surviving row.
            row = {k: v[i].copy() for k, v in self._parts[part].items()}
            # the row's number in its block, which a subset renumbered
            ref = (ids[part], int(i) if maps is None or maps[part] is None else int(maps[part][i]))
            outgoing = None
            if len(self._refs) < self.capacity:
                self._refs.append(ref)
                self._buffer.append(row)
            else:
                slot = self._shuffle_rng.integers(self.capacity)
                outgoing = self._buffer[slot]
                if self.taken is not None:
                    self.taken.append((self, self.epoch, self._refs[slot]))
                self._buffer[slot], self._refs[slot] = row, ref
            self.pos += 1
            if self.pos == len(self._order):
                self._advance_window()
            if outgoing is not None:
                return outgoing

        # Uniform draw without replacement, including epochs smaller than the buffer.
        slot = self._shuffle_rng.integers(len(self._refs))
        row = self._buffer[slot]
        if self.taken is not None:
            self.taken.append((self, self.epoch, self._refs[slot]))
        self._buffer[slot], self._refs[slot] = self._buffer[-1], self._refs[-1]
        self._buffer.pop()
        self._refs.pop()
        if not self._refs:
            self._draining = False
            self._shuffle_rng = None
            self._advance_window()
        return row

    @staticmethod
    def origin(win, j) -> tuple[int, int, int]:
        """(epoch, block, row in the block) of a `taken` entry."""
        if not isinstance(win, tuple):
            return int(win), int(j[0]), int(j[1])  # out of the rolling buffer
        epoch, ids, maps, where = win
        part, i = where[j]
        return epoch, ids[part], int(i) if maps is None or maps[part] is None else int(maps[part][i])

    def _identity(self) -> dict:
        identity = {"version": 1, "window_blocks": self.window_blocks,
                    "fingerprint": self.manifest["fingerprint"]}
        if self.capacity:
            identity["shuffle_buffer_rows"] = self.capacity
        return identity

    def state_dict(self) -> dict:
        state = {"epoch": self.epoch, "window": self.window, "pos": self.pos,
                 "replay": self._identity()}
        if self.pos > 0:
            # rows per block of the window being read: with them another mesh
            # can tell which of its rows are left without fetching it
            state["sizes"] = [len(p["input_ids"]) for p in self._parts]
        deal = {e: d for e, d in self._deal.items() if e >= self.epoch}
        if deal:
            state["deal"] = deal
        if self.capacity:
            state["rolling"] = {
                "refs": self._refs.copy(), "draining": self._draining,
                "rng": self._shuffle_rng.bit_generator.state if self._shuffle_rng else None,
            }
        return state

    def validate_state(self, state: dict) -> None:
        replay = state.get("replay")
        if replay is None and not self.capacity:
            return  # Legacy checkpoints did not record source identity.
        expected = self._identity()
        if replay != expected:
            replay = replay or {}
            changed = sorted(k for k in expected.keys() | replay.keys()
                             if replay.get(k) != expected.get(k))
            raise ValueError(
                f"{self.source.location}: exact replay changed {', '.join(changed)}; "
                "restore the original data and geometry, or explicitly set "
                "checkpointing.resume_dataloader=false to start a new data pass"
            )
        if self.capacity and "rolling" not in state:
            raise ValueError("missing rolling shuffle state")

    def _reset(self) -> None:
        self._blocks.clear()
        for futures in self._pending.values():
            for f in futures:
                f.cancel()
        self._pending.clear()
        self._parts = self._order = self._where = self._win = None

    def load_state_dict(self, state: dict) -> None:
        self.validate_state(state)
        self._reset()
        self._deal = dict(state.get("deal") or {})
        self.epoch, self.window, self.pos = state["epoch"], state["window"], state["pos"]
        if self.capacity:
            self._restore_buffer(state["rolling"])

    def load_remainder(self, parts: dict[int, list[tuple[int, np.ndarray | None]]]) -> None:
        """
        start on this rank's share of what another mesh left (remesh.remainder):
        every dp_size-th entry of each epoch, read as ordinary windows.
        """
        self._reset()
        self._deal = {}
        for epoch, left in parts.items():
            mine = left[self.dp_rank::self.dp_size]
            self._deal[epoch] = {
                "blocks": np.array([b for b, _ in mine], dtype=np.int64),
                "rows": {k: rows for k, (_, rows) in enumerate(mine) if rows is not None},
            }
        self.epoch, self.window, self.pos = min(parts), 0, 0
        while self.epoch in self._deal and self._num_windows(self.epoch) == 0:
            self.epoch += 1
        self._refs, self._buffer = [], []
        self._shuffle_rng, self._draining = None, False

    def _restore_buffer(self, saved: dict) -> None:
        self._draining = saved["draining"]
        self._refs = [tuple(ref) for ref in saved["refs"]]
        self._buffer = [{} for _ in self._refs]
        self._shuffle_rng = None
        if saved["rng"] is not None:
            self._shuffle_rng = _rng(0)
            self._shuffle_rng.bit_generator.state = saved["rng"]
        # Refetch each distinct block once, with bounded in-flight memory.
        slots = {}
        for slot, (block, i) in enumerate(self._refs):
            slots.setdefault(block, []).append((slot, i))
        for group in itertools.batched(slots, min(4, self.window_blocks)):  # noqa: B911 (strict= is 3.13+)
            pending = [self.submit(self.source.blocks[b]) for b in group]
            for block, future in zip(group, pending, strict=True):
                part = future.result()
                for slot, i in slots[block]:
                    self._buffer[slot] = {k: v[i].copy() for k, v in part.items()}


# a worker process's sources, set once by _worker_init
_WORKER_SOURCES: dict | None = None


def _worker_init(sources: dict) -> None:
    global _WORKER_SOURCES
    # the trainer answers a job-wide SIGTERM by checkpointing at its next log
    # point and needs batches until then; MixtureLoader.close() kills us
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    # spawned with SIGTERM blocked (MixtureLoader._submit): one that arrived
    # while this interpreter was starting is dropped here, not fatal
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
    # a trainer that is SIGKILLed never runs close(): leave with it
    parent = multiprocessing.parent_process()

    def leave_with_parent() -> None:
        multiprocessing.connection.wait([parent.sentinel])
        os._exit(0)

    threading.Thread(target=leave_with_parent, daemon=True).start()
    # parallelism comes from the processes; a rayon pool per worker would be
    # hundreds of threads each
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _WORKER_SOURCES = sources


def _worker_fetch(name: str, block) -> dict[str, np.ndarray]:
    return _WORKER_SOURCES[name].fetch(block)


def _single_source(step: int, total_steps: int) -> dict[str, float]:
    return {"data": 1.0}


class MixtureLoader:
    """
    yields this dp rank's micro batches forever, microbatches_per_step of
    them per optimizer step:

        input_ids, labels   int64 (micro_batch_size, seq_len). labels are
                            unshifted; shifting is the objective's job
        pixel_values        uint8 (micro_batch_size, 3, S, S), caption sources
                            only. the model normalizes them
        source              int64 (micro_batch_size,), mixes of several
                            sources only: each row's index into `names`
                            (per-source loss; never a model input)

    state_dict / load_state_dict for checkpoints.

    data_cfg needs exactly one of `mix` (a mix script) or `source` (one
    source spec, see sources.parse_spec). `tokenizer` (a tokenizers.Tokenizer)
    is needed for raw sources; it's loaded from data_cfg["tokenizer"] if not
    given. `vision` is the vlm's image spec, for caption sources.
    """

    def __init__(self, data_cfg: dict, dp_rank: int, dp_size: int, total_steps: int,
                 tokenizer=None, ignore_index: int = -100, vision: Vision | None = None,
                 pin_memory: bool = True):
        if data_cfg.get("mix") is not None:
            self.mix_path = data_cfg["mix"]
            with open(self.mix_path) as f:
                self.mix_text = f.read()
            self.mix = load_mix(self.mix_path, self.mix_text)
        else:
            spec = data_cfg["source"]
            assert spec is not None, "data needs `source` or `mix`"
            self.mix_path = None
            self.mix = types.SimpleNamespace(SOURCES={"data": spec}, weights=_single_source)
            self.mix_text = json.dumps(spec, sort_keys=True)
        self.names = list(self.mix.SOURCES)
        self.seq_len = data_cfg["seq_len"]
        self.global_batch = data_cfg["global_batch_size"]
        self.micro = data_cfg["micro_batch_size"]
        self.dp_rank, self.dp_size = dp_rank, dp_size
        assert self.global_batch % (self.micro * dp_size) == 0
        self.micro_per_step = self.global_batch // (self.micro * dp_size)
        self.total_steps = total_steps
        self.seed = data_cfg["seed"]
        self.pin_memory = pin_memory and torch.cuda.is_available()

        tokenizer_name = data_cfg.get("tokenizer")
        if tokenizer is None and tokenizer_name is not None:
            from torchure.utils import load_tokenizer
            tokenizer = load_tokenizer(tokenizer_name)

        def token(key: str) -> int | None:
            if tokenizer is None or data_cfg.get(key) is None:
                return None
            id_ = tokenizer.token_to_id(data_cfg[key])
            assert id_ is not None, f"data.{key} {data_cfg[key]!r} not in the tokenizer vocab"
            return id_

        rows = RowConfig(self.seq_len, tokenizer, token("eos_token"), token("pad_token"),
                         ignore_index, vision)
        self.pool = ThreadPoolExecutor(
            max_workers=data_cfg["fetch_threads"], thread_name_prefix="mix-fetch"
        )
        # opened in parallel: listing a dataset and reading parquet footers is
        # a few seconds of round trips per source
        opened = self.pool.map(
            lambda spec: open_source(spec, rows, data_cfg["block_mb"], dp_size, tokenizer_name,
                                     data_cfg.get("metadata_cache")),
            self.mix.SOURCES.values(),
        )
        self.sources = dict(zip(self.names, opened, strict=True))
        self.tokenizer_fingerprint = (
            hashlib.sha256(tokenizer.to_str().encode()).hexdigest() if tokenizer else None
        )
        eos = {src.eos_id for src in self.sources.values()}
        assert len(eos) == 1, f"sources disagree on eos_id: {eos}"
        self.eos_id = eos.pop()
        keys = {src.keys for src in self.sources.values()}
        assert len(keys) == 1, f"sources yield different rows {keys}: can't mix text and images"
        self.keys = keys.pop()
        self.workers = None
        workers = data_cfg.get("workers", 0)
        if workers is None:
            # the config default: processes where the same work on threads slows
            # the training loop: image decoding, 15-30% (notes/DATA_LOADING.md),
            # and chat rendering, whole stalled steps (notes/SFT_H100.md)
            if "pixel_values" in self.keys:
                workers = IMAGE_WORKERS
            elif "labels" in self.keys:  # only conversation rows carry their own
                workers = CHAT_WORKERS
            else:
                workers = 0
        if workers > 0:
            # spawn, not fork: the parent has threads (fetch pool, tokenizers)
            self.workers = ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_worker_init, initargs=(self.sources,),
            )

        def submitter(name: str, src) -> Callable[[object], Future]:
            if self.workers is not None:
                return lambda block: self._submit(name, block)
            return lambda block: self.pool.submit(src.fetch, block)

        # where the rows of the last batch came from: (stream, window, row)
        self._taken: list = []
        # the same for a batch yielded before the state this loader resumed from
        self._held: dict | None = None
        self.streams = {
            name: SourceStream(src, name, self.seed, dp_rank, dp_size,
                               getattr(src, "window_blocks", None) or data_cfg["window_blocks"],
                               submitter(name, src), data_cfg.get("prefetch_windows", 1),
                               data_cfg.get("shuffle_buffer_rows", 0), self._taken)
            for name, src in self.sources.items()
        }

        # micro batches this rank has yielded
        self.micro_index = 0
        # credit carried into `_next_step`, the next step to be planned
        self._credit = np.zeros(len(self.names))
        self._next_step = 0
        # the last planned step: its labels and the credit carried into it
        self._labels_step: int | None = None
        self._labels: np.ndarray | None = None
        self._labels_credit = self._credit
        # set by load_state_dict: the mix script differs from the checkpoint's
        self.mix_changed = False

    def reseed(self, seed: int, step: int = 0) -> None:
        """a different shuffle (block order, windows, step plans). before the first batch only."""
        assert self.micro_index == 0, "reseed before iterating"
        self.seed = seed
        self.micro_index = step * self.micro_per_step
        self._next_step = step
        for stream in self.streams.values():
            stream.seed = seed

    def weights(self, step: int) -> dict[str, float]:
        """the normalized mix at `step`, for logging."""
        w = normalize(self.mix.weights(step, self.total_steps), self.names, step)
        return dict(zip(self.names, w.tolist(), strict=True))

    def _plan(self, step: int) -> np.ndarray:
        """source index of each of the step's global_batch_size rows."""
        if step == self._labels_step:
            return self._labels
        assert step == self._next_step, f"planning step {step}, expected {self._next_step}"
        w = normalize(self.mix.weights(step, self.total_steps), self.names, step)
        self._labels_credit = self._credit
        counts, self._credit = allocate(self._credit, w, self.global_batch)
        labels = np.repeat(np.arange(len(self.names)), counts)
        self._labels = _rng(self.seed, step).permutation(labels)
        self._labels_step = step
        self._next_step = step + 1
        return self._labels

    def __iter__(self):
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        self._taken.clear()
        self._held = None
        if self.mix_path is None:
            # the single source's plan is always all zeros, with no rounding credit
            stream = self.streams["data"]
            rows = [stream.take() for _ in range(self.micro)]
        else:
            step, m = divmod(self.micro_index, self.micro_per_step)
            labels = self._plan(step)
            start = (m * self.dp_size + self.dp_rank) * self.micro
            rows = [self.streams[self.names[s]].take() for s in labels[start:start + self.micro]]
        self.micro_index += 1

        def stacked(key: str, dtype: torch.dtype) -> torch.Tensor:
            """rows[key] gathered straight into one (pinned) tensor: one copy."""
            first = rows[0][key]
            out = torch.empty((len(rows), *first.shape), dtype=dtype, pin_memory=self.pin_memory)
            np.stack([r[key] for r in rows], out=out.numpy(), casting="unsafe")
            return out

        batch = {"input_ids": stacked("input_ids", torch.int64)}
        # text rows: every token is a target. caption rows bring their own
        if "labels" in self.keys:
            batch["labels"] = stacked("labels", torch.int64)
        else:
            batch["labels"] = batch["input_ids"]
        if "pixel_values" in self.keys:
            # uint8: normalizing is the vision model's job (siglip and clip
            # differ), on the gpu, after a 4x smaller host->device copy
            batch["pixel_values"] = stacked("pixel_values", torch.uint8)
        if len(self.names) > 1:
            source = torch.empty(self.micro, dtype=torch.int64, pin_memory=self.pin_memory)
            source.numpy()[:] = labels[start:start + self.micro]
            batch["source"] = source
        return batch

    @property
    def manifests(self) -> dict:
        return {name: stream.manifest for name, stream in self.streams.items()}

    def epochs(self) -> dict[str, float]:
        """
        how many times this rank's stream of each source has been through its
        share of the data, counted in windows read (the loader runs a batch
        or so ahead of training). a source past 1 is repeating itself.
        """
        return {
            name: s.epoch + s.window / s._num_windows(s.epoch)
            for name, s in self.streams.items()
        }

    def _shape(self) -> dict:
        return {"dp_size": self.dp_size, "global_batch_size": self.global_batch,
                "micro_batch_size": self.micro, "seq_len": self.seq_len}

    def last_refs(self) -> dict[str, list[tuple[int, int, int]]]:
        """per source, (epoch, block, row in the block) of each row of the last batch."""
        refs = {name: [] for name in self.names}
        for stream, win, j in self._taken:
            refs[stream.name].append(stream.origin(win, j))
        return refs

    def _last(self) -> dict | None:
        """
        the last batch yielded: its rows and the credit carried into its
        step. a trainer's prefetcher holds exactly that batch at a checkpoint,
        so a resume on another mesh (load_states) can hand its rows out again.
        """
        if self._held is not None:
            return self._held
        if not self._taken:
            return None
        # the step of the last batch is the last one planned
        credit = self._credit if self.mix_path is None else self._labels_credit
        return {"credit": dict(zip(self.names, credit.tolist(), strict=True)),
                "refs": self.last_refs()}

    def state_dict(self) -> dict:
        step = self.micro_index // self.micro_per_step
        # credit carried into `step`: mid-step it's already planned
        credit = self._labels_credit if step == self._labels_step else self._credit
        streams = {name: s.state_dict() for name, s in self.streams.items()}
        return {
            # 2 only while a mesh-changing resume's explicit deal is in play,
            # which older code would not know to follow
            "version": 2 if any("deal" in s for s in streams.values()) else 1,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "micro_index": self.micro_index,
            "seed": self.seed,
            "credit": dict(zip(self.names, credit.tolist(), strict=True)),
            "streams": streams,
            "mix_text": self.mix_text,
            "dp_rank": self.dp_rank,
            "last": self._last(),
            **self._shape(),
        }

    def load_state_dict(self, state: dict) -> None:
        if state.get("version", 0) not in (0, 1, 2):
            raise ValueError(f"unsupported loader state version {state['version']}")
        for key, value in self._shape().items():
            assert state[key] == value, (
                f"mixture state has {key}={state[key]}, this run has {value}"
            )
        if state.get("version", 0) >= 1:
            if state.get("tokenizer_fingerprint") != self.tokenizer_fingerprint:
                raise ValueError("tokenizer contents changed since the loader checkpoint")
        else:
            warnings.warn(
                "legacy loader checkpoint has no source identity checks; exact replay "
                "requires unchanged tokenizer, source contents and block/window geometry",
                stacklevel=2,
            )
        # Validate all retained streams before restoring any cursor or seed.
        for name, stream in self.streams.items():
            if name in state["streams"]:
                saved = state["streams"][name]
                if state.get("version", 0) >= 1 and not isinstance(saved.get("replay"), dict):
                    raise ValueError(f"versioned loader source {name!r} is missing replay metadata")
                stream.validate_state(saved)
        self.mix_changed = state["mix_text"] != self.mix_text
        if self.mix_changed:
            print(f"note: data.{'mix' if self.mix_path else 'source'} "
                  f"({self.mix_path or self.mix_text}) changed since the checkpoint; "
                  "the new schedule applies from here")
        self.seed = state.get("seed", self.seed)
        for stream in self.streams.values():
            stream.seed = self.seed
        self.micro_index = state["micro_index"]
        # a source added since the checkpoint starts fresh; one removed is dropped
        self._credit = np.array([state["credit"].get(name, 0.0) for name in self.names])
        self._next_step = self.micro_index // self.micro_per_step
        self._labels_step = self._labels = None
        self._taken.clear()
        self._held = state.get("last")
        for name, stream in self.streams.items():
            if name in state["streams"]:
                stream.load_state_dict(state["streams"][name])

    def load_states(self, states: list[dict], held: bool = True) -> None:
        """
        resume from a run with any number of dp ranks: `states` is every one
        of its ranks' state_dict(), in rank order, all taken at the same
        optimizer step boundary. every row of the epochs in progress is then
        yielded exactly once more across this mesh's ranks, none twice
        (remesh.py has how; the order is a new one).

        held: each old rank had yielded one batch past the step boundary that
        was never consumed (the trainer's prefetcher holds it). its rows are
        dealt again, so the caller must drop those batches.
        """
        first = states[0]
        dp = len(states)
        for rank, state in enumerate(states):
            if state.get("version", 0) not in (1, 2) or "last" not in state:
                raise ValueError(
                    "loader checkpoint predates mesh-independent positions: resume it on "
                    f"its own {state.get('dp_size')} data ranks, or set "
                    "checkpointing.resume_dataloader=false to start a new data pass"
                )
            if state["dp_size"] != dp or state["dp_rank"] != rank:
                raise ValueError(
                    f"need the loader state of all {state['dp_size']} data ranks in rank "
                    f"order, got {dp} (entry {rank} is rank {state['dp_rank']})"
                )
            for key in ("global_batch_size", "seq_len"):
                if state[key] != self._shape()[key]:
                    raise ValueError(f"loader state has {key}={state[key]}, this run has "
                                     f"{self._shape()[key]}")
            if state["tokenizer_fingerprint"] != self.tokenizer_fingerprint:
                raise ValueError("tokenizer contents changed since the loader checkpoint")
            for key in ("micro_index", "seed", "mix_text", "micro_batch_size"):
                if state[key] != first[key]:
                    raise ValueError(f"loader states of ranks 0 and {rank} differ in {key}")
            if held and state["last"] is None:
                raise ValueError("loader state has no held batch to hand out again")
            for name, stream in self.streams.items():
                if name in state["streams"]:
                    stream.validate_state(state["streams"][name])
        per_step = self.global_batch // (first["micro_batch_size"] * dp)
        step, extra = divmod(first["micro_index"] - held, per_step)
        if extra:
            # mid-step, which rows of the step's plan are out depends on the mesh
            raise ValueError(
                f"loader state is {extra} micro batches into step {step}: a resume on "
                "another number of data ranks needs a state from a step boundary"
            )
        # work out every source's remainder before restoring anything
        left = {}
        for name, stream in self.streams.items():
            if name not in first["streams"]:
                continue  # added since the checkpoint: starts fresh
            out = [ref for state in states for ref in state["last"]["refs"].get(name, ())] \
                if held else []
            left[name] = remainder(
                [state["streams"][name] for state in states], out, seed=first["seed"],
                key=stream.key, num_blocks=len(stream.source.blocks),
                window_blocks=stream.window_blocks,
            )
        self.mix_changed = first["mix_text"] != self.mix_text
        if self.mix_changed:
            print(f"note: data.{'mix' if self.mix_path else 'source'} "
                  f"({self.mix_path or self.mix_text}) changed since the checkpoint; "
                  "the new schedule applies from here")
        self.seed = first["seed"]
        # the credit carried into `step`; with a held batch the saved one may
        # already be the next step's
        credit = first["last"]["credit"] if held else first["credit"]
        self._credit = np.array([credit.get(name, 0.0) for name in self.names])
        self.micro_index = step * self.micro_per_step
        self._next_step = step
        self._labels_step = self._labels = None
        self._taken.clear()
        self._held = None
        for name, stream in self.streams.items():
            stream.seed = self.seed
            if name in left:
                stream.load_remainder(left[name])

    def _submit(self, name: str, block) -> Future:
        # the pool spawns workers on demand, here. a child inherits the
        # signal mask, so it starts with SIGTERM blocked until its init
        # ignores it
        old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        try:
            return self.workers.submit(_worker_fetch, name, block)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.workers is not None:
            # they ignore SIGTERM (see _worker_init), so kill them outright,
            # and before shutdown(): a broken pool holds shutdown's lock
            # while it waits for them to die
            processes = list((getattr(self.workers, "_processes", None) or {}).values())
            for process in processes:
                process.kill()
            self.workers.shutdown(wait=False, cancel_futures=True)
            for process in processes:
                process.join(timeout=5)
            self.workers = None
