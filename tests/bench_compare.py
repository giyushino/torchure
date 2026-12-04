"""
loader-only comparison: torchure's MixtureLoader against a torch DataLoader,
grain and zephon on the same local files, the same task and the same
per-sample work. cpu only (the script hides the gpus). not run in ci.

tasks (shapes from the h100 configs):
  text    jsonl docs -> qwen3 tokens, each doc + eos, packed into rows of
          4096 -> int64 input_ids (4, 4096)
  vision  parquet (jpeg, caption) -> 224px uint8 pixels (draft + bicubic),
          49 image tokens + caption padded to 128 -> input_ids, labels (128, 128),
          pixel_values (128, 3, 224, 224)

modes:
  throughput  first batch, then next() in a tight loop for --seconds. reports
              rows/s, tokens/s (text) or images/s, the cores the process tree
              used and its memory
  resume      `save`: consume --at batches, checkpoint, hash the next --check
              batches. `load` (a fresh process): build, restore, time the
              first batch, compare the next --check batches to the hashes

data and one-time conversions live under --root (default data/bench):
  climbmix_jsonl/*.jsonl, coco_parquet/*.parquet    the raw files (every loader)
  grain_{text,vision}/*.arrayrecord                 grain's random-access copy
  zephon_text/ (symlinks + index.json)              zephon's jsonl index

    python tests/bench_compare.py prepare --loader grain --task text
    python tests/bench_compare.py throughput --loader torchure --task text --workers 8
    python tests/bench_compare.py resume --loader zephon --task vision --at 50
    python tests/bench_compare.py matrix --out bench_out      # everything
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch: nothing here touches a gpu

import argparse
import glob
import hashlib
import io
import json
import pickle
import subprocess
import sys
import time

import numpy as np
import torch

TOKENIZER = "Qwen/Qwen3-0.6B"
EOS, PAD = "<|endoftext|>", "<|fim_pad|>"
SEED = 42
TASKS = {
    "text": {"seq_len": 4096, "batch": 4, "dir": "climbmix_jsonl"},
    "vision": {"seq_len": 128, "batch": 128, "image_size": 224, "num_image_tokens": 49,
               "dir": "coco_parquet"},
}
LOADERS = ("torchure", "torchure_threads", "torch", "grain", "zephon", "zephon_process")


def files(root: str, task: str) -> list[str]:
    ext = "jsonl" if task == "text" else "parquet"
    out = sorted(glob.glob(os.path.join(root, TASKS[task]["dir"], f"*.{ext}")))
    assert out, f"no {ext} files under {root}/{TASKS[task]['dir']}"
    return out


class Ops:
    """the per-sample work, shared by the torch / grain / zephon pipelines
    (torchure's own is sources.py; this mirrors it). picklable; the tokenizer
    loads on first use, in whichever process that is."""

    def __init__(self, task: str):
        self.task = task
        self.spec = TASKS[task]
        self._tok = None

    def __getstate__(self):
        return {"task": self.task, "spec": self.spec, "_tok": None}

    @property
    def tok(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_pretrained(TOKENIZER)
            self.eos = self._tok.token_to_id(EOS)
            self.pad = self._tok.token_to_id(PAD)
            self.prefix = [self._tok.token_to_id("<|vision_start|>"),
                           *[self._tok.token_to_id("<|image_pad|>")] * self.spec.get(
                               "num_image_tokens", 0),
                           self._tok.token_to_id("<|vision_end|>")]
        return self._tok

    # text
    def doc_tokens(self, text: str) -> np.ndarray:
        ids = self.tok.encode(text).ids
        ids.append(self.eos)
        return np.asarray(ids, dtype=np.int32)

    def pack(self, texts: list[str]) -> np.ndarray:
        """docs -> (n, seq_len) rows, the tail dropped (sources.RawSource.pack)."""
        encodings = self.tok.encode_batch(texts)
        lengths = np.fromiter((len(e.ids) + 1 for e in encodings), np.int64, len(encodings))
        flat = np.empty(int(lengths.sum()), dtype=np.int32)
        end = 0
        for enc, n in zip(encodings, lengths, strict=True):
            flat[end:end + n - 1] = enc.ids
            end += n
            flat[end - 1] = self.eos
        L = self.spec["seq_len"]
        return flat[:len(flat) // L * L].reshape(-1, L)

    # vision
    def caption_row(self, caption: str, image: bytes) -> dict[str, np.ndarray]:
        from PIL import Image

        tok = self.tok
        L, P, S = self.spec["seq_len"], len(self.prefix), self.spec["image_size"]
        seq = (self.prefix + tok.encode(caption, add_special_tokens=False).ids + [self.eos])[:L]
        ids = np.full(L, self.pad, dtype=np.int32)
        labels = np.full(L, -100, dtype=np.int32)
        ids[:len(seq)] = seq
        labels[P:len(seq)] = seq[P:]
        img = Image.open(io.BytesIO(image))
        img.draft("RGB", (S, S))
        img = img.convert("RGB").resize((S, S), Image.Resampling.BICUBIC)
        return {"input_ids": ids, "labels": labels,
                "pixel_values": np.ascontiguousarray(np.asarray(img).transpose(2, 0, 1))}


def read_jsonl_block(path: str, start: int, end: int) -> list[str]:
    """the docs whose line starts in [start, end)."""
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()
        pos = f.tell()
        if pos >= end:
            return []
        data = f.read(end - pos)
        if not data.endswith(b"\n"):
            data += f.readline()
    return [json.loads(line)["text"] for line in data.splitlines() if line.strip()]


def as_batch(d: dict) -> dict[str, torch.Tensor]:
    """what the trainer takes: int64 ids/labels, uint8 pixels."""
    out = {}
    for k, v in d.items():
        t = v if isinstance(v, torch.Tensor) else torch.from_numpy(np.asarray(v))
        out[k] = t if k == "pixel_values" else t.to(torch.int64)
    return out


# torchure


class TorchureLoader:
    def __init__(self, task: str, root: str, workers: int, processes: bool):
        from torchure.dataloader.mixture import MixtureLoader
        from torchure.dataloader.sources import Vision

        spec = TASKS[task]
        path = os.path.join(root, spec["dir"])
        cfg = {
            "source": path, "mix": None, "tokenizer": TOKENIZER, "eos_token": EOS,
            "pad_token": PAD, "seed": SEED, "global_batch_size": spec["batch"],
            "micro_batch_size": spec["batch"], "seq_len": spec["seq_len"], "block_mb": 16,
            "window_blocks": 4, "prefetch_windows": 2, "fetch_threads": workers, "workers": 0,
        }
        vision = None
        if task == "vision":
            # the vlm config: 16 row groups per window, decode in worker processes
            cfg["source"] = {"path": path, "text_field": "caption", "image_field": "image",
                             "window_blocks": 16}
            cfg["workers"] = workers if processes else 0
            vision = Vision(spec["image_size"], spec["num_image_tokens"])
        # BENCH_SET='{"window_blocks": 16}': data.* overrides, for poking at the loader
        extra = json.loads(os.environ.get("BENCH_SET", "{}"))
        if isinstance(cfg["source"], dict) and "window_blocks" in extra:
            cfg["source"]["window_blocks"] = extra.pop("window_blocks")
        cfg |= extra
        self.loader = MixtureLoader(cfg, 0, 1, 10**6, vision=vision)

    def __next__(self):
        return next(self.loader)

    def state(self):
        return self.loader.state_dict()

    def restore(self, state):
        self.loader.load_state_dict(state)

    def close(self):
        self.loader.close()


# torch DataLoader


class BlockDataset(torch.utils.data.IterableDataset):
    """
    the usual hand-written iterable dataset: blocks (1MB jsonl ranges / parquet
    row groups) permuted per epoch and dealt to the workers, rows shuffled within
    a block. state is (epoch, block, row), for torchdata's StatefulDataLoader.

    the blocks are small on purpose. a DataLoader worker only works ahead by
    prefetch_factor batches and the batches are taken from the workers in turn,
    so a worker that tokenizes 16MB at once (250 batches) stalls everyone for
    seconds while the other workers sit idle: 0.9M tok/s on 8 workers, 1.4 cores
    busy. at 1MB (~15 batches, the tail it drops is ~0.8%) they overlap.
    """

    def __init__(self, task: str, root: str):
        self.task = task
        self.ops = Ops(task)
        if task == "text":
            size = 1 << 20
            self.blocks = [(p, s, min(s + size, os.path.getsize(p)))
                           for p in files(root, task) for s in range(0, os.path.getsize(p), size)]
        else:
            import pyarrow.parquet as pq
            self.blocks = [(p, g) for p in files(root, task)
                           for g in range(pq.ParquetFile(p).metadata.num_row_groups)]
        self._resume = None
        self._state = (0, 0, 0)

    def state_dict(self):
        return {"pos": self._state}

    def load_state_dict(self, state):
        self._resume = tuple(state["pos"])

    def fetch(self, block) -> dict[str, np.ndarray]:
        if self.task == "text":
            return {"input_ids": self.ops.pack(read_jsonl_block(*block))}
        import pyarrow.parquet as pq
        table = pq.ParquetFile(block[0]).read_row_group(block[1], columns=["caption", "image"])
        captions = table.column("caption").to_pylist()
        images = table.column("image").combine_chunks().field("bytes").to_pylist()
        rows = [self.ops.caption_row(c, i) for c, i in zip(captions, images, strict=True)]
        return {k: np.stack([r[k] for r in rows]) for k in rows[0]}

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        epoch, bi, pos = self._resume or (0, 0, 0)
        self._resume = None
        while True:
            mine = np.random.default_rng([SEED, epoch]).permutation(len(self.blocks))[wid::nw]
            while bi < len(mine):
                rows = self.fetch(self.blocks[mine[bi]])
                n = len(rows["input_ids"])
                order = np.random.default_rng([SEED, epoch, int(mine[bi])]).permutation(n)
                while pos < n:
                    i = order[pos]
                    pos += 1
                    self._state = (epoch, bi, pos)
                    yield {k: torch.from_numpy(v[i]) for k, v in rows.items()}
                bi, pos = bi + 1, 0
            epoch, bi = epoch + 1, 0


def _torch_worker_init(_):
    # one core per worker: no rayon pool, no intra-op threads
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)


class TorchLoader:
    def __init__(self, task: str, root: str, workers: int, stateful: bool):
        if stateful:
            from torchdata.stateful_dataloader import StatefulDataLoader as DL
        else:
            from torch.utils.data import DataLoader as DL
        self.dl = DL(BlockDataset(task, root), batch_size=TASKS[task]["batch"],
                     num_workers=workers, prefetch_factor=16 if task == "text" else 2,
                     worker_init_fn=_torch_worker_init,
                     **({"snapshot_every_n_steps": 1} if stateful else {}))
        self.it = None

    def __next__(self):
        if self.it is None:
            self.it = iter(self.dl)
        return as_batch(next(self.it))

    def state(self):
        return self.dl.state_dict()

    def restore(self, state):
        self.dl.load_state_dict(state)

    def close(self):
        it, self.it = self.it, None
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()


# grain


def _grain_dir(root: str, task: str) -> str:
    return os.path.join(root, f"grain_{task}")


def prepare_grain(root: str, task: str) -> None:
    """grain wants random access by record: copy the raw files into ArrayRecord."""
    from array_record.python.array_record_module import ArrayRecordWriter

    out = _grain_dir(root, task)
    os.makedirs(out, exist_ok=True)
    for i, path in enumerate(files(root, task)):
        writer = ArrayRecordWriter(os.path.join(out, f"{i:05d}.arrayrecord"), "group_size:1")
        if task == "text":
            with open(path, "rb") as f:
                for line in f:
                    if line.strip():
                        writer.write(json.loads(line)["text"].encode())
        else:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            for g in range(pf.metadata.num_row_groups):
                table = pf.read_row_group(g, columns=["caption", "image"])
                images = table.column("image").combine_chunks().field("bytes").to_pylist()
                for caption, image in zip(table.column("caption").to_pylist(), images,
                                          strict=True):
                    head = caption.encode()
                    writer.write(len(head).to_bytes(4, "little") + head + image)
        writer.close()


class _GrainText:
    def __init__(self, ops):
        self.ops = ops

    def __call__(self, record: bytes):
        return {"input_ids": self.ops.doc_tokens(record.decode())}


class _GrainVision:
    def __init__(self, ops):
        self.ops = ops

    def __call__(self, record: bytes):
        n = int.from_bytes(record[:4], "little")
        return self.ops.caption_row(record[4:4 + n].decode(), record[4 + n:])


def _grain_worker_init(*_):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


class GrainLoader:
    def __init__(self, task: str, root: str, workers: int):
        import grain
        import grain.experimental as ge

        spec, ops = TASKS[task], Ops(task)
        paths = sorted(glob.glob(os.path.join(_grain_dir(root, task), "*.arrayrecord")))
        assert paths, "run `prepare --loader grain` first"
        ds = grain.MapDataset.source(grain.sources.ArrayRecordDataSource(paths))
        ds = ds.shuffle(seed=SEED).repeat()
        # parallelism comes from the worker processes: one reader thread in each
        read = grain.ReadOptions(num_threads=1, prefetch_buffer_size=64)
        if task == "text":
            ds = ds.map(_GrainText(ops)).to_iter_dataset(read)
            ds = ge.ConcatThenSplitIterDataset(ds, length_struct={"input_ids": spec["seq_len"]})
            ds = ds.map(lambda e: {"input_ids": e["input_ids"]})
            ds = ds.batch(spec["batch"], drop_remainder=True)
        else:
            ds = ds.map(_GrainVision(ops)).to_iter_dataset(read)
            ds = ds.batch(spec["batch"], drop_remainder=True)
        ds = ds.mp_prefetch(grain.MultiprocessingOptions(num_workers=workers,
                                                         per_worker_buffer_size=2),
                            worker_init_fn=_grain_worker_init)
        self.it = iter(ds)

    def __next__(self):
        return as_batch(next(self.it))

    def state(self):
        return self.it.get_state()

    def restore(self, state):
        self.it.set_state(state)

    def close(self):
        close = getattr(self.it, "close", None)
        if close is not None:
            close()


# zephon


def _zephon_dir(root: str, task: str) -> str:
    # jsonl: a directory of symlinks, since zephon's index.json next to the raw
    # files would make torchure read the directory as token shards
    return os.path.join(root, "zephon_text") if task == "text" else os.path.join(
        root, TASKS[task]["dir"])


def prepare_zephon(root: str, task: str) -> None:
    """jsonl needs a line-offset index (built at Dataset() time if missing); parquet doesn't."""
    if task != "text":
        return
    from zephon.build_index import build_index

    out = _zephon_dir(root, task)
    os.makedirs(out, exist_ok=True)
    for path in files(root, task):
        link = os.path.join(out, os.path.basename(path))
        if not os.path.exists(link):
            os.symlink(os.path.abspath(path), link)
    build_index("jsonl", out, progress=False, max_workers=32)


class _ZephonVision:
    def __init__(self, ops):
        self.ops = ops

    def __call__(self, payload):
        return self.ops.caption_row(payload["caption"], payload["image"]["bytes"])


class ZephonLoader:
    def __init__(self, task: str, root: str, workers: int, processes: bool):
        os.environ.setdefault("ZEPHON_CATALOG_DIR", os.path.join(root, "zephon_catalog"))
        from zephon import Dataset, Pipeline, StaticMixtureWorkSource

        self.task, spec = task, TASKS[task]
        ds = Dataset.from_path("data", _zephon_dir(root, task))
        work = StaticMixtureWorkSource([ds], {"data": 1.0}, seed=SEED, shuffle_within_shard=True,
                                       exhausted_policy="repeat")
        p = Pipeline(work)
        if task == "text":
            p = p.tokenize(tokenizer_id=TOKENIZER, field="text", special_tokens="eos",
                           eos_token=EOS, add_attention_mask=False, parallelism=workers)
            p = p.pack_flat(max_length=spec["seq_len"], algorithm="wrap", emit_positions=False)
        else:
            p = p.map_transform(_ZephonVision(Ops(task)), parallelism=workers)
        p = p.batch(microbatch_size=spec["batch"])
        if processes:
            p = p.options(runner="process")
        self.pipeline = p
        self.it = None

    def __next__(self):
        if self.it is None:
            self.it = iter(self.pipeline)
        batch = next(self.it)
        if self.task == "text":
            return as_batch({"input_ids": batch.to_training()["input_ids"]})
        payloads = [r.payload for r in batch.records]
        return as_batch({k: np.stack([p[k] for p in payloads]) for k in payloads[0]})

    def state(self):
        return self.pipeline.checkpoint(as_bytes=True)

    def restore(self, state):
        self.pipeline.restore(state)

    def close(self):
        self.pipeline.close()


def build(loader: str, task: str, root: str, workers: int, stateful: bool = False):
    if loader in ("torchure", "torchure_threads"):
        return TorchureLoader(task, root, workers, processes=loader == "torchure")
    if loader == "torch":
        return TorchLoader(task, root, workers, stateful)
    if loader == "grain":
        return GrainLoader(task, root, workers)
    return ZephonLoader(task, root, workers, processes=loader == "zephon_process")


# measurement


def tree_usage() -> tuple[float, float]:
    """(cpu seconds, GB of pss) of this process and its descendants."""
    import psutil

    cpu = mem = 0.0
    me = psutil.Process()
    for p in [me, *me.children(recursive=True)]:
        try:
            t = p.cpu_times()
            cpu += t.user + t.system
            mem += p.memory_full_info().pss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return cpu, mem / 2**30


def digest(batch: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha1()
    for k in sorted(batch):
        h.update(batch[k].numpy().tobytes())
    return h.hexdigest()


def check(task: str, batch: dict[str, torch.Tensor]) -> None:
    spec = TASKS[task]
    assert batch["input_ids"].shape == (spec["batch"], spec["seq_len"]), batch["input_ids"].shape
    assert batch["input_ids"].dtype == torch.int64
    if task == "vision":
        S = spec["image_size"]
        assert batch["pixel_values"].shape == (spec["batch"], 3, S, S)
        assert batch["pixel_values"].dtype == torch.uint8


def throughput(args) -> dict:
    t0 = time.perf_counter()
    loader = build(args.loader, args.task, args.root, args.workers)
    built = time.perf_counter() - t0
    batch = next(loader)
    first = time.perf_counter() - t0
    check(args.task, batch)
    # by time, not batches: the loaders start with different amounts of work
    # already buffered (whole tokenized blocks), which a short run would drain
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.warmup:
        next(loader)
    cpu0, _ = tree_usage()
    n, waits = 0, []
    t0 = time.perf_counter()
    while (now := time.perf_counter()) - t0 < args.seconds:
        next(loader)
        waits.append(time.perf_counter() - now)
        n += 1
    dt = time.perf_counter() - t0
    cpu1, mem = tree_usage()
    loader.close()
    rows = n * TASKS[args.task]["batch"] / dt
    cores = (cpu1 - cpu0) / dt
    waits.sort()
    out = {"build_s": round(built, 2), "first_batch_s": round(first, 2),
           "rows_per_s": round(rows, 1), "cores": round(cores, 1), "mem_gb": round(mem, 1),
           "next_ms_p50": round(1e3 * waits[len(waits) // 2], 2),
           "next_ms_p99": round(1e3 * waits[int(0.99 * len(waits))], 2)}
    if args.task == "text":
        out["tokens_per_s"] = round(rows * TASKS["text"]["seq_len"])
        out["tokens_per_core_s"] = round(out["tokens_per_s"] / max(cores, 1e-9))
    else:
        out["images_per_core_s"] = round(rows / max(cores, 1e-9), 1)
    return out


def resume(args) -> dict:
    path = os.path.join(args.state_dir, f"{args.loader}_{args.task}_{args.at}.pkl")
    if args.phase == "save":
        loader = build(args.loader, args.task, args.root, args.workers, stateful=True)
        t0 = time.perf_counter()
        for _ in range(args.at):
            next(loader)
        consumed = time.perf_counter() - t0
        t0 = time.perf_counter()
        state = loader.state()
        took = time.perf_counter() - t0
        hashes = [digest(next(loader)) for _ in range(args.check)]
        loader.close()
        with open(path, "wb") as f:
            pickle.dump({"state": state, "hashes": hashes}, f)
        return {"at": args.at, "consume_s": round(consumed, 2),
                "checkpoint_ms": round(1e3 * took, 2),
                "state_bytes": len(pickle.dumps(state))}
    with open(path, "rb") as f:
        saved = pickle.load(f)
    t0 = time.perf_counter()
    loader = build(args.loader, args.task, args.root, args.workers, stateful=True)
    loader.restore(saved["state"])
    first = next(loader)
    took = time.perf_counter() - t0
    hashes = [digest(first)] + [digest(next(loader)) for _ in range(args.check - 1)]
    loader.close()
    same = sum(a == b for a, b in zip(hashes, saved["hashes"], strict=True))
    return {"at": args.at, "resume_first_batch_s": round(took, 2),
            "exact": same == args.check, "matching": f"{same}/{args.check}"}


def prepare(args) -> dict:
    t0 = time.perf_counter()
    if args.loader == "grain":
        prepare_grain(args.root, args.task)
    elif args.loader.startswith("zephon"):
        prepare_zephon(args.root, args.task)
    return {"prepare_s": round(time.perf_counter() - t0, 1)}


def matrix(args) -> None:
    """every (loader, task, mode) as its own process, results appended to <out>/results.jsonl."""
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, "results.jsonl")

    def run(*cmd: str) -> None:
        full = [sys.executable, __file__, *cmd, "--root", args.root]
        print("+", " ".join(cmd), flush=True)
        try:
            r = subprocess.run(full, capture_output=True, text=True, check=False,
                               timeout=args.timeout)
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            result = json.loads(lines[-1]) if r.returncode == 0 and lines else {
                "cmd": cmd, "error": (r.stderr or r.stdout)[-2000:]}
        except subprocess.TimeoutExpired:
            result = {"cmd": cmd, "error": f"timeout after {args.timeout}s"}
        print("  ", json.dumps(result), flush=True)
        with open(log, "a") as f:
            f.write(json.dumps(result) + "\n")

    for task in args.tasks:
        for loader in ("grain", "zephon"):
            if loader in args.loaders:
                run("prepare", "--loader", loader, "--task", task)
        for loader in args.loaders:
            if task == "text" and loader == "torchure_threads":
                continue  # text: torchure is threads already
            for workers in args.worker_counts:
                for _ in range(args.repeats):
                    run("throughput", "--loader", loader, "--task", task, "--workers",
                        str(workers), "--seconds", str(args.seconds), "--warmup", str(args.warmup))
            for at in args.at[task]:
                common = ["--loader", loader, "--task", task, "--at", str(at), "--workers",
                          str(args.worker_counts[0]), "--state-dir", args.out]
                run("resume", "--phase", "save", *common)
                run("resume", "--phase", "load", *common)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "throughput", "resume", "matrix"])
    p.add_argument("--loader", choices=LOADERS)
    p.add_argument("--task", choices=list(TASKS))
    p.add_argument("--root", default="data/bench")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seconds", type=float, default=45)
    p.add_argument("--warmup", type=float, default=15, help="seconds before the timed loop")
    p.add_argument("--phase", choices=["save", "load"])
    p.add_argument("--at", type=int, default=50, help="resume: batches consumed before the save")
    p.add_argument("--check", type=int, default=8, help="resume: batches compared after it")
    p.add_argument("--state-dir", default="/tmp")
    # matrix
    p.add_argument("--out", default="bench_out")
    p.add_argument("--loaders", nargs="+", default=list(LOADERS))
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--worker-counts", type=int, nargs="+", default=[8, 32])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--timeout", type=float, default=1500)
    args = p.parse_args()
    if args.mode == "matrix":
        args.at = {"text": [50, 2000], "vision": [10, 150]}
        matrix(args)
        return
    result = {"mode": args.mode, "loader": args.loader, "task": args.task,
              "workers": args.workers}
    if args.mode == "resume":
        result["phase"] = args.phase
    result |= {"prepare": prepare, "throughput": throughput, "resume": resume}[args.mode](args)
    print(json.dumps(result), flush=True)
    # not a normal exit: MixtureLoader.close() kills its worker processes, and a
    # worker killed while sending a block leaves ProcessPoolExecutor's manager
    # thread in a recv() that the interpreter then joins forever
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
