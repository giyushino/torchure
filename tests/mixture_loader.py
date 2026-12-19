"""
mixture loader (torchure/dataloader/mixture.py) on tiny synthetic token
sources. cpu only, no network: the http path runs against a local
range-capable server.

every token is unique across sources (source k's tokens are k * 10**8 +
position), so a row's first token says exactly which row it is.

    uv run tests/mixture_loader.py
"""

import copy
import functools
import http.server
import io
import json
import os
import tempfile
import threading
import warnings

import numpy as np
import torch

from torchure.config import ConfigError, load_config
from torchure.dataloader.mixture import MixtureLoader, SourceStream, allocate, normalize
from torchure.dataloader.prefetcher import move_batch
from torchure.dataloader.shards import Reader, TokenSource, write_index

SEQ_LEN = 16
TOKENIZER = "test/tokenizer"
EOS = 7
# 8 rows of 16 uint32 tokens per block
BLOCK_MB = 8 * SEQ_LEN * 4 / 2**20
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_source(path: str, key: int, file_tokens: list[int]) -> None:
    os.makedirs(path)
    files, pos = [], 0
    for i, n in enumerate(file_tokens):
        name = f"{i:06d}.bin"
        (key * 10**8 + np.arange(pos, pos + n, dtype=np.uint32)).tofile(os.path.join(path, name))
        files.append({"path": name, "num_tokens": n})
        pos += n
    write_index(path, dtype="uint32", tokenizer=TOKENIZER, eos_id=EOS, files=files)


def write_mix(path: str, sources: dict[str, str], body: str) -> str:
    with open(path, "w") as f:
        f.write(f"SOURCES = {sources!r}\n\n{body}")
    return path


SCHEDULE = """
def weights(step, total_steps):
    if step < total_steps // 2:
        return {"web": 0.7, "code": 0.25, "tiny": 0.05}
    return {"web": 0.2, "code": 0.5, "tiny": 0.3}
"""


def data_cfg(mix: str, **kw) -> dict:
    cfg = {"mix": mix, "seq_len": SEQ_LEN, "global_batch_size": 16, "micro_batch_size": 2,
           "seed": 3, "block_mb": BLOCK_MB, "window_blocks": 2, "fetch_threads": 4}
    return cfg | kw


def make_sources(tmp: str) -> dict[str, str]:
    # web: two files with ragged tails; tiny: 40 rows, wraps epochs fast
    make_source(f"{tmp}/web", 1, [SEQ_LEN * 300 + 5, SEQ_LEN * 213 + 11])
    make_source(f"{tmp}/code", 2, [SEQ_LEN * 257])
    make_source(f"{tmp}/tiny", 3, [SEQ_LEN * 40 + 3])
    return {"web": f"{tmp}/web", "code": f"{tmp}/code", "tiny": f"{tmp}/tiny"}


def run(loader: MixtureLoader, n: int) -> list[torch.Tensor]:
    return [next(loader)["input_ids"] for _ in range(n)]


def roundtrip(state: dict) -> dict:
    """through torch.save, as the checkpointer stores it."""
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


def test_allocate() -> None:
    rng = np.random.default_rng(0)
    credit = np.zeros(4)
    given = np.zeros(4)
    target = np.zeros(4)
    for _ in range(2000):
        w = rng.dirichlet(np.ones(4) * 0.3)
        w[3] = 1e-3  # a sliver, far below one row per step
        w /= w.sum()
        counts, credit = allocate(credit, w, 64)
        assert counts.sum() == 64 and (counts >= 0).all()
        given += counts
        target += w * 64
        assert np.all(np.abs(given - target) < 1 + 1e-9), (given, target)
    assert given[3] > 0, "a small weight must still get rows over time"
    try:
        normalize({"nope": 1.0}, ["a"], 0)
    except AssertionError:
        pass
    else:
        raise AssertionError("unknown source name must be rejected")
    print("ok  allocate: exact batch, carried rounding, no starvation")


def test_streams_disjoint(tmp: str) -> None:
    src = TokenSource(f"{tmp}/web", SEQ_LEN, BLOCK_MB, min_blocks=4)
    assert src.num_rows == 300 + 213
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(2)
    seen = []
    for rank in range(4):
        stream = SourceStream(src, "web", 3, rank, 4, 2,
                              lambda block: pool.submit(src.fetch, block))
        while stream.epoch == 0:
            seen.append(int(stream.take()["input_ids"][0]))
    pool.shutdown()
    assert len(seen) == len(set(seen)) == src.num_rows, "epoch 0 must cover each row exactly once"
    # rows are whole seq_len slices of the right file (no straddling the tail)
    starts = {1 * 10**8 + r * SEQ_LEN for r in range(300)}
    starts |= {1 * 10**8 + (300 * SEQ_LEN + 5) + r * SEQ_LEN for r in range(213)}
    assert set(seen) == starts
    print("ok  streams: 4 ranks cover one epoch exactly once, disjointly")


def test_plan_and_ranks(mix: str, dp: int = 4, steps: int = 12) -> None:
    cfg = data_cfg(mix)
    loaders = [MixtureLoader(cfg, r, dp, total_steps=steps) for r in range(dp)]
    per_step = cfg["global_batch_size"] // (cfg["micro_batch_size"] * dp)
    credit = np.zeros(3)
    names = loaders[0].names
    for step in range(steps):
        batches = [next(ld) for ld in loaders for _ in range(per_step)]
        rows = torch.cat([b["input_ids"] for b in batches])
        ids = rows[:, 0].numpy() // 10**8
        # each row is labeled with its source's index in `names`
        source = torch.cat([b["source"] for b in batches]).numpy()
        assert (source == ids - 1).all(), (step, source, ids)
        got = np.array([(ids == k).sum() for k in (1, 2, 3)])
        w = normalize(loaders[0].mix.weights(step, steps), names, step)
        want, credit = allocate(credit, w, cfg["global_batch_size"])
        assert (got == want).all(), (step, got, want)
        assert len(set(rows[:, 0].tolist())) == len(rows), "no row twice within a step"
    epochs = loaders[0].epochs()
    assert list(epochs) == names and all(e >= 0 for e in epochs.values()), epochs
    for ld in loaders:
        ld.close()
    print("ok  plan: every step's global batch matches the schedule exactly across 4 ranks, "
          "rows labeled with their source")


def test_single_source(tmp: str, path: str) -> None:
    # a one-entry mix goes through the full planner and uses the same stream key
    mix = write_mix(f"{tmp}/single.py", {"data": path},
                    "def weights(step, total_steps): return {'data': 1}")
    for rank in range(2):
        reference = MixtureLoader(data_cfg(mix), rank, 2, 40)
        cfg = data_cfg(None, source=path)
        single = MixtureLoader(cfg, rank, 2, 40)
        for i in range(120):
            assert torch.equal(next(single)["input_ids"], next(reference)["input_ids"])
            if i in (0, 3, 18, 73, 104):
                state = roundtrip(single.state_dict())
                single.close()
                single = MixtureLoader(cfg, rank, 2, 40)
                single.load_state_dict(state)
        single.close()
        reference.close()


def test_mix_edit(tmp: str, sources: dict) -> None:
    path = f"{tmp}/edited.py"
    for weight in (1, 3):
        write_mix(path, sources, f"def weights(step, total_steps): return dict(web={weight}, code=1)")
        # timestamp-based bytecode caches can't distinguish these two edits
        os.utime(path, (1000000000, 1000000000))
        loader = MixtureLoader(data_cfg(path), 0, 1, 20)
        try:
            assert loader.weights(0)["web"] == weight / (weight + 1), loader.mix_text
        finally:
            loader.close()


def test_rolling(tmp: str) -> None:
    cfg = data_cfg(None, source=f"{tmp}/tiny", shuffle_buffer_rows=12)
    loader = MixtureLoader(cfg, 0, 1, 20)
    initial = roundtrip(loader.state_dict())
    first = run(loader, 20)
    ref = first + run(loader, 20)
    loader.close()
    expected = 3 * 10**8 + torch.arange(40) * SEQ_LEN
    for epoch in (first, ref[20:]):
        assert torch.equal(torch.cat(epoch)[:, 0].sort().values, expected)
    plain = MixtureLoader(cfg | {"shuffle_buffer_rows": 0}, 0, 1, 20)
    first_window = set(torch.cat(run(plain, 8))[:, 0].tolist())
    plain.close()
    overlap = first_window & set(torch.cat(first[:8])[:, 0].tolist())
    assert 0 < len(overlap) < 16, "first window should mix with its successor"

    for cut in (0, 1, 2, 14, 17, 19, 20, 21):
        a = MixtureLoader(cfg, 0, 1, 20)
        a.load_state_dict(initial)
        run(a, cut)
        saved = a.state_dict()
        run(a, 6)  # asynchronous save must not observe later slot replacements
        a.close()
        b = MixtureLoader(cfg | {"prefetch_windows": 0, "fetch_threads": 1}, 0, 1, 20)
        b.load_state_dict(roundtrip(saved))
        assert torch.equal(torch.cat(run(b, 40 - cut)), torch.cat(ref[cut:])), cut
        b.close()
    for capacity in (0, 13):
        b = MixtureLoader(cfg | {"shuffle_buffer_rows": capacity}, 0, 1, 20)
        with np.testing.assert_raises_regex(ValueError, "shuffle_buffer_rows"):
            b.load_state_dict(initial)
        b.close()
    print("ok  rolling: cross-window mixing, exact resume during refill and drain")


def test_resume(mix: str, total: int = 90, buffer_rows: int = 0) -> None:
    cfg = data_cfg(mix, shuffle_buffer_rows=buffer_rows)
    ref_loader = MixtureLoader(cfg, 1, 2, total_steps=20)
    ref = run(ref_loader, total)
    ref_loader.close()
    per_step = cfg["global_batch_size"] // (cfg["micro_batch_size"] * 2)
    # mid-step and on a step boundary; past tiny's epoch wrap
    for cut in (1, per_step, 3 * per_step + 1, 61):
        a = MixtureLoader(cfg, 1, 2, total_steps=20)
        head = run(a, cut)
        state = roundtrip(a.state_dict())
        a.close()
        b = MixtureLoader(cfg, 1, 2, total_steps=20)
        b.load_state_dict(state)
        tail = run(b, total - cut)
        b.close()
        for i, (x, y) in enumerate(zip(head + tail, ref, strict=True)):
            assert torch.equal(x, y), f"cut {cut}: batch {i} differs after resume"
    print("ok  resume: identical batches resuming mid-step, at a boundary, after an epoch wrap")


def test_replay_identity(tmp: str) -> None:
    path = f"{tmp}/replay"
    make_source(path, 4, [SEQ_LEN * 300])
    cfg = data_cfg(None, source=path)
    a = MixtureLoader(cfg, 0, 1, 20)
    next(a)
    state = roundtrip(a.state_dict())
    expected = run(a, 4)
    a.close()
    for override in (
        {"shuffle_buffer_rows": 12},
        {"window_blocks": 3},
        {"block_mb": BLOCK_MB * 2},
        {"source": {"path": path, "window_blocks": 3}},
    ):
        b = MixtureLoader(cfg | override, 0, 1, 20)
        try:
            b.load_state_dict(state)
        except ValueError as e:
            assert "exact replay changed" in str(e), e
            assert b.micro_index == 0, "validation must precede cursor restoration"
        else:
            raise AssertionError(f"accepted changed geometry: {override}")
        finally:
            b.close()
    damaged = copy.deepcopy(state)
    damaged["streams"]["data"].pop("replay")
    b = MixtureLoader(cfg, 0, 1, 20)
    try:
        b.load_state_dict(damaged)
    except ValueError as e:
        assert "missing replay metadata" in str(e)
    else:
        raise AssertionError("accepted a versioned state without replay identity")
    finally:
        b.close()
    legacy = copy.deepcopy(state)
    legacy.pop("version")
    legacy.pop("tokenizer_fingerprint")
    for stream in legacy["streams"].values():
        stream.pop("replay")
    b = MixtureLoader(cfg, 0, 1, 20)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        b.load_state_dict(legacy)
    assert any("legacy loader" in str(w.message) for w in seen)
    assert all(torch.equal(x, y) for x, y in zip(expected, run(b, 4), strict=True))
    b.close()
    file = f"{path}/000000.bin"
    stat = os.stat(file)
    with open(file, "r+b") as f:
        f.write(np.array([123], dtype=np.uint32).tobytes())
    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    b = MixtureLoader(cfg, 0, 1, 20)
    try:
        b.load_state_dict(state)
    except ValueError as e:
        assert "fingerprint" in str(e)
    else:
        raise AssertionError("accepted edited source contents")
    finally:
        b.close()
    print("ok  replay identity: geometry, source overrides, local edits, legacy replay")


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """serves a directory with Range support; fails each path's first GET with 503."""
    failed: set = set()

    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path not in RangeHandler.failed:
            RangeHandler.failed.add(self.path)
            self.send_error(503)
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
            lo, hi = int(lo), (int(hi) if hi else len(data) - 1)
            if self.path.endswith("?stale"):
                # cached first block instead of the requested second block
                lo, hi = 0, hi - lo
            body = data[lo:hi + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_http(tmp: str, local_mix: str) -> None:
    import torchure.dataloader.shards as shards
    shards.time.sleep = lambda s: None  # no backoff waits in the test
    handler = functools.partial(RangeHandler, directory=tmp)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        try:
            Reader(base).read("web/000000.bin?stale", 16, 16)
        except OSError as e:
            assert "Content-Range" in str(e), e
        else:
            raise AssertionError("accepted a different block of the same length")
        http_mix = write_mix(
            f"{tmp}/http_mix.py",
            {"web": f"{base}/web", "code": f"{base}/code", "tiny": f"{base}/tiny"},
            SCHEDULE,
        )
        a = MixtureLoader(data_cfg(local_mix), 0, 2, total_steps=20)
        b = MixtureLoader(data_cfg(http_mix), 0, 2, total_steps=20)
        for x, y in zip(run(a, 40), run(b, 40), strict=True):
            assert torch.equal(x, y)
        a.close()
        b.close()
    finally:
        server.shutdown()
    assert RangeHandler.failed, "the server never saw a request"
    print("ok  http: range reads (retrying a 503 on every file) match local reads")


def test_config(mix: str) -> None:
    base = os.path.join(ROOT, "configs/examples/qwen3_dense_climbmix.json")
    with tempfile.TemporaryDirectory() as tmp:
        both = os.path.join(tmp, "both.json")
        with open(both, "w") as f:
            json.dump({"base": base, "data": {"mix": mix}}, f)
        try:
            load_config(both)
        except ConfigError:
            pass
        else:
            raise AssertionError("source + mix together must be rejected")
        only = os.path.join(tmp, "only.json")
        with open(only, "w") as f:
            json.dump({"base": base, "data": {"mix": mix, "source": None}}, f)
        cfg = load_config(only)
        assert cfg["data"]["mix"] == mix and cfg["data"]["block_mb"] == 16
    print("ok  config: exactly one of data.source / data.mix")


def test_tokenizer_mismatch(mix: str) -> None:
    try:
        # a tokenizer object, so the loader doesn't fetch "other/tokenizer" from the hub
        MixtureLoader(data_cfg(mix, tokenizer="other/tokenizer"), 0, 1, total_steps=10,
                      tokenizer=object())
    except AssertionError as e:
        assert "tokenized with" in str(e)
    else:
        raise AssertionError("a source tokenized with another tokenizer must be rejected")
    print("ok  sources: tokenizer mismatch rejected")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sources = make_sources(tmp)
        mix = write_mix(f"{tmp}/mix.py", sources, SCHEDULE)
        test_allocate()
        test_streams_disjoint(tmp)
        test_plan_and_ranks(mix)
        test_resume(mix)
        test_resume(mix, buffer_rows=11)
        test_rolling(tmp)
        test_replay_identity(tmp)
        test_mix_edit(tmp, sources)
        test_single_source(tmp, sources["tiny"])
        cfg = data_cfg(mix)
        a = MixtureLoader(cfg, 0, 1, 20)
        a.reseed(103, step=12)
        rows = torch.cat(run(a, a.micro_per_step))[:, 0] // 10**8
        # step 12 is in the second phase: half of 16 rows from code
        assert (rows == 2).sum() == 8
        packed = next(a)
        assert packed["labels"] is packed["input_ids"]
        moved = move_batch(packed, "meta")
        assert moved["labels"] is moved["input_ids"]
        moved = move_batch({**packed, "labels": packed["labels"].clone()}, "meta")
        assert moved["labels"] is not moved["input_ids"]
        state = a.state_dict()
        b = MixtureLoader(cfg, 0, 1, 20)
        b.load_state_dict(state)
        for x, y in zip(run(a, 20), run(b, 20), strict=True):
            assert torch.equal(x, y)
        a.close()
        b.close()
        test_tokenizer_mismatch(mix)
        test_config(mix)
        test_http(tmp, mix)
    print("all mixture loader tests passed")


if __name__ == "__main__":
    main()
