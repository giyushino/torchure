"""
resuming the streaming loader on a different number of dp ranks
(MixtureLoader.load_states, torchure/dataloader/remesh.py). loaders only, no
training, cpu, no network.

a run on dp_old ranks is stopped at a step boundary with one prefetched
batch held per rank (as the trainer's checkpoint has it), resumed on dp_new
ranks, and compared with the uninterrupted run:

  - no (source, epoch, block, row) is ever yielded twice, and every epoch the
    ranks have left is complete: exactly the uninterrupted run's rows
  - each step's per-source row counts are the uninterrupted run's (the plan
    and its rounding credit are global)

    uv run tests/loader_remesh.py
"""

import collections
import copy
import io
import os
import random
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_sources import TOK, docs_for, write_jsonl  # noqa: E402
from mixture_loader import SCHEDULE, SEQ_LEN, make_sources, write_mix  # noqa: E402
from mixture_loader import BLOCK_MB as TOKEN_BLOCK_MB  # noqa: E402

from torchure.dataloader.mixture import MixtureLoader  # noqa: E402

GLOBAL = 24  # divides into micro batches of 2 on 1, 2, 3 and 4 ranks


def roundtrip(state: dict) -> dict:
    buf = io.BytesIO()
    torch.save(state, buf)
    buf.seek(0)
    return torch.load(buf, weights_only=False)


class Mesh:
    """the dp ranks' loaders of one run, stepped together, recording what they yield."""

    def __init__(self, cfg: dict, dp: int, total_steps: int, log: "Log", **kw):
        self.loaders = [MixtureLoader(cfg, r, dp, total_steps, pin_memory=False, **kw)
                        for r in range(dp)]
        self.log = log
        self.step_index = 0

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            counts = collections.Counter()
            for ld in self.loaders:
                for _ in range(ld.micro_per_step):
                    self.log.add(ld, next(ld), counts)
            self.log.steps.append(dict(counts))

    def hold(self) -> list[dict]:
        """each rank prefetches one batch nobody consumes, then saves, as the trainer does."""
        for ld in self.loaders:
            next(ld)
        return [roundtrip(ld.state_dict()) for ld in self.loaders]

    def left(self, name: str) -> int:
        """the first epoch of `name` some rank is still in."""
        return min(ld.streams[name].epoch for ld in self.loaders)

    def close(self) -> None:
        for ld in self.loaders:
            ld.close()


class Log:
    def __init__(self):
        self.seen = collections.Counter()   # (source, epoch, block, row) -> times yielded
        self.content = {}                   # (source, block, row) -> its tokens
        self.steps = []                     # per step: {source: rows}

    def add(self, loader: MixtureLoader, batch: dict, counts: collections.Counter) -> None:
        refs = loader.last_refs()
        at = collections.Counter()
        rows = batch["input_ids"]
        for i in range(len(rows)):
            name = loader.names[int(batch["source"][i])] if "source" in batch else loader.names[0]
            epoch, block, row = refs[name][at[name]]
            at[name] += 1
            counts[name] += 1
            self.seen[(name, epoch, block, row)] += 1
            tokens = tuple(rows[i].tolist())
            assert self.content.setdefault((name, block, row), tokens) == tokens, (
                "a (block, row) must always be the same tokens")
        assert all(at[name] == len(refs[name]) for name in refs)

    def epoch(self, name: str, epoch: int) -> set:
        return {(b, r) for (n, e, b, r) in self.seen if n == name and e == epoch}


def all_rows(loader: MixtureLoader, name: str) -> set:
    src = loader.sources[name]
    return {(b, r) for b, block in enumerate(src.blocks)
            for r in range(len(src.fetch(block)["input_ids"]))}


def check(cfg: dict, chain: list[tuple[int, int]], steps: int, label: str, held: bool = True,
          **kw) -> None:
    """chain: (dp size, steps to run on it) per leg; the last leg runs to `steps`."""
    total_steps = 60
    ref_log = Log()
    ref = Mesh(cfg, chain[0][0], total_steps, ref_log, **kw)
    ref.step(steps)
    names = ref.loaders[0].names
    want = {name: all_rows(ref.loaders[0], name) for name in names}
    assert all(ref.left(name) >= 1 for name in names), "run longer: epoch 0 must complete"
    ref.close()

    log = Log()
    done, states = 0, None
    for leg, (dp, n) in enumerate(chain):
        last = leg == len(chain) - 1
        mesh = Mesh(cfg | {"micro_batch_size": cfg["micro_batch_size"] * (2 if dp == 3 else 1)},
                    dp, total_steps, log, **kw)
        if states is not None:
            for ld in mesh.loaders:
                ld.load_states(states, held=held)
                assert ld.micro_index == done * ld.micro_per_step
        mesh.step(steps - done if last else n)
        done += n
        if not last:
            states = mesh.hold() if held else [roundtrip(ld.state_dict()) for ld in mesh.loaders]
            mesh.close()
    assert log.steps == ref_log.steps, f"{label}: per-step source counts changed"
    for run in (ref_log, log):
        twice = [k for k, n in run.seen.items() if n != 1]
        assert not twice, f"{label}: rows yielded twice within an epoch: {twice[:5]}"
    for name in names:
        complete = mesh.left(name)
        assert complete >= 1, f"{label}: {name} never finished epoch 0 after the resume"
        for epoch in range(complete):
            got = log.epoch(name, epoch)
            assert got == want[name], (
                f"{label}: {name} epoch {epoch}: {len(want[name] - got)} rows skipped, "
                f"{len(got - want[name])} unknown")
        assert log.epoch(name, 0) == ref_log.epoch(name, 0)
    for key, tokens in log.content.items():
        assert ref_log.content.get(key, tokens) == tokens
    mesh.close()


def test_exact_after_remesh(cfg: dict) -> None:
    """a state saved while the remainder is being read resumes bit-identically on the same mesh."""
    log = Log()
    a = Mesh(cfg, 2, 60, log)
    a.step(7)
    states = a.hold()
    a.close()
    b = Mesh(cfg, 4, 60, log)
    for ld in b.loaders:
        ld.load_states(states)
    b.step(2)
    saved = [roundtrip(ld.state_dict()) for ld in b.loaders]
    assert saved[0]["version"] == 2 and "deal" in saved[0]["streams"]["web"]
    ref = [[next(ld)["input_ids"] for _ in range(60)] for ld in b.loaders]
    b.close()
    c = Mesh(cfg, 4, 60, log)
    for ld, state, want in zip(c.loaders, saved, ref, strict=True):
        ld.load_state_dict(state)
        for x in want:
            assert torch.equal(next(ld)["input_ids"], x)
    c.close()
    print("ok  a state saved mid-remainder resumes to identical batches on the same mesh")


def test_refusals(cfg: dict) -> None:
    log = Log()
    a = Mesh(cfg, 2, 60, log)
    a.step(3)
    boundary = [roundtrip(ld.state_dict()) for ld in a.loaders]
    states = a.hold()
    a.close()
    b = MixtureLoader(cfg, 0, 4, 60, pin_memory=False)

    def refused(states, match, held=True, loader=b):
        try:
            loader.load_states(states, held=held)
        except ValueError as e:
            assert match in str(e), e
        else:
            raise AssertionError(f"accepted a state that should fail with {match!r}")

    # one batch past the boundary, read as if nothing were held: mid-step
    refused(states, "step boundary", held=False)
    refused(states[:1], "all 2 data ranks")
    refused(states[::-1], "rank order")
    old = copy.deepcopy(states)
    for state in old:
        del state["last"], state["dp_rank"]
    refused(old, "predates")
    old = copy.deepcopy(states)
    for state in old:
        for stream in state["streams"].values():
            stream.pop("sizes", None)
    refused(old, "window sizes")
    other = copy.deepcopy(states)
    other[1]["micro_index"] += 1
    refused(other, "differ in micro_index")
    geometry = MixtureLoader(cfg | {"window_blocks": 3}, 0, 4, 60, pin_memory=False)
    refused(states, "exact replay changed", loader=geometry)
    geometry.close()
    # nothing was restored by the refused attempts
    assert b.micro_index == 0
    b.load_states(boundary, held=False)
    assert b.micro_index == 3 * b.micro_per_step
    b.close()
    print("ok  refused: mid-step, missing ranks, pre-remesh checkpoints, changed geometry")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        sources = make_sources(tmp)
        mix = write_mix(f"{tmp}/mix.py", sources, SCHEDULE)
        tokens = {"mix": mix, "seq_len": SEQ_LEN, "global_batch_size": GLOBAL,
                  "micro_batch_size": 2, "seed": 3, "block_mb": TOKEN_BLOCK_MB,
                  "window_blocks": 2, "fetch_threads": 4}
        for buffer_rows in (0, 11):
            cfg = tokens | {"shuffle_buffer_rows": buffer_rows}
            for dp_new in (1, 3, 4):
                # step 9: mid-window everywhere; 41: `tiny` has wrapped, ranks in different epochs
                for cut in (9, 41):
                    check(cfg, [(2, cut), (dp_new, 0)], 130,
                          f"tokens buffer {buffer_rows} dp 2 -> {dp_new} at {cut}")
            check(cfg, [(4, 20), (1, 1), (3, 30), (2, 0)], 130,
                  f"tokens buffer {buffer_rows} dp 4 -> 1 -> 3 -> 2")
            check(cfg, [(2, 12), (4, 0)], 130, f"tokens buffer {buffer_rows} nothing held",
                  held=False)
            print(f"ok  token mix, shuffle buffer {buffer_rows}: dp 2 -> 1/3/4 and a chain of "
                  "meshes yield each epoch's rows exactly once, on schedule")
        test_exact_after_remesh(tokens)
        test_refusals(tokens)

        # raw text: rows per block are only known after tokenizing
        os.makedirs(f"{tmp}/jsonl")
        rng = random.Random(1)
        for f in range(3):
            write_jsonl(f"{tmp}/jsonl/{f}.jsonl", docs_for(f, 300, rng))
        raw = {"source": f"{tmp}/jsonl", "mix": None, "seq_len": 32, "global_batch_size": GLOBAL,
               "micro_batch_size": 2, "seed": 5, "block_mb": 4096 / 2**20, "window_blocks": 3,
               "prefetch_windows": 2, "fetch_threads": 4, "eos_token": "<|endoftext|>",
               "pad_token": "<|fim_pad|>"}
        for buffer_rows in (0, 23):
            cfg = raw | {"shuffle_buffer_rows": buffer_rows}
            for dp_new in (1, 4):
                check(cfg, [(2, 17), (dp_new, 0)], 260,
                      f"jsonl buffer {buffer_rows} dp 2 -> {dp_new}", tokenizer=TOK)
            print(f"ok  raw jsonl, shuffle buffer {buffer_rows}: dp 2 -> 1/4 yields each "
                  "epoch's rows exactly once")
    print("all loader remesh tests passed")


if __name__ == "__main__":
    main()
