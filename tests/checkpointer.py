"""
save -> load roundtrip for torchure/checkpoint/checkpointer.py.

exercises the layout the trainer writes (<run>/<step>/published/{model,optimizer,
scheduler,dataloader}.pt), then restores every component into freshly
built replicas and checks they match: params exact, optimizer moments
exact, scheduler position/lr exact, and the dataloader resumes from the
next unseen batch rather than batch 0.

also covers resume discovery: latest()/valid_step() must only surface
steps every rank has committed (its done-marker, or the legacy .complete),
so a run that died mid-checkpoint falls back to the last whole one instead
of loading a torn dir.

cpu-only, no gpu or dataset download needed:
    uv run tests/checkpointer.py
"""

import itertools
import os
import random
import shutil
import tempfile
import uuid
from unittest.mock import patch

import torch
import torch.nn as nn

from torchure.checkpoint.checkpointer import Checkpointer, ShardLayout
from torchure.checkpoint.layout import read_tensor
from torchure.optimizer.scheduler import WarmupStableDecayScheduler


def build_model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 8))


class CountingLoader:
    """a stateful loader in miniature: batches of consecutive ints, position in its state."""

    def __init__(self, n: int, batch_size: int):
        self.n, self.batch_size, self.pos = n, batch_size, 0

    def __iter__(self):
        return self

    def __next__(self) -> torch.Tensor:
        batch = torch.arange(self.pos, self.pos + self.batch_size) % self.n
        self.pos += self.batch_size
        return batch

    def state_dict(self) -> dict:
        return {"pos": self.pos}

    def load_state_dict(self, state: dict) -> None:
        self.pos = state["pos"]


def build_state(seed: int):
    model = build_model(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = WarmupStableDecayScheduler(
        optimizer, total_steps=100, warmup_ratio=0.1, decay_ratio=0.1
    )
    loader = CountingLoader(64, batch_size=4)
    return model, optimizer, scheduler, loader


def train_steps(model, optimizer, scheduler, n: int) -> None:
    torch.manual_seed(42)
    for _ in range(n):
        model(torch.randn(4, 8)).pow(2).mean().backward()
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()


def check_selective_load(tmp: str) -> None:
    ckpt = Checkpointer(os.path.join(tmp, "selective"))
    model = nn.Linear(3, 2, bias=False)
    key = id(model.weight)
    for i in range(8):
        model.weight.data.fill_(i)
        layout = ShardLayout((8,), (i,), {key: ((0, 0),)}, {key: (16, 3)})
        ckpt.save_model(model, 1, layout)
    ckpt.commit(1)
    model.weight.data.zero_()
    with patch.object(ckpt, "_load", wraps=ckpt._load) as load:
        ckpt.load_model(model, 1, layout)
        assert (model.weight == 7).all()
        assert [call.args[1] for call in load.call_args_list] == [
            "model_shard0.pt", "model_shard7.pt",
        ]


def check_layouts() -> None:
    """rebuild arbitrary target shards; derive the oracle by splitting real tensors."""
    rng = random.Random(42)

    def grid():
        counts = tuple(rng.randint(2, 4) for _ in range(rng.randrange(3)))
        dims = rng.sample([0, 1], len(counts))
        splits = tuple((i, dim) for i, dim in enumerate(dims) if rng.random() < 0.8)
        return counts, splits

    def pieces(full, counts, splits):
        for coords in itertools.product(*(range(n) for n in counts)):
            x = full
            for axis, dim in splits:
                width = -(-x.size(dim) // counts[axis])
                padding = list(x.shape)
                padding[dim] = width * counts[axis] - x.size(dim)
                x = torch.cat((x, x.new_zeros(padding)), dim).chunk(counts[axis], dim)[coords[axis]]
            yield coords, x

    for _ in range(200):
        rows, cols = rng.randint(1, 17), rng.randint(1, 11)
        full = torch.arange(1, rows * cols + 1).view(rows, cols)
        counts, splits = grid()
        saved = [{"p": x} for _, x in pieces(full, counts, splits)]
        target, want = grid()
        for coords, expected in pieces(full, target, want):
            result = read_tensor(saved, lambda s: s["p"], tuple(full.shape), splits,
                                 counts, want, ShardLayout(target, coords))
            assert torch.equal(result, expected), (full.shape, counts, splits, target, want, coords)


def check_no_decay() -> None:
    model = build_model(0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = WarmupStableDecayScheduler(optimizer, 4, warmup_ratio=0.5, decay_ratio=0)
    rates = []
    for _ in range(4):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates == [0.05, 0.1, 0.1, 0.1]
    assert scheduler.get_last_lr() == [0.1]


def check_optimizer_order(tmp: str) -> None:
    ckpt = Checkpointer(os.path.join(tmp, "order"))
    model = nn.ModuleDict({key: nn.Linear(2, 2) for key in ("a", "b")})
    optimizer = torch.optim.AdamW(model.parameters())
    for i, p in enumerate(model.parameters()):
        p.grad = torch.full_like(p, i + 1)
    optimizer.step()
    ckpt.save_optimizer(optimizer, 1, model=model)
    ckpt.commit(1)
    ckpt.wait()

    # same names and shapes, opposite registration order
    restored = nn.ModuleDict({key: nn.Linear(2, 2) for key in ("b", "a")})
    resumed = torch.optim.AdamW(restored.parameters())
    ckpt.load_optimizer(resumed, 1, model=restored)
    for name, p in restored.named_parameters():
        expected = optimizer.state[model.get_parameter(name)]
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(resumed.state[p][key], expected[key]), (name, key)


def check_roundtrip(tmp: str) -> None:
    ckpt = Checkpointer(os.path.join(tmp, "run"))
    step = 5

    # source state: a model trained a few steps + a partially consumed loader,
    # so every component has non-trivial state to roundtrip
    model, optimizer, scheduler, loader = build_state(seed=0)
    it = iter(loader)
    for _ in range(3):
        next(it)
    train_steps(model, optimizer, scheduler, step)

    ckpt.save_model(model, step)
    ckpt.save_optimizer(optimizer, step)
    ckpt.save_scheduler(scheduler, step)
    ckpt.save_dataloader(loader, step)

    torch.manual_seed(7)
    trainer_state = {
        "step": step, "cpu_rng": torch.get_rng_state(), "config": {"run_name": "test", "lr": 1e-3}
    }
    expected_draw = torch.randn(4)
    ckpt.save_trainer(trainer_state, step)
    ckpt.commit(step)

    # what the original loader would yield next; the restored one must match
    expected_next = next(it)

    # fresh replicas with deliberately different init, then restore
    model2, optimizer2, scheduler2, loader2 = build_state(seed=1)
    ckpt.load_model(model2, step)
    ckpt.load_optimizer(optimizer2, step)
    ckpt.load_scheduler(scheduler2, step)
    ckpt.load_dataloader(loader2, step)

    for (k1, v1), (k2, v2) in zip(
        model.state_dict().items(), model2.state_dict().items(), strict=True
    ):
        assert k1 == k2, f"state_dict key mismatch: {k1} vs {k2}"
        torch.testing.assert_close(v1, v2)

    s1, s2 = optimizer.state_dict(), optimizer2.state_dict()
    assert s1["param_groups"] == s2["param_groups"]
    for pid, st in s1["state"].items():
        for key, val in st.items():
            torch.testing.assert_close(val, s2["state"][pid][key])

    assert scheduler2.last_epoch == scheduler.last_epoch
    assert scheduler2.get_last_lr() == scheduler.get_last_lr()

    resumed_next = next(iter(loader2))
    torch.testing.assert_close(resumed_next, expected_next)

    # trainer state: a plain dict (step, rng, config snapshot), no
    # state_dict holder. cpu-only here; the trainer adds cuda_rng on
    # real runs. rng restore must reproduce the exact next draw.
    loaded = ckpt.load_trainer(step)
    assert loaded["step"] == step
    assert loaded["config"] == trainer_state["config"]
    torch.set_rng_state(loaded["cpu_rng"])
    torch.testing.assert_close(torch.randn(4), expected_draw)


def check_completion_marker(tmp: str) -> None:
    """
    a step dir exists from the moment its first file lands, so the dir
    alone proves nothing. each rank commits a marker after its last file --
    a step missing any rank's marker is one we died partway through, and
    resume discovery has to skip it.
    """
    ckpt = Checkpointer(os.path.join(tmp, "marker_run"))
    model, optimizer, scheduler, loader = build_state(seed=0)

    def write_all(step: int) -> None:
        ckpt.save_model(model, step)
        ckpt.save_optimizer(optimizer, step)
        ckpt.save_scheduler(scheduler, step)
        ckpt.save_dataloader(loader, step)

    assert ckpt.latest() is None, "empty run dir has nothing to resume from"

    # every file on disk but no marker: still not resumable. this is the
    # window between the last save and the marker write
    write_all(10)
    assert not ckpt.is_complete(10)
    assert ckpt.latest() is None, "unmarked step must not be picked up"
    assert ckpt.valid_step(10) is None

    ckpt.commit(10)
    assert ckpt.is_complete(10)
    assert ckpt.latest() == 10
    assert ckpt.valid_step(10) == 10

    # step 20 dies after model.pt -- the torn write the marker exists for.
    # auto-resume has to fall back to 10 rather than load a half-written 20
    ckpt.save_model(model, 20)
    assert not ckpt.is_complete(20)
    assert ckpt.latest() == 10, "torn newest step must fall back to the last complete one"
    # and naming the torn step explicitly must be refused, not honored
    assert ckpt.valid_step(20) is None, "explicit resume must reject a torn step too"

    # finishing 20 promotes it
    write_all(20)
    ckpt.commit(20)
    assert ckpt.latest() == 20
    assert ckpt.valid_step(20) == 20

    # marking an already-marked step is a no-op, not an error
    ckpt.commit(20)
    assert ckpt.latest() == 20

    # a step that was never written at all
    assert not ckpt.is_complete(30)
    assert ckpt.valid_step(30) is None

    # non-numeric entries in the run dir must not break the scan
    os.makedirs(os.path.join(tmp, "marker_run", "scratch"), exist_ok=True)
    assert ckpt.latest() == 20


def check_per_rank_markers(tmp: str) -> None:
    """a step is complete only once EVERY rank of the run has committed."""
    path = os.path.join(tmp, "rank_run")
    model, _, _, _ = build_state(seed=0)
    r0 = Checkpointer(path, rank=0, world_size=2)
    r1 = Checkpointer(path, rank=1, world_size=2)

    token = uuid.uuid4()
    for writer in (r0, r1):
        writer.begin(5, token)
    r0.save_model(model, 5)
    r0.commit(5)
    assert r0.latest() is None, "rank 1 hasn't committed; step must not be resumable"
    r1.save_rng({"cpu_rng": torch.get_rng_state()}, 5, dp_rank=1)
    r1.commit(5)
    assert r0.latest() == 5 and r1.latest() == 5

    # A different writer/layout must never reopen a published step.
    before = r0._load(5, "model.pt")
    try:
        Checkpointer(path).save_model(build_model(seed=3), 5)
    except FileExistsError:
        pass
    else:
        raise AssertionError("overwrote a complete checkpoint")
    torch.testing.assert_close(r0._load(5, "model.pt"), before)
    assert r0.latest() == 5

    # checkpoints written before per-rank markers carry a single .complete
    os.makedirs(os.path.join(path, "7"))
    open(os.path.join(path, "7", ".complete"), "w").close()
    assert r0.latest() == 7

    # per-dp-rank rng: each rank gets its own stream back, and a rank the
    # checkpoint has nothing for gets None rather than someone else's
    torch.manual_seed(11)
    state = torch.get_rng_state()
    expected = torch.randn(4)
    token = uuid.uuid4()
    for writer in (r0, r1):
        writer.begin(9, token)
    r1.save_rng({"cpu_rng": state}, 9, dp_rank=1)
    r1.commit(9)
    r0.commit(9)
    torch.set_rng_state(r1.load_rng(9, dp_rank=1)["cpu_rng"])
    torch.testing.assert_close(torch.randn(4), expected)
    assert r1.load_rng(9, dp_rank=3) is None


def check_async(tmp: str) -> None:
    """
    async save must write the state as it was at save time, not as it is when
    the background thread gets to it, and must not mark the step before then.
    """
    path = os.path.join(tmp, "async_run")
    ckpt = Checkpointer(path, async_save=True)
    model, optimizer, scheduler, loader = build_state(seed=0)
    train_steps(model, optimizer, scheduler, 3)
    want_model = {k: v.clone() for k, v in model.state_dict().items()}
    want_moments = {
        i: st["exp_avg"].clone() for i, st in optimizer.state_dict()["state"].items()
    }

    ckpt.save_model(model, 3)
    ckpt.save_optimizer(optimizer, 3)
    ckpt.save_scheduler(scheduler, 3)
    ckpt.save_dataloader(loader, 3)
    assert not os.path.exists(os.path.join(ckpt._staging, "model.pt")), (
        "async save_* must only snapshot; nothing is written before commit"
    )
    assert ckpt.latest() is None
    ckpt.commit(3)
    # training carries on, mutating params and adam state in place, while
    # (or before) the writer thread runs
    train_steps(model, optimizer, scheduler, 3)
    ckpt.wait()
    assert ckpt.latest() == 3

    model2, optimizer2, scheduler2, _ = build_state(seed=1)
    ckpt.load_model(model2, 3)
    ckpt.load_optimizer(optimizer2, 3)
    for k, v in model2.state_dict().items():
        assert torch.equal(v, want_model[k]), f"{k}: async save captured later state"
    for i, st in optimizer2.state_dict()["state"].items():
        assert torch.equal(st["exp_avg"], want_moments[i]), "adam state captured late"

    # a failed background write surfaces on the next wait(), not silently,
    # and leaves the step unmarked
    ckpt.save_model(model, 4)
    os.makedirs(os.path.join(ckpt._staging, "model.pt"))  # the write target is a dir
    ckpt.commit(4)
    try:
        ckpt.wait()
    except RuntimeError:
        pass
    else:
        raise AssertionError("failed async save did not raise from wait()")
    assert ckpt.latest() == 3


def check_interrupted_retry(tmp: str, async_save: bool) -> None:
    """A legacy torn save, a second torn attempt, then a successful retry."""
    path = os.path.join(tmp, f"retry_{async_save}")
    root = os.path.join(path, "12")
    os.makedirs(root)
    # The exact old on-disk layout: both shards landed but one marker didn't.
    for i in range(2):
        torch.save({"weight": torch.tensor([[1. + i]])}, os.path.join(root, f"model_shard{i}.pt"))
    with open(os.path.join(root, "model_shards.json"), "w") as f:
        f.write('{"counts":[2],"splits":{"weight":[[0,0]]},"shapes":{"weight":[2,1]}}')
    open(os.path.join(root, ".done0of2"), "w").close()
    torch.save({"old_rng": True}, os.path.join(root, "rng_dp0.pt"))
    reader = Checkpointer(path)
    assert reader.latest() is None

    # One rank completes a new sharded attempt. Its other rank's delayed
    # commit below must not close the independent retry's marker set.
    a0, a1 = (Checkpointer(path, i, 2, async_save) for i in range(2))
    attempt = uuid.uuid4()
    for i, writer in enumerate((a0, a1)):
        writer.begin(12, attempt)
        shard = nn.Linear(1, 1, bias=False)
        shard.weight.data.fill_(i + 3.)
        key = id(shard.weight)
        writer.save_model(shard, 12, ShardLayout((2,), (i,), {key: ((0, 0),)}, {key: (2, 1)}))
    a0.commit(12)
    a0.wait()

    b0, b1 = (Checkpointer(path, i, 2, async_save) for i in range(2))
    retry = uuid.uuid4()
    b0.begin(12, retry)
    b1.begin(12, retry)
    model = nn.Linear(1, 2, bias=False)
    model.weight.data.fill_(9.)
    b0.save_model(model, 12)  # replicated model; rank one only commits
    b1.commit(12)
    b1.wait()
    assert reader.valid_step(12) is None
    try:
        reader.load_model(model, 12)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("read from an incomplete attempt")
    b0.commit(12)
    b0.wait()
    assert reader.latest() == 12
    assert reader.load_rng(12, 0) is None  # optional components must not fall back to stale files
    reloaded = nn.Linear(1, 2, bias=False)
    reader.load_model(reloaded, 12)
    torch.testing.assert_close(reloaded.weight, model.weight)

    # An older attempt finishes late. It cannot replace the winner.
    try:
        a1.commit(12)
        a1.wait()
    except (RuntimeError, FileExistsError) as exc:
        assert isinstance(exc.__cause__ if async_save else exc, FileExistsError)
    else:
        raise AssertionError("a late attempt replaced the published one")
    reader.load_model(reloaded, 12)
    torch.testing.assert_close(reloaded.weight, model.weight)

    # A different-world retry also ignores the legacy shard index and files.
    other_root = os.path.join(path, "13")
    os.mkdir(other_root)
    for name in ("model_shards.json", "model_shard0.pt", "model_shard1.pt", ".done0of2"):
        shutil.copyfile(os.path.join(root, name), os.path.join(other_root, name))
    single = Checkpointer(path, async_save=async_save)
    single.save_model(model, 13)
    single.commit(13)
    single.wait()
    reader.load_model(reloaded, 13)
    torch.testing.assert_close(reloaded.weight, model.weight)

    # Unmodified legacy readers' inputs: a fully committed flat sharded step.
    legacy = os.path.join(path, "14")
    os.mkdir(legacy)
    for name in os.listdir(other_root):
        if os.path.isfile(os.path.join(other_root, name)):
            shutil.copyfile(os.path.join(other_root, name), os.path.join(legacy, name))
    open(os.path.join(legacy, ".done1of2"), "w").close()
    reader.load_model(reloaded, 14)
    torch.testing.assert_close(reloaded.weight, torch.tensor([[1.], [2.]]))


def check_prune(tmp: str) -> None:
    """prune keeps the newest N complete steps, incomplete dirs and `keep`."""
    path = os.path.join(tmp, "prune_run")
    model, _, _, _ = build_state(seed=0)
    r0 = Checkpointer(path, rank=0, world_size=2)
    r1 = Checkpointer(path, rank=1, world_size=2)
    for step in (10, 20, 30, 40):
        token = uuid.uuid4()
        r0.begin(step, token)
        r0.save_model(model, step)
        r0.commit(step)
        if step != 20:  # rank 1 never finishes step 20
            r1.begin(step, token)
            r1.commit(step)
    assert sorted(r0._steps()) == [10, 30, 40]

    # the step about to be written is never deleted, complete or not
    assert r0.prune(2, keep=(10,)) == []
    assert r0.prune(2) == [10]
    left = sorted(os.listdir(path))
    assert left == ["20", "30", "40"], f"incomplete step 20 must survive, got {left}"
    assert r0.prune(2) == [] and r0.latest() == 40
    assert r0.prune(1) == [30] and r0.latest() == 40


def check_async_staging_and_prune(tmp: str) -> None:
    """
    async staging must deduplicate tied weights (shared storage), reuse host
    buffers across saves, trim unused buffers on shape changes, keep distinct
    views of the same storage separate, and run keep_last_n pruning in the
    background writer without blocking commit().
    """
    # 1. Tied weights share storage in async model.pt (matching sync torch.save).
    tied_path = os.path.join(tmp, "tied_async")
    tied = nn.Module()
    tied.emb = nn.Embedding(512, 64)
    tied.head = nn.Linear(64, 512, bias=False)
    tied.head.weight = tied.emb.weight
    ckpt = Checkpointer(tied_path, async_save=True)
    ckpt.save_model(tied, 1)
    ckpt.commit(1)
    ckpt.wait()
    loaded = ckpt._load(1, "model.pt")
    assert loaded["emb.weight"].untyped_storage().data_ptr() == loaded["head.weight"].untyped_storage().data_ptr()
    assert torch.equal(loaded["emb.weight"], tied.emb.weight)

    # 2. Buffer reuse across consecutive saves + trim on shape change + close().
    ptrs1 = [t.data_ptr() for t in ckpt._pool._in_use]
    assert len(ptrs1) == 1, f"tied weight should stage once, got {len(ptrs1)} buffers"
    tied.emb.weight.data.add_(1.0)
    want_step2 = tied.emb.weight.clone()
    ckpt.save_model(tied, 2)
    ptrs2 = [t.data_ptr() for t in ckpt._pool._in_use]
    assert ptrs2 == ptrs1, "second save must reuse the staging buffer instead of reallocating"
    ckpt.commit(2)
    tied.emb.weight.data.add_(10.0)
    ckpt.wait()
    assert torch.equal(ckpt._load(2, "model.pt")["emb.weight"], want_step2)

    # Different views of the same storage (offset/transpose) must not alias.
    base = torch.arange(24, dtype=torch.float32).view(4, 6)
    views = {"top": base[:2], "bot": base[2:], "trans": base.t()}
    ckpt.save_trainer(views, 3)
    ckpt.commit(3)
    ckpt.wait()
    # The old (512, 64) buffer was not used at step 3 and must have been trimmed.
    assert ckpt._pool._free == {}
    got_views = ckpt.load_trainer(3)
    for k, v in views.items():
        assert torch.equal(got_views[k], v), f"view {k} corrupted"

    ckpt.close()
    assert ckpt._pool._free == {} and ckpt._pool._in_use == []

    # 3. Background prune via commit(step, keep_last_n=...) on rank 0.
    for async_save in (False, True):
        ppath = os.path.join(tmp, f"commit_prune_{async_save}")
        model, _, _, _ = build_state(seed=0)
        r0 = Checkpointer(ppath, rank=0, world_size=2, async_save=async_save)
        r1 = Checkpointer(ppath, rank=1, world_size=2, async_save=async_save)
        for step in (10, 20, 30, 40):
            token = uuid.uuid4()
            r0.begin(step, token)
            r0.save_model(model, step)
            r0.commit(step, keep_last_n=2)
            r1.begin(step, token)
            r1.commit(step)
            r0.wait()
            r1.wait()
        # Before publishing 40, prune kept {20, 30}; publishing 40 leaves {20, 30, 40}.
        assert sorted(r0._steps()) == [20, 30, 40], f"got {sorted(r0._steps())}"
        assert sorted(os.listdir(ppath)) == ["20", "30", "40"]

        # Invalid keep_last_n fails immediately on commit, not inside the background thread.
        r0.begin(50, uuid.uuid4())
        try:
            r0.commit(50, keep_last_n=0)
        except AssertionError:
            pass
        else:
            raise AssertionError("commit(keep_last_n=0) must assert")
        r0.close()
        r1.close()


def check_inference_load(tmp: str) -> None:
    """the inference loader finds a run under checkpointing.dir and loads it."""
    from torchure.inference import common

    config = {"run_name": "infer_run", "checkpointing": {"dir": tmp}}
    model = build_model(seed=0)
    ckpt = Checkpointer(os.path.join(tmp, "infer_run"))
    ckpt.save_model(model, 7)
    ckpt.commit(7)

    fresh = build_model(seed=1)
    # stand in for the tokenizer download and the model registry
    real = common.load_tokenizer, common.build_model
    common.load_tokenizer = lambda name: None
    common.build_model = lambda name, cfg: fresh
    try:
        config |= {"data": {"tokenizer": "x"}, "model": {"name": "x", "config": {}}}
        loaded, _ = common.load_model_and_tokenizer(config, 7, "cpu")
    finally:
        common.load_tokenizer, common.build_model = real
    for (name, p), (_, q) in zip(
        model.named_parameters(), loaded.named_parameters(), strict=True
    ):
        assert torch.equal(p, q), f"{name} differs after the inference load"

    # What export and inference both call: reconstruct an unpartitioned model
    # without knowing the original stage count, or needing a trainer object.
    token = uuid.uuid4()
    for rank, index in enumerate((0, 2)):
        stage = nn.Module()
        stage.add_module(str(index), model[index])
        writer = Checkpointer(ckpt.checkpoint_save_path, rank, 2, part=f"pp{rank}_")
        writer.begin(8, token)
        writer.save_model(stage, 8)
        writer.commit(8)
    loaded = build_model(seed=3)
    ckpt.load_model(loaded, 8)
    torch.testing.assert_close(loaded.state_dict(), model.state_dict())


def main() -> None:
    check_layouts()
    tmp = tempfile.mkdtemp(prefix="torchure_ckpt_test_")
    try:
        check_roundtrip(tmp)
        check_selective_load(tmp)
        check_optimizer_order(tmp)
        check_no_decay()
        check_completion_marker(tmp)
        check_per_rank_markers(tmp)
        check_async(tmp)
        for async_save in (False, True):
            check_interrupted_retry(tmp, async_save)
        check_prune(tmp)
        check_async_staging_and_prune(tmp)
        check_inference_load(tmp)
        print("all checkpointer checks passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
