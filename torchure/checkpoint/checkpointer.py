"""
checkpointing: checkpoints/<run>/<step>/published/ with one torch.save file per
component. load_* applies state in place onto a freshly built trainer.

model and optimizer state may be sharded. a `ShardLayout` says how THIS run
lays params out; with the default (unsharded) layout the files are plain
`model.pt` / `optimizer.pt`.

sharded save: a layout has one or more shard AXES (fsdp's dp_shard, tensor
parallel's tp, expert parallel's ep), and the ranks form a grid over them.
the rank at grid cell k (row-major) writes its local state_dict as is, to
`model_shard{k}.pt` / `optimizer_shard{k}.pt`. cell 0 also writes
`{model,optimizer}_shards.json`: the grid, each tensor's unsharded shape,
and its `splits` -- which axes cut it, along which tensor dim, outermost
first. a tensor an axis doesn't cut is replicated along that axis and read
from coordinate 0. uneven shards are stored as fsdp holds them, zero-padded
to equal length; the recorded shape says where the real rows end.

resharding load: every saved piece is a BOX of the full tensor, so a
checkpoint saved on any grid (including the unsharded one) loads onto any
current layout, by copying the overlap of each saved box with the box this
rank wants. files are opened with mmap, so each rank reads only the byte
ranges it owns and no rank materializes the full model.

optimizer state follows its param: a state tensor shaped like the param
(adam's exp_avg / exp_avg_sq) is sharded the same way; anything else (the
`step` counter) is replicated.

pipeline parallel: the stages hold different params, so each is its own
checkpoint in the same step dir (`part="pp{stage}_"` prefixes its model and
optimizer files). a stage's state_dict is a subset of the full model's, under
the same names, so a checkpoint saved with one stage count loads onto
another (or onto none): pass load_* the `parts` it was saved with, and each
tensor is read from whichever part holds it. optimizer state is keyed by
position, which differs between stages, so save_optimizer also records each
param's names (`param_names`); a checkpoint without them only resumes onto
the stage count it was saved with.

completion: ranks agree on a fresh attempt at the start of a save. `commit`
writes each rank's marker after its last file. Once all markers are present,
the attempt directory is atomically renamed to `published`. No collective
runs in the async writer. Completed legacy flat directories still load.
`prune(keep_last_n)` deletes older complete checkpoints.

async (`async_save=True`): save_* snapshot state to cpu and return; commit()
hands the snapshot to a background thread that writes the files and then the
marker, while training continues. at most one save is in flight: begin() and
wait() block on the previous one and re-raise anything it failed with. call
wait() before exiting.
"""
import copy
import errno
import itertools
import json
import math
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from torchure.core.collective import broadcast_string
from torchure.core.placement import padded_chunk


Splits = tuple[tuple[int, int], ...]   # ((shard axis index, tensor dim), ...) outermost first


@dataclass(frozen=True)
class ShardLayout:
    """
    how the current run shards params. the default is the unsharded layout.

    counts   number of shards along each shard axis
    coords   this rank's cell in that grid
    splits   id(param) -> the (axis, tensor dim) cuts applied to it, outermost
             first. sharded params only
    shapes   id(param) -> its unsharded shape (a local shard may be padded).
             sharded params only
    """

    counts: tuple[int, ...] = ()
    coords: tuple[int, ...] = ()
    splits: dict[int, Splits] = field(default_factory=dict)
    shapes: dict[int, tuple[int, ...]] = field(default_factory=dict)

    @property
    def num_shards(self) -> int:
        return math.prod(self.counts)

    @property
    def index(self) -> int:
        """this rank's cell, row-major: which shard file it writes."""
        return _flat(self.coords, self.counts)

    @classmethod
    def of(cls, model: nn.Module, parallel, mesh, tp=None, ep=None) -> "ShardLayout":
        """
        the layout `model` has on this rank under a data-parallel strategy
        (DDP / FSDP) plus, optionally, tensor and/or expert parallel. each
        strategy exposes `shard_dims`, `shard_dim_of` and `full_shape_of`. tp
        and ep cut first: fsdp shards whatever they left on the rank.
        """
        sources = [s for s in (tp, ep, parallel) if s is not None and s.shard_dims]
        if not sources:
            return cls()
        for source in sources:
            assert len(source.shard_dims) == 1, (
                f"one shard axis per strategy supported, got {source.shard_dims}"
            )
        axes = [source.shard_dims[0] for source in sources]
        splits, shapes = {}, {}
        for param in model.parameters():
            cuts, shape = [], None
            for axis, source in enumerate(sources):
                dim = source.shard_dim_of(param)
                if dim is None:
                    continue
                cuts.append((axis, dim))
                if shape is None:
                    # the outermost strategy that cuts it saw it whole
                    shape = tuple(source.full_shape_of(param))
            if cuts:
                splits[id(param)] = tuple(cuts)
                shapes[id(param)] = shape
        return cls(
            tuple(mesh.size(a) for a in axes),
            tuple(mesh.coordinate(a) for a in axes),
            splits,
            shapes,
        )


UNSHARDED = ShardLayout()


def _flat(coords, counts) -> int:
    """row-major index of grid cell `coords` in a grid of `counts`."""
    index = 0
    for coord, count in zip(coords, counts, strict=True):
        index = index * count + coord
    return index


def _box(shape, splits, counts, coords) -> tuple[list[int], list[int], list[int]]:
    """
    the part of a tensor of `shape` held at grid cell `coords`: per tensor
    dim, (first index, number of real entries, stored length). the stored
    length exceeds the real one where the innermost cut pads.
    """
    lo, size, stored = [0] * len(shape), list(shape), list(shape)
    for axis, dim in splits:
        length, start, valid = padded_chunk(size[dim], counts[axis], coords[axis])
        lo[dim] += start
        size[dim] = valid
        stored[dim] = length
    return lo, size, stored


def _index(start: list[int], stop: list[int], origin: list[int]) -> tuple[slice, ...]:
    """the global range [start, stop) as an index into a box that begins at `origin`."""
    return tuple(slice(a - o, b - o) for a, b, o in zip(start, stop, origin, strict=True))


def _read(
    shards: list[dict],
    pick,
    shape: tuple[int, ...],
    saved_splits: Splits,
    saved_counts: tuple[int, ...],
    want_splits: Splits,
    layout: ShardLayout,
) -> torch.Tensor:
    """
    this rank's box of one tensor (the whole tensor when `want_splits` is
    empty), assembled from its saved pieces and zero-padded to the stored
    length. `pick(shard)` fetches the tensor from one saved shard file.

    always returns an owning copy: the inputs are mmap views, and a view
    handed to load_state_dict's deepcopy would drag its whole backing
    storage along.
    """
    want_lo, want_size, want_stored = _box(shape, want_splits, layout.counts, layout.coords)
    cut_axes = {axis for axis, _ in saved_splits}
    # along an axis that doesn't cut this tensor every cell holds the same
    # copy; read coordinate 0
    cells = itertools.product(
        *(range(n) if axis in cut_axes else (0,) for axis, n in enumerate(saved_counts))
    )
    out = None
    for cell in cells:
        lo, size, _ = _box(shape, saved_splits, saved_counts, cell)
        # intersection of the saved box and the wanted one, in global indices
        start = [max(a, b) for a, b in zip(lo, want_lo, strict=True)]
        stop = [
            min(a + n, b + m)
            for a, n, b, m in zip(lo, size, want_lo, want_size, strict=True)
        ]
        if any(b <= a for a, b in zip(start, stop, strict=True)):
            continue
        piece = pick(shards[_flat(cell, saved_counts)])
        src = piece[_index(start, stop, lo)]
        if list(src.shape) == want_stored:
            # one saved piece covers the whole box
            return src.clone()
        if out is None:
            out = piece.new_zeros(want_stored)
        out[_index(start, stop, want_lo)] = src
    if out is None:
        # this rank's box is all padding
        out = pick(shards[0]).new_zeros(want_stored)
    return out


def _legacy_meta(meta: dict, shards: list[dict], pick_of) -> dict:
    """
    convert the old single-axis metadata (`num_shards`, `dims`, optional
    `sizes`) to the current form. `pick_of(name, key)` fetches a tensor
    from a shard.
    """
    out = {"counts": [meta["num_shards"]], "splits": {}, "shapes": {}}
    if any(isinstance(v, dict) for v in meta["dims"].values()):
        out["followers"] = {}
    for name, dims in meta["dims"].items():
        keys = dims if isinstance(dims, dict) else {None: dims}
        dim = next(iter(keys.values()))
        sample = [pick_of(name, next(iter(keys)))(shard) for shard in shards]
        shape = list(sample[0].shape)
        # no size recorded: written before padding existed, so nothing is padded
        shape[dim] = meta.get("sizes", {}).get(name, sum(p.shape[dim] for p in sample))
        out["splits"][name] = [[0, dim]]
        out["shapes"][name] = shape
        if isinstance(dims, dict):
            out["followers"][name] = list(dims)
    return out


def _param_names(model: nn.Module, params: list[nn.Parameter]) -> list[list[str]]:
    """every state_dict name of each of `params` (a tied weight has two), in order."""
    names: dict[int, list[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(param), []).append(name)
    return [names.get(id(param), []) for param in params]


def _snapshot(obj, memo=None):
    """a cpu copy of `obj` that later training steps can't mutate."""
    if memo is None:
        memo = {}
    if torch.is_tensor(obj):
        if id(obj) not in memo:
            memo[id(obj)] = obj.detach().to("cpu", copy=True)
        return memo[id(obj)]
    if isinstance(obj, dict):
        return {k: _snapshot(v, memo) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_snapshot(v, memo) for v in obj)
    return copy.deepcopy(obj)


_DONE = re.compile(r"^\.done(\d+)of(\d+)$")


class Checkpointer:
    def __init__(
        self,
        checkpoint_save_path: str,
        rank: int = 0,
        world_size: int = 1,
        async_save: bool = False,
        part: str = "",
    ):
        # prefix of this rank's model / optimizer files. pipeline parallel:
        # each stage holds different params, so each writes its own set
        # ("pp1_model.pt", ...)
        self.part = part
        self.checkpoint_save_path = checkpoint_save_path
        self.rank = rank
        self.world_size = world_size
        self.async_save = async_save
        os.makedirs(self.checkpoint_save_path, exist_ok=True)
        self._begun: int | None = None               # step whose files are being written
        self._staging: str | None = None
        self._queue: list[tuple[str, object]] = []   # async: (path, snapshot) not yet written
        self._thread: threading.Thread | None = None  # async: the save in flight
        self._error: BaseException | None = None      # async: what the last save died of

    def latest(self) -> int | None:
        """the newest complete step, or None."""
        return max(self._steps(), default=None)

    def valid_step(self, step: int) -> int | None:
        """`step` if it is a complete checkpoint, else None."""
        return step if step in self._steps() else None

    def _steps(self) -> list[int]:
        return [
            int(d) for d in os.listdir(self.checkpoint_save_path)
            if d.isdigit() and self.is_complete(int(d))
        ]

    def prune(self, keep_last_n: int, keep: tuple[int, ...] = ()) -> list[int]:
        """
        delete all but the newest `keep_last_n` COMPLETE checkpoints and return
        the steps deleted. steps in `keep` are left alone, and so are incomplete
        step dirs (one may be another rank's save in flight). call from one
        rank only.
        """
        assert keep_last_n >= 1, "prune would delete every checkpoint"
        steps = sorted(self._steps())
        doomed = [s for s in steps[:-keep_last_n] if s not in keep]
        for step in doomed:
            shutil.rmtree(self._root(step))
        return doomed

    def _root(self, step: int) -> str:
        return os.path.join(self.checkpoint_save_path, str(step))

    def _step_dir(self, step: int) -> str:
        """Readers only see a published attempt, or a complete legacy checkpoint."""
        root = self._root(step)
        published = os.path.join(root, "published")
        if os.path.isdir(published):
            return published
        if self._legacy_complete(root):
            return root
        raise FileNotFoundError(f"no complete checkpoint at {root}")

    def begin(self, step: int, attempt: uuid.UUID | None = None) -> None:
        """Start a fresh save on all ranks, including ranks with no payload.

        By default rank zero broadcasts a new UUID. Callers coordinating ranks
        themselves may supply the same fresh UUID on every rank instead.
        """
        if self._begun is not None:
            raise RuntimeError(f"commit checkpoint {self._begun} before starting {step}")
        self.wait()
        token = (attempt or uuid.uuid4()).hex
        if attempt is None and self.world_size > 1:
            token = broadcast_string(token)
        if self.is_complete(step):
            raise FileExistsError(f"checkpoint {self._root(step)} is already complete; use a new run directory")
        staging = os.path.join(self._root(step), f".attempt-{token}")
        os.makedirs(staging, exist_ok=True)
        self._staging = staging
        self._begun = step

    def _write_dir(self, step: int) -> str:
        if self._begun != step:
            if self.world_size != 1:
                raise RuntimeError(f"call begin({step}) on all ranks before saving or committing")
            self.begin(step)
        assert self._staging is not None
        return self._staging

    def _put(self, state, step: int, name: str) -> None:
        """Write within this attempt: now, or at commit() when async."""
        path = os.path.join(self._write_dir(step), name)
        if self.async_save:
            self._queue.append((path, _snapshot(state)))
        else:
            torch.save(state, path)

    def _save(self, obj, step: int, name: str) -> None:
        self._put(obj.state_dict(), step, name)

    def commit(self, step: int) -> None:
        """
        mark `step` as saved by this rank, once all its files are on disk.
        async: start the background write and return.
        """
        if self._begun is None and self.is_complete(step):
            return
        staging = self._write_dir(step)
        self._staging = None
        self._begun = None
        if not self.async_save:
            self._publish_if_ready(step, staging)
            return
        jobs, self._queue = self._queue, []

        def write() -> None:
            try:
                for path, state in jobs:
                    torch.save(state, path)
                self._publish_if_ready(step, staging)
            except BaseException as e:  # noqa: BLE001
                self._error = e

        # not a daemon: a save that has started finishes even if training dies
        self._thread = threading.Thread(target=write, name=f"ckpt-{step}")
        self._thread.start()

    def _publish_if_ready(self, step: int, staging: str) -> None:
        marker = f".done{self.rank}of{self.world_size}"
        open(os.path.join(staging, marker), "w").close()
        published = os.path.join(self._root(step), "published")
        try:
            entries = set(os.listdir(staging))
            if all(f".done{r}of{self.world_size}" in entries for r in range(self.world_size)):
                # A published directory is nonempty, so rename cannot replace
                # it even if two independent attempts finish simultaneously.
                os.rename(staging, published)
        except FileNotFoundError:
            if not os.path.isdir(published):
                raise
            # Another rank published this same attempt after our marker landed.
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            raise FileExistsError(f"another attempt already published checkpoint {step}") from exc

    def wait(self) -> None:
        """block until the in-flight async save is on disk; raise if it failed."""
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError("async checkpoint save failed") from error

    def _load(self, step: int, name: str, weights_only: bool = True, mmap: bool = False):
        # cpu: load_state_dict copies into the existing tensors anyway
        return torch.load(
            os.path.join(self._step_dir(step), name),
            map_location="cpu",
            weights_only=weights_only,
            mmap=mmap,
        )

    def _save_shard(
        self, state: dict, step: int, stem: str, layout: ShardLayout, meta: dict
    ) -> None:
        """this rank's shard of `state`, plus the metadata if it is cell 0."""
        if layout.num_shards == 1:
            self._put(state, step, f"{stem}.pt")
            return
        self._put(state, step, f"{stem}_shard{layout.index}.pt")
        if layout.index == 0:
            # tiny, so written inline even when async; the marker gates it
            meta = {"counts": list(layout.counts), **meta}
            with open(os.path.join(self._staging, f"{stem}_shards.json"), "w") as f:
                json.dump(meta, f, indent=1)

    def _load_shards(self, step: int, stem: str, pick_of) -> tuple[list[dict], dict]:
        """
        every shard's saved state (mmapped), and the saved metadata.
        `pick_of` is only needed to upgrade legacy metadata (see _legacy_meta).
        """
        meta_path = os.path.join(self._step_dir(step), f"{stem}_shards.json")
        if not os.path.exists(meta_path):
            # saved unsharded: one file, nothing cut
            unsharded = {"counts": [], "splits": {}, "shapes": {}}
            return [self._load(step, f"{stem}.pt", mmap=True)], unsharded
        with open(meta_path) as f:
            meta = json.load(f)
        count = meta["num_shards"] if "num_shards" in meta else math.prod(meta["counts"])
        shards = [self._load(step, f"{stem}_shard{k}.pt", mmap=True) for k in range(count)]
        if "num_shards" in meta:
            meta = _legacy_meta(meta, shards, pick_of)
        return shards, meta

    def save_model(self, model: nn.Module, step: int, layout: ShardLayout = UNSHARDED) -> None:
        # remove_duplicate=False: a tied weight is two state_dict keys
        named = [
            (name, p)
            for name, p in model.named_parameters(remove_duplicate=False)
            if id(p) in layout.splits
        ]
        meta = {
            "splits": {name: layout.splits[id(p)] for name, p in named},
            "shapes": {name: layout.shapes[id(p)] for name, p in named},
        }
        self._save_shard(model.state_dict(), step, f"{self.part}model", layout, meta)

    def save_optimizer(
        self, optimizer: torch.optim.Optimizer, step: int, layout: ShardLayout = UNSHARDED,
        model: nn.Module | None = None,
    ) -> None:
        """`model`: the optimizer's model, to record each param's names (see load_optimizer)."""
        state = optimizer.state_dict()
        # state_dict keys per-param state by position across the param groups
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if model is not None:
            state["param_names"] = _param_names(model, params)
        # followers: the state tensors shaped like their param, sharded with it
        meta: dict = {"splits": {}, "shapes": {}, "followers": {}}
        for idx, param_state in state["state"].items():
            param = params[idx]
            if id(param) not in layout.splits:
                continue
            followers = [
                key for key, value in param_state.items()
                if torch.is_tensor(value) and value.shape == param.shape
            ]
            if followers:
                meta["splits"][str(idx)] = layout.splits[id(param)]
                meta["shapes"][str(idx)] = layout.shapes[id(param)]
                meta["followers"][str(idx)] = followers
        self._save_shard(state, step, f"{self.part}optimizer", layout, meta)

    def save_scheduler(self, scheduler: torch.optim.lr_scheduler.LRScheduler, step: int) -> None:
        self._save(scheduler, step, "scheduler.pt")

    def save_dataloader(self, dataloader, step: int, dp_rank: int = 0) -> None:
        self._save(dataloader, step, f"dataloader_dp{dp_rank}.pt")

    def save_trainer(self, state: dict, step: int) -> None:
        # already a plain dict, so it bypasses _save
        self._put(state, step, "trainer.pt")

    def save_rng(self, state: dict, step: int, dp_rank: int = 0) -> None:
        self._put(state, step, f"rng_dp{dp_rank}.pt")

    def save_prefetcher(self, state: dict, step: int, dp_rank: int = 0) -> None:
        self._put(state, step, f"prefetcher_dp{dp_rank}.pt")

    def _load_if_saved(self, step: int, name: str) -> dict | None:
        if not os.path.exists(os.path.join(self._step_dir(step), name)):
            return None
        return self._load(step, name)

    def load_prefetcher(self, step: int, dp_rank: int = 0) -> dict | None:
        """the batch this dp rank had prefetched but not consumed, if saved."""
        return self._load_if_saved(step, f"prefetcher_dp{dp_rank}.pt")

    def load_rng(self, step: int, dp_rank: int = 0) -> dict | None:
        """this dp rank's rng state, or None if the checkpoint has none for it."""
        return self._load_if_saved(step, f"rng_dp{dp_rank}.pt")

    def load_trainer(self, step: int) -> dict:
        return self._load(step, "trainer.pt")

    def load_model(
        self, model: nn.Module, step: int, layout: ShardLayout = UNSHARDED,
        parts: list[str] | None = None,
    ) -> None:
        """
        parts: the part prefixes the checkpoint was saved with, when they are
        not this checkpointer's own (a different pipeline stage count). each
        of the model's tensors is then read from the part that holds it.
        """
        pick_of = lambda name, key: (lambda shard: shard[name])  # noqa: E731
        want = {
            name: layout.splits[id(p)]
            for name, p in model.named_parameters(remove_duplicate=False)
            if id(p) in layout.splits
        }
        if parts is None and not self.part:
            parts = self.parts_for(step, stages=1)
        if parts is None:
            shards, meta = self._load_shards(step, f"{self.part}model", pick_of)
            sources = dict.fromkeys(shards[0], (shards, meta))
        else:
            saved = [self._load_shards(step, f"{part}model", pick_of) for part in parts]
            sources = {}
            for name in model.state_dict():
                holders = [(shards, meta) for shards, meta in saved if name in shards[0]]
                assert holders, f"{name} is in no part ({parts}) of the checkpoint at step {step}"
                sources[name] = holders[0]
        state = {}
        for name, (shards, meta) in sources.items():
            state[name] = _read(
                shards,
                lambda shard, name=name: shard[name],
                tuple(meta["shapes"].get(name, shards[0][name].shape)),
                tuple(map(tuple, meta["splits"].get(name, ()))),
                tuple(meta["counts"]),
                want.get(name, ()),
                layout,
            )
        model.load_state_dict(state)

    def parts_for(self, step: int, stages: int) -> list[str] | None:
        """Part prefixes for a layout change; None when the stage layout matches."""
        saved = sorted({
            int(m[1]) for name in os.listdir(self._step_dir(step))
            if (m := re.fullmatch(r"pp(\d+)_model(?:_shard0)?\.pt", name))
        })
        if saved and saved != list(range(len(saved))):
            raise ValueError(f"incomplete pipeline stage list at checkpoint {step}: {saved}")
        if (len(saved) or 1) == stages:
            return None
        return [f"pp{i}_" for i in saved] or [""]

    def _read_param_state(
        self, shards: list[dict], meta: dict, idx: int, param: nn.Parameter, layout: ShardLayout
    ) -> dict:
        """the saved optimizer state at position `idx`, laid out for `param` on this rank."""
        want = layout.splits.get(id(param), ())
        # the param's unsharded shape, to spot state that follows it when
        # the checkpoint itself was saved unsharded
        full_shape = tuple(layout.shapes.get(id(param), param.shape))
        followers = meta.get("followers", {}).get(str(idx), ())
        out = {}
        for key, value in shards[0]["state"][idx].items():
            if not torch.is_tensor(value):
                out[key] = value
                continue
            if key in followers:
                # saved sharded, alongside its param
                shape = tuple(meta["shapes"][str(idx)])
                saved_splits = tuple(map(tuple, meta["splits"][str(idx)]))
                follows = True
            else:
                # saved whole: it follows the param if it has its shape
                shape, saved_splits = tuple(value.shape), ()
                follows = shape == full_shape
            out[key] = _read(
                shards,
                lambda shard, idx=idx, key=key: shard["state"][idx][key],
                shape,
                saved_splits,
                tuple(meta["counts"]),
                want if follows else (),
                layout,
            )
        return out

    def load_optimizer(
        self, optimizer: torch.optim.Optimizer, step: int, layout: ShardLayout = UNSHARDED,
        parts: list[str] | None = None, model: nn.Module | None = None,
    ) -> None:
        """
        parts: as for load_model. positions differ between parts, so each
        param's state is found by name: needs `model` (the optimizer's) and a
        checkpoint whose save_optimizer was given one.
        """
        pick_of = lambda idx, key: (lambda shard: shard["state"][int(idx)][key])  # noqa: E731
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if parts is None:
            shards, meta = self._load_shards(step, f"{self.part}optimizer", pick_of)
            names = shards[0].get("param_names")
            # even within a stage, registration order can change. only rely
            # on positions when names agree or aren't available (legacy).
            if model is None or not names or not all(names) or names == _param_names(model, params):
                state = {
                    idx: self._read_param_state(shards, meta, idx, params[idx], layout)
                    for idx in shards[0]["state"]
                }
                optimizer.load_state_dict(
                    {"state": state, "param_groups": shards[0]["param_groups"]}
                )
                return
            saved = [(shards, meta)]
        else:
            assert model is not None, "loading optimizer state across parts needs the model"
            saved = [self._load_shards(step, f"{part}optimizer", pick_of) for part in parts]
        # a param's name -> where its state was saved
        where: dict[str, tuple[list[dict], dict, int]] = {}
        for shards, meta in saved:
            assert "param_names" in shards[0], (
                f"the checkpoint at step {step} was saved before optimizer state recorded "
                "param names: it resumes only onto the pipeline stage count it was saved with"
            )
            for idx, names in enumerate(shards[0]["param_names"]):
                for name in names:
                    where.setdefault(name, (shards, meta, idx))
        state = {}
        for idx, names in enumerate(_param_names(model, params)):
            found = next((where[name] for name in names if name in where), None)
            assert found is not None, f"no optimizer state for {names} in parts {parts}"
            shards, meta, saved_idx = found
            # absent: the param had not been stepped yet
            if saved_idx in shards[0]["state"]:
                state[idx] = self._read_param_state(shards, meta, saved_idx, params[idx], layout)
        # this optimizer's groups (its own param positions), the saved hparams
        groups = optimizer.state_dict()["param_groups"]
        for group, saved_group in zip(groups, saved[0][0][0]["param_groups"], strict=True):
            group.update({k: v for k, v in saved_group.items() if k != "params"})
        optimizer.load_state_dict({"state": state, "param_groups": groups})

    def load_scheduler(self, scheduler: torch.optim.lr_scheduler.LRScheduler, step: int) -> None:
        scheduler.load_state_dict(self._load(step, "scheduler.pt"))

    def load_dataloader(self, dataloader, step: int, dp_rank: int = 0) -> None:
        # weights_only rejects the hf dataset state; we wrote this file ourselves
        dataloader.load_state_dict(
            self._load(step, f"dataloader_dp{dp_rank}.pt", weights_only=False)
        )

    def is_complete(self, step: int) -> bool:
        """every rank of the run that wrote `step` has committed it."""
        root = self._root(step)
        return os.path.isdir(os.path.join(root, "published")) or self._legacy_complete(root)

    @staticmethod
    def _legacy_complete(step_dir: str) -> bool:
        if not os.path.isdir(step_dir):
            return False
        entries = os.listdir(step_dir)
        if ".complete" in entries:  # legacy single marker
            return True
        done: dict[int, set[int]] = {}
        for entry in entries:
            m = _DONE.match(entry)
            if m:
                done.setdefault(int(m.group(2)), set()).add(int(m.group(1)))
        return any(ranks == set(range(world)) for world, ranks in done.items())
