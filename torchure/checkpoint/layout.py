"""Shard coordinates and tensor reconstruction, independent of storage and publication."""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
import torch.nn as nn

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
    axes     the mesh axis each shard axis runs over
    """

    counts: tuple[int, ...] = ()
    coords: tuple[int, ...] = ()
    splits: dict[int, Splits] = field(default_factory=dict)
    shapes: dict[int, tuple[int, ...]] = field(default_factory=dict)
    axes: tuple[str, ...] = ()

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
            tuple(axes),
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


def read_tensor(
    shards: Sequence[dict],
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
