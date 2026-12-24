"""
tensor-sharding helpers: even dim splits (`Shard`) and zero-padded uneven
splits (`padded_chunk`).

nothing here touches a process group: these are purely local shape / slice
calculations shared by fsdp, tp, ep and the checkpointer.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Shard:
    """
    the tensor is split evenly along tensor dim `dim` across a mesh axis; the
    rank at coordinate c holds chunk c (no padding; see `padded_chunk` for
    uneven splits).

    `dim` must be non-negative: Shard(-1) and Shard(1) would describe the
    same layout of a 2-d tensor yet compare unequal.
    """

    dim: int

    def __post_init__(self) -> None:
        assert isinstance(self.dim, int) and not isinstance(self.dim, bool), (
            f"Shard(dim) must be an int, got {type(self.dim).__name__}"
        )
        assert self.dim >= 0, (
            f"Shard({self.dim}): negative dims are rejected, because Shard(-1) and "
            "Shard(ndim-1) would be the same layout but compare unequal"
        )

    def __repr__(self) -> str:
        return f"Shard({self.dim})"

    def local_numel_along_dim(self, global_size: int, group_size: int) -> int:
        """size of this rank's chunk along `dim`, asserting even division."""
        assert global_size % group_size == 0, (
            f"cannot shard dim of size {global_size} across {group_size} ranks: "
            "not divisible, and Shard does not pad"
        )
        return global_size // group_size

    def local_shape(self, global_shape: tuple[int, ...], group_size: int) -> tuple[int, ...]:
        """the per-rank shape of a tensor whose global shape is `global_shape`."""
        assert self.dim < len(global_shape), (
            f"Shard({self.dim}) but the tensor has only {len(global_shape)} dims"
        )
        local = list(global_shape)
        local[self.dim] = self.local_numel_along_dim(global_shape[self.dim], group_size)
        return tuple(local)

    def local_slice(self, tensor: torch.Tensor, group_size: int, coord: int) -> torch.Tensor:
        """
        this rank's chunk of a full tensor (no comm).

        returns a VIEW: a caller that wants the full tensor freed must copy
        the chunk into storage of its own.
        """
        n = self.local_numel_along_dim(tensor.shape[self.dim], group_size)
        assert 0 <= coord < group_size, f"coord {coord} out of range for {group_size}"
        return tensor.narrow(self.dim, coord * n, n)


def padded_chunk(global_size: int, group_size: int, coord: int) -> tuple[int, int, int]:
    """
    the padded layout for a dim that need not divide evenly: every rank holds
    a chunk of `length = ceil(global / group)` rows so the collectives see
    equal sizes, of which only the first `valid` are real; the rest is zero
    padding. rank `coord` owns global rows [start, start + valid).

    returns (length, start, valid). trailing ranks may own fewer rows than
    `length`, or none. with even division this is exactly Shard's layout.
    used by fsdp and the checkpointer, which both know how to trim the padding.
    """
    assert 0 <= coord < group_size, f"coord {coord} out of range for {group_size}"
    length = -(-global_size // group_size)
    start = min(coord * length, global_size)
    valid = min(start + length, global_size) - start
    return length, start, valid
