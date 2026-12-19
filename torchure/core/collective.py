"""
mesh-aware collective wrappers over torch.distributed. the only module that
calls torch.distributed comm ops directly.

https://www.aleksagordic.com/blog/collective-operations
https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html

- callers pass (tensor, mesh, dim_name), never a ProcessGroup.
- async_op=True returns (tensor, work); don't read the tensor until work.wait().
- all_reduce / broadcast are in place and return the input. the others
  return a new tensor.
- op is a string so "avg" can be emulated on gloo (no ReduceOp.AVG): divide
  locally first, then "sum". pre-dividing means no fixup after an async wait.
- no autograd. if tp needs these inside compiled blocks, swap the internals
  to torch.distributed._functional_collectives behind the same signatures.

tests: uv run tests/collective.py  (gloo/cpu, no gpus needed)

┌────────────────┬───────────────────┬─────────────────────────────────────────┐
│   collective   │   per-rank size   │                   why                   │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ all_reduce     │ same (in place)   │ combines values, doesn't move ownership │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ broadcast      │ same (in place)   │ overwrites with src's values            │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ all_gather     │ × g               │ you keep yours and gain everyone else's │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ reduce_scatter │ ÷ g               │ everything combined, you keep one shard │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ all_to_all     │ same (new tensor) │ trade, row-for-row — a transpose        │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ ring_send_recv │ same (new tensor) │ one chunk out, one chunk in             │
├────────────────┼───────────────────┼─────────────────────────────────────────┤
│ send_recv      │ same (in place)   │ directed p2p: one out and/or one in     │
└────────────────┴───────────────────┴─────────────────────────────────────────┘
"""

from typing import Literal, Protocol

import torch
import torch.distributed as dist

ReduceOpName = Literal["sum", "avg", "max", "min"]

_OPS = {
    "sum": dist.ReduceOp.SUM,
    "avg": dist.ReduceOp.AVG,
    "max": dist.ReduceOp.MAX,
    "min": dist.ReduceOp.MIN,
}


class MeshLike(Protocol):
    """what collectives need from core/mesh.py (or any test stand-in)."""

    def size(self, dim: str) -> int:
        """number of ranks along `dim`."""
        ...

    def get_group(self, dim: str) -> dist.ProcessGroup:
        """the ProcessGroup this rank belongs to along `dim`."""
        ...

    def coordinate(self, dim: str) -> int:
        """this rank's index within its `dim` group, in [0, size(dim))."""
        ...


def _check_output(output_tensor: torch.Tensor, like: torch.Tensor, shape: tuple, dim: int) -> None:
    """a caller-provided destination buffer must already be in the collective's layout."""
    assert dim == 0, (
        f"a caller-provided output_tensor needs the gather/scatter dim to be 0, got {dim}: "
        "the buffer is in stacked-along-0 layout, not the returned view's layout"
    )
    assert tuple(output_tensor.shape) == shape, (
        f"output_tensor shape {tuple(output_tensor.shape)} != expected {shape}"
    )
    assert output_tensor.dtype == like.dtype, (
        f"output_tensor dtype {output_tensor.dtype} != input dtype {like.dtype}"
    )
    assert output_tensor.device == like.device, (
        f"output_tensor device {output_tensor.device} != input device {like.device}"
    )
    assert output_tensor.is_contiguous(), "output_tensor must be contiguous"


def all_reduce(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    op: ReduceOpName = "sum",
    *,
    async_op: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dist.Work]:
    """
    reduce `tensor` across the `dim` group, in place; every rank in the group
    ends up with the same reduced values. returns the input tensor.
    """
    group = mesh.get_group(dim)
    if op == "avg" and dist.get_backend(group) != "nccl":
        tensor /= mesh.size(dim)
        op = "sum"

    work = dist.all_reduce(tensor, _OPS[op], group=group, async_op=async_op)
    return (tensor, work) if async_op else tensor


def broadcast(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    src: int = 0,
    *,
    async_op: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dist.Work]:
    """
    copy `tensor` from coordinate `src` within the dim group (not a global
    rank) to every rank in the group, in place.
    """
    group = mesh.get_group(dim)
    work = dist.broadcast(tensor, src=None, group=group, async_op=async_op, group_src=src)
    return (tensor, work) if async_op else tensor


def all_gather(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    gather_dim: int = 0,
    *,
    async_op: bool = False,
    output_tensor: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dist.Work]:
    """
    gather every rank's `tensor` and concatenate along `gather_dim`, ordered
    by coordinate. out.shape[gather_dim] == tensor.shape[gather_dim] * size.
    all ranks get the same result.

    `output_tensor` lets the caller own a reusable destination buffer (fsdp2's
    per-unit unshard buffer); the result aliases it. only for gather_dim == 0.
    """
    group = mesh.get_group(dim)
    group_size = mesh.size(dim)
    input_tensor = tensor.movedim(gather_dim, 0).contiguous()
    expected_shape = (group_size * input_tensor.size(0), *input_tensor.size()[1:])

    if output_tensor is None:
        output_tensor = torch.empty(expected_shape, dtype=tensor.dtype, device=tensor.device)
    else:
        _check_output(output_tensor, tensor, expected_shape, gather_dim)

    work = dist.all_gather_single(
        output_tensor=output_tensor, input_tensor=input_tensor, group=group, async_op=async_op
    )
    out = output_tensor.movedim(0, gather_dim)
    return (out, work) if async_op else out


def reduce_scatter(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    op: ReduceOpName = "sum",
    scatter_dim: int = 0,
    *,
    async_op: bool = False,
    output_tensor: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, dist.Work]:
    """
    reduce across the group, then each rank keeps only its coordinate-th
    shard along `scatter_dim`. returns a new tensor of shape
    tensor.shape with shape[scatter_dim] // size.

    the defining identity (tested): for any x,
        all_gather(reduce_scatter(x)) == all_reduce(x)
    which is exactly fsdp's decomposition.

    requires shape[scatter_dim] % size == 0 (no padding).
    """
    group = mesh.get_group(dim)
    group_size = mesh.size(dim)
    assert tensor.shape[scatter_dim] % group_size == 0, (
        f"shape[{scatter_dim}]={tensor.shape[scatter_dim]} not divisible by "
        f"group size {group_size}"
    )

    # gloo avg emulation. must happen before .contiguous() (which may copy),
    # and out of place: unlike all_reduce, the input must not be mutated
    if op == "avg" and dist.get_backend(group) != "nccl":
        tensor = tensor / group_size
        op = "sum"

    input_tensor = tensor.movedim(scatter_dim, 0).contiguous()
    expected_shape = (input_tensor.size(0) // group_size, *input_tensor.size()[1:])
    if output_tensor is None:
        output_tensor = torch.empty(expected_shape, dtype=tensor.dtype, device=tensor.device)
    else:
        _check_output(output_tensor, tensor, expected_shape, scatter_dim)

    work = dist.reduce_scatter_single(
        output=output_tensor, input=input_tensor, op=_OPS[op], group=group, async_op=async_op
    )
    out = output_tensor.movedim(0, scatter_dim)
    return (out, work) if async_op else out


def all_to_all(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    split_dim: int = 0,
    concat_dim: int = 0,
    *,
    input_splits: list[int] | None = None,
    output_splits: list[int] | None = None,
    async_op: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dist.Work]:
    """
    split `tensor` into size equal chunks along `split_dim`; chunk j is sent
    to coordinate j; the size received chunks (ordered by sender coordinate)
    are concatenated along `concat_dim`. returns a new tensor.

    uneven (expert parallel's token dispatch): pass `input_splits`, the rows
    of dim 0 this rank sends to each coordinate, and `output_splits`, the
    rows it receives from each. both are needed, and every pair of ranks
    must agree (my input_splits[j] == j's output_splits[me]), so the ranks
    exchange their counts first. rows only: split_dim == concat_dim == 0.

    async_op is for the uneven form only (the even one still has to
    reassemble its output after the wait).
    """
    group = mesh.get_group(dim)
    group_size = mesh.size(dim)
    assert not async_op or input_splits is not None, "the even all_to_all is sync-only"
    if input_splits is not None or output_splits is not None:
        assert input_splits is not None and output_splits is not None, (
            "uneven all_to_all needs both input_splits and output_splits"
        )
        assert split_dim == 0 and concat_dim == 0, "uneven all_to_all moves rows of dim 0"
        assert len(input_splits) == len(output_splits) == group_size
        assert sum(input_splits) == tensor.shape[0], (
            f"input_splits {input_splits} don't add up to {tensor.shape[0]} rows"
        )
        input_tensor = tensor.contiguous()
        output_tensor = torch.empty(
            (sum(output_splits), *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device
        )
        work = dist.all_to_all_single(
            output=output_tensor, input=input_tensor,
            output_split_sizes=output_splits, input_split_sizes=input_splits, group=group,
            async_op=async_op,
        )
        return (output_tensor, work) if async_op else output_tensor
    assert tensor.shape[split_dim] % group_size == 0
    input_tensor = tensor.movedim(split_dim, 0).contiguous()
    output_tensor = torch.empty_like(input_tensor)
    dist.all_to_all_single(output=output_tensor, input=input_tensor, group=group)
    chunks = [c.movedim(0, split_dim) for c in output_tensor.chunk(group_size, dim=0)]
    return torch.cat(chunks, dim=concat_dim)


class _P2PWork:
    """the requests of one batched send/recv, waited together like a dist.Work."""

    def __init__(self, reqs, after=None):
        self._reqs = reqs
        # run once the requests are done (see _host_p2p)
        self._after = after

    def wait(self) -> None:
        for req in self._reqs:
            req.wait()
        if self._after is not None:
            self._after()
            self._after = None


def _host_p2p(group, tensor: torch.Tensor) -> bool:
    """
    gloo's send / recv take host memory only (its collectives copy cuda
    tensors themselves, its p2p ops don't). so on gloo a cuda tensor goes
    through a cpu copy: slow, but gloo + cuda is only ever a smoke test of
    several ranks on one gpu.
    """
    return tensor.is_cuda and dist.get_backend(group) != "nccl"


def ring_send_recv(
    tensor: torch.Tensor,
    mesh: MeshLike,
    dim: str,
    *,
    async_op: bool = False,
    output_tensor: torch.Tensor | None = None,
    shift: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, "dist.Work | _P2PWork"]:
    """
    simultaneously send `tensor` to coordinate+shift and receive from
    coordinate-shift (mod size) along `dim`. returns the received tensor (same
    shape/dtype as the input): `output_tensor` if given (must be contiguous),
    else newly allocated. shift=-1 turns the ring the other way (the backward
    of a shift=1 pass: context parallel).

    async_op=True returns (recv, work). until work.wait() the recv tensor is
    garbage and the sent tensor must stay alive and unmodified.
    """
    group = mesh.get_group(dim)
    group_size = mesh.size(dim)
    coord = mesh.coordinate(dim)
    if group_size == 1:
        # backends don't support send/recv to self
        out = tensor.clone() if output_tensor is None else output_tensor.copy_(tensor)
        return (out, _P2PWork([])) if async_op else out

    # P2POp wants global ranks
    dst = dist.get_global_rank(group, (coord + shift) % group_size)
    src = dist.get_global_rank(group, (coord - shift) % group_size)

    send_tensor = tensor.contiguous()
    if output_tensor is None:
        recv_tensor = torch.empty_like(send_tensor)
    else:
        assert output_tensor.shape == send_tensor.shape and output_tensor.dtype == send_tensor.dtype
        assert output_tensor.is_contiguous(), "output_tensor must be contiguous"
        recv_tensor = output_tensor
    wire_send, wire_recv, after = send_tensor, recv_tensor, None
    if _host_p2p(group, send_tensor):
        wire_send, wire_recv = send_tensor.cpu(), torch.empty_like(recv_tensor, device="cpu")

        def after() -> None:
            # no_grad: the buffer may already be an autograd output (context
            # parallel's ring), and a recorded copy_ would cut its history
            with torch.no_grad():
                recv_tensor.copy_(wire_recv)

    # batched: blocking send-then-recv on every rank would deadlock
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, wire_send, dst, group=group),
            dist.P2POp(dist.irecv, wire_recv, src, group=group),
        ]
    )
    work = _P2PWork(reqs, after)
    if async_op:
        return recv_tensor, work
    work.wait()
    return recv_tensor


def send_recv(
    mesh: MeshLike,
    dim: str,
    *,
    send: torch.Tensor | None = None,
    dst: int | None = None,
    recv: torch.Tensor | None = None,
    src: int | None = None,
) -> None:
    """
    directed p2p along `dim`: send `send` to coordinate `dst` and/or receive
    into `recv` (in place, must be contiguous) from coordinate `src`, as ONE
    batched op that returns when both are done. coordinates, not global ranks.

    the peer must issue the matching halves: a send here needs a recv of the
    same shape and dtype there. when two neighbours each have something for
    the other, both must pass send and recv in the same call -- two separate
    blocking calls deadlock (pipeline parallel's send-forward/recv-backward).
    """
    group = mesh.get_group(dim)
    coord = mesh.coordinate(dim)
    ops = []
    wire_recv = recv
    if send is not None:
        assert dst is not None and dst != coord, f"send needs a peer coordinate, got {dst}"
        send = send.contiguous()
        if _host_p2p(group, send):
            send = send.cpu()
        ops.append(dist.P2POp(dist.isend, send, dist.get_global_rank(group, dst), group=group))
    if recv is not None:
        assert src is not None and src != coord, f"recv needs a peer coordinate, got {src}"
        assert recv.is_contiguous(), "recv buffer must be contiguous"
        if _host_p2p(group, recv):
            wire_recv = torch.empty_like(recv, device="cpu")
        ops.append(dist.P2POp(dist.irecv, wire_recv, dist.get_global_rank(group, src), group=group))
    assert ops, "send_recv needs a send, a recv or both"
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    if wire_recv is not recv:
        with torch.no_grad():
            recv.copy_(wire_recv)


def barrier(mesh: MeshLike | None = None, dim: str | None = None) -> None:
    """
    block until all ranks arrive (all ranks of the dim group; the whole
    world if mesh is None).
    """
    dist.barrier(group=None if mesh is None else mesh.get_group(dim))


def broadcast_string(value: str) -> str:
    """Share rank zero's string with the whole world (checkpoint setup)."""
    values = [value]
    dist.broadcast_object_list(values, src=0)
    return values[0]
