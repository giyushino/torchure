"""
fsdp2: every param is sharded along dim 0 (`Shard(0)`) over `dp_shard` and
gathered only while its unit computes. hsdp when `replicate_dim` is set too.

a param keeps ONE nn.Parameter; its `.data` is swapped between the fp32
shard (what the optimizer sees) and a gathered full buffer (forward and
backward). so a tied weight stays tied, grad hooks register once, and the
optimizer always sees a plain tensor.

units: the caller passes the submodules to gather and free together (for a
transformer, its blocks); fsdp never looks at the model's attribute names.
each unit goes through:

    forward-pre    all_gather; prefetch next unit
    forward-post   reshard (storage resize to 0, not a dropped ref)
    backward-pre   re-gather; prefetch previous unit
    post-backward  reduce_scatter grads -> sharded fp32, reshard

unit 0 is the root: every param NOT inside a passed unit (embed, final norm,
head). it stays gathered from forward until its backward, because code
outside `model.forward` may still read those weights (the fused loss reads
the head weight).

- flat per-unit buffers: params of one unit sharing a dtype are packed into
  one contiguous flat buffer per all_gather and per reduce_scatter (one
  collective per dtype instead of one per param); on the first microbatch
  each sharded grad views the reduce_scatter output directly. under hsdp,
  a dedicated `_hsdp_stream` chains the `dp_replicate` all_reduce right
  after the `dp_shard` reduce_scatter.
- grad accumulation: grads are reduce-scattered every microbatch, so
  `requires_sync` is ignored. holding full grads across an accumulation step
  would give back the memory fsdp exists to save.
- uneven shards: a param whose dim 0 doesn't divide by the shard count is
  zero-padded to ceil(rows / shards) rows per rank. padding rows get zero
  grads, so they stay zero.
- meta init: a model on the `meta` device is materialized as this rank's
  shards only, never the full weights (see FSDP).
- activation checkpointing re-runs a unit's forward inside its backward.
  the forward hooks skip that re-run: resharding there would free weights
  the backward is about to read.
- pipeline parallel runs several forwards of a stage before their
  backwards. forwards and backwards of different microbatches may
  interleave freely (weights don't change within a step, so a re-gather
  restores what a saved graph expects), given `prepare_backward()` before
  each backward.
- missing grads: a unit reduces its grads once every param has one. a param
  that gets none (an moe expert no token picked) is reduced as zeros once
  the backward has moved on, so the unit never waits forever and every rank
  still issues the same collectives in the same order.

- flat per-unit buffers: a unit's params sharing a gather dtype travel in one
  all_gather, and those sharing (reduce_dtype, replicate_dim) travel in one
  reduce_scatter (and one hsdp all_reduce), packed/unpacked with foreach ops.
- hsdp chaining stream: on cuda with `replicate_dim`, a side stream waits for
  each unit's `reduce_scatter` and launches its `dp_replicate` `all_reduce`
  immediately without stalling the compute stream or waiting a full unit.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from torchure.core.collective import (
    MeshLike,
    all_gather,
    all_reduce,
    broadcast,
    reduce_scatter,
)
from torchure.core.meta import materialize
from torchure.core.placement import padded_chunk

# unit lifecycle states
_FREE = "free"            # params point at shards; buffer storage is 0 bytes
_GATHERING = "gathering"  # all_gathers launched, not yet waited
_UNSHARDED = "unsharded"  # params point at the full buffers


def _free_storage(t: torch.Tensor) -> None:
    """
    release a buffer's memory while keeping the tensor object and shape.

    dropping the python reference is not enough: activations saved for
    backward keep the weight tensor alive. resizing the storage frees it, and
    keeps the same tensor object (and so the same compile guard) every step.
    """
    t.untyped_storage().resize_(0)


def _alloc_storage(t: torch.Tensor) -> None:
    nbytes = t.numel() * t.element_size()
    if t.untyped_storage().size() != nbytes:
        t.untyped_storage().resize_(nbytes)


@dataclass
class _ParamState:
    name: str
    param: nn.Parameter
    sharded: torch.Tensor           # fp32 Shard(0) master; param.data when free
    unsharded: torch.Tensor         # compute-dtype gathered buffer (incl. padding); storage 0 when free
    full: torch.Tensor              # view of `unsharded` without the padding; param.data when gathered
    full_shape: tuple[int, ...]     # the param's true unsharded shape
    valid: int                      # rows of `sharded` this rank owns; the rest is padding
    replicate_dim: str | None = None  # mesh axis its replicas (hsdp) are averaged over
    sharded_grad: torch.Tensor | None = None


@dataclass
class _GatherGroup:
    """params of one unit sharing a gather dtype, gathered in one flat buffer."""

    dtype: torch.dtype
    params: list[_ParamState]
    offsets: list[tuple[int, int]]  # (start, stop) of each param's shard inside the flat buffer
    shard_numel: int


@dataclass
class _ReduceGroup:
    """params of one unit sharing (reduce_dtype, replicate_dim), reduced together."""

    dtype: torch.dtype
    replicate_dim: str | None
    params: list[_ParamState]
    offsets: list[tuple[int, int]]
    shard_numel: int


@dataclass
class _Unit:
    index: int
    module: nn.Module
    params: list[_ParamState]
    reshard_after_forward: bool
    gather_groups: list[_GatherGroup] = field(default_factory=list)
    reduce_groups: list[_ReduceGroup] = field(default_factory=list)
    status: str = _FREE
    pending: int = 0                # params still owing a grad this backward
    in_backward: bool = False       # between backward-pre and post-backward
    works: list = field(default_factory=list)


@dataclass
class _PendingReduce:
    group: _ReduceGroup
    out: torch.Tensor
    work: object
    grad_ref: torch.Tensor          # keeps the input alive until the work completes


class FSDP:
    """
    shard `model` along `shard_dim`; a no-op when that axis has size 1.

    units             submodules gathered / resharded independently, in any
                      order (the forward order is recorded on the first
                      step). params outside them form the root unit. units
                      must not nest or share a param.
    replicate_dim     hsdp: reduce-scatter on shard_dim, then all-reduce on this.
    replicate_dim_of  per-param override of replicate_dim (expert weights have
                      fewer replicas than dense ones); None = no replicas.
    param_dtype       dtype params are gathered and computed in; None = no cast.
    reduce_dtype      dtype grads are reduced in; None = the grad's own.
    prefetch          how many units ahead to start gathering.
    reshard_after_forward
                      False keeps every unit gathered from its forward to its
                      backward: one all_gather per param per microbatch
                      instead of two, for one gathered copy of the model in
                      memory.

    a `model` on the meta device is materialized sharded on `device`, with
    uninitialized values: run the model's init next, then finish_init(). the
    init sees shards, so it must be elementwise (normal_, zeros_, ones_), not
    derived from a weight's shape.
    """

    def __init__(
        self,
        model: nn.Module,
        mesh: MeshLike,
        units: Iterable[nn.Module],
        shard_dim: str = "dp_shard",
        replicate_dim: str | None = "dp_replicate",
        param_dtype: torch.dtype | None = None,
        reduce_dtype: torch.dtype | None = torch.float32,
        prefetch: int = 1,
        device: torch.device | None = None,
        replicate_dim_of: Callable[[nn.Parameter], str | None] | None = None,
        reshard_after_forward: bool = True,
    ):
        self.model = model
        self._replicate_dim_of_param = replicate_dim_of
        self.mesh = mesh
        self.shard_dim = shard_dim
        self.replicate_dim = replicate_dim
        self.param_dtype = param_dtype
        self.reduce_dtype = reduce_dtype
        self.prefetch = prefetch
        self.reshard_after_forward = reshard_after_forward
        self.group_size = mesh.size(shard_dim)
        self.replicate_size = mesh.size(replicate_dim) if replicate_dim is not None else 1

        # ignored (fsdp reduces every microbatch). exists so the trainer can
        # treat ddp and fsdp the same
        self.requires_sync = True
        self._pending: list[_PendingReduce] = []        # reduce-scatters in flight
        self._all_reducing: list[_PendingReduce] = []   # hsdp all-reduces in flight
        self._fired: set[int] = set()                   # units done with the current backward
        self._open: list[_Unit] = []                    # block units that began this backward
        self._backwards = 0
        self._gather_needs_sync = True                             # completed backwards since the last sync
        self._units: list[_Unit] = []
        self._states: list[_ParamState] = []
        self._by_param: dict[int, tuple[_Unit, _ParamState]] = {}
        # forward order of the units, recorded on the first forward and then
        # pinned; prefetch follows it
        self._exec_order: list[int] = []
        self._order_checked = False

        # id(param) -> true unsharded shape, for params materialized from meta
        self._meta_shapes: dict[int, tuple[int, ...]] = {}
        self._from_meta = any(p.is_meta for p in model.parameters())

        if self.group_size == 1:
            # no-op: no hooks registered, no buffers allocated
            assert not self._from_meta, (
                "a meta model needs a shard axis of size > 1 to materialize on"
            )
            return

        if self._from_meta:
            assert device is not None, "a meta model needs `device` to materialize on"
            self._materialize(model, device)
        else:
            self._replicate(model)
        self._build_units(model, list(units))
        has_hsdp = any(
            g.replicate_dim is not None for u in self._units for g in u.reduce_groups
        )
        if has_hsdp and self._states and self._states[0].sharded.is_cuda:
            self._hsdp_stream: torch.cuda.Stream | None = torch.cuda.Stream(
                device=self._states[0].sharded.device
            )
        else:
            self._hsdp_stream = None
        # point every param at its master shard, dropping the full weights
        for st in self._states:
            st.param.data = st.sharded
        self._register_hooks()

    def _replicate(self, model: nn.Module) -> None:
        """
        make every rank's full weights identical before each keeps its slice;
        otherwise the slices would come from different models.
        """
        for param in model.parameters():
            broadcast(param.detach(), self.mesh, self.shard_dim, src=0)
            if self._replicate_dim(param) is not None:
                broadcast(param.detach(), self.mesh, self._replicate_dim(param), src=0)
        for buf in model.buffers():
            broadcast(buf, self.mesh, self.shard_dim, src=0)
            if self.replicate_size > 1:
                broadcast(buf, self.mesh, self.replicate_dim, src=0)

    def _replicate_dim(self, param: nn.Parameter) -> str | None:
        """the mesh axis `param` has whole replicas along, if any."""
        dim = self.replicate_dim
        if self._replicate_dim_of_param is not None:
            dim = self._replicate_dim_of_param(param)
        return dim if dim is not None and self.mesh.size(dim) > 1 else None

    def _materialize(self, model: nn.Module, device: torch.device) -> None:
        """
        give a meta model real storage: this rank's (padded) shard for every
        trainable param, full tensors for frozen params and buffers. values
        are uninitialized.
        """
        coord = self.mesh.coordinate(self.shard_dim)

        def local_shape(param: nn.Parameter) -> tuple[int, ...]:
            shape = tuple(param.shape)
            if not param.requires_grad:
                return shape
            assert len(shape) > 0, "a 0-dim param can't be sharded; Shard(0) needs a dim"
            length, _, _ = padded_chunk(shape[0], self.group_size, coord)
            return (length, *shape[1:])

        shapes = materialize(model, device, local_shape)
        trainable = {id(p) for p in model.parameters() if p.requires_grad}
        self._meta_shapes = {k: v for k, v in shapes.items() if k in trainable}

    def finish_init(self) -> None:
        """
        call once after initializing a model that was materialized from meta.
        re-zeros the padding the init wrote over, and broadcasts so replicas
        (and buffers on every rank) are identical whatever the ranks' rngs did.
        """
        if self.group_size == 1:
            return
        for st in self._states:
            st.sharded[st.valid:].zero_()
            if st.replicate_dim is not None:
                broadcast(st.sharded, self.mesh, st.replicate_dim, src=0)
        # frozen params are unsharded replicas; sync from shard 0 so per-cell
        # meta init doesn't leave ranks with different frozen weights
        for param in self.model.parameters():
            if not param.requires_grad:
                broadcast(param.detach(), self.mesh, self.shard_dim, src=0)
                if self._replicate_dim(param) is not None:
                    broadcast(param.detach(), self.mesh, self._replicate_dim(param), src=0)
        for buf in self.model.buffers():
            broadcast(buf, self.mesh, self.shard_dim, src=0)
            if self.replicate_size > 1:
                broadcast(buf, self.mesh, self.replicate_dim, src=0)

    def _build_units(self, model: nn.Module, modules: list[nn.Module]) -> None:
        # qualified names, as model.named_parameters() gives them
        prefix_of = {id(m): name for name, m in model.named_modules()}
        for module in modules:
            assert id(module) in prefix_of and module is not model, (
                f"fsdp unit {type(module).__name__} is not a submodule of the model"
            )
        unit_param_ids = {id(p) for m in modules for p in m.parameters()}

        # unit 0, the root: everything NOT in a passed unit. a weight tied
        # between two root modules (embed + head) lands here once, because
        # named_parameters() dedupes
        root_named = [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad and id(p) not in unit_param_ids
        ]
        units = [(model, root_named, False)]
        for module in modules:
            prefix = prefix_of[id(module)]
            named = [
                (f"{prefix}.{n}", p)
                for n, p in module.named_parameters()
                if p.requires_grad
            ]
            units.append((module, named, True))

        seen: dict[int, int] = {}
        for index, (module, named, reshard) in enumerate(units):
            states = []
            for name, param in named:
                # a param in two units (tied across them, or one unit nested
                # in another) would be gathered into two storages
                assert id(param) not in seen, (
                    f"param {name!r} appears in units {seen[id(param)]} and {index}; "
                    "a shared weight must live in exactly one unit"
                )
                seen[id(param)] = index
                states.append(self._make_state(name, param))
            unit = _Unit(
                index, module, states, reshard_after_forward=reshard,
                gather_groups=self._make_gather_groups(states),
                reduce_groups=self._make_reduce_groups(states),
                pending=len(states),
            )
            self._units.append(unit)
            self._states.extend(states)
            for st in states:
                self._by_param[id(st.param)] = (unit, st)

    @staticmethod
    def _make_gather_groups(states: list[_ParamState]) -> list[_GatherGroup]:
        by_dtype: dict[torch.dtype, list[_ParamState]] = {}
        for st in states:
            by_dtype.setdefault(st.unsharded.dtype, []).append(st)
        groups = []
        for dtype, group_states in by_dtype.items():
            offsets, total = [], 0
            for st in group_states:
                n = st.sharded.numel()
                offsets.append((total, total + n))
                total += n
            groups.append(_GatherGroup(dtype, group_states, offsets, total))
        return groups

    def _make_reduce_groups(self, states: list[_ParamState]) -> list[_ReduceGroup]:
        by_key: dict[tuple[torch.dtype, str | None], list[_ParamState]] = {}
        for st in states:
            rdtype = self.reduce_dtype or st.full.dtype
            by_key.setdefault((rdtype, st.replicate_dim), []).append(st)
        groups = []
        for (rdtype, rep_dim), group_states in by_key.items():
            offsets, total = [], 0
            for st in group_states:
                n = st.sharded.numel()
                offsets.append((total, total + n))
                total += n
            groups.append(_ReduceGroup(rdtype, rep_dim, group_states, offsets, total))
        return groups

    def _make_state(self, name: str, param: nn.Parameter) -> _ParamState:
        from_meta = id(param) in self._meta_shapes
        full_shape = self._meta_shapes[id(param)] if from_meta else tuple(param.shape)
        assert len(full_shape) > 0, (
            f"param {name!r} is 0-dim; Shard(0) needs a dim to split. make it "
            "shape (1,)-or-larger, or freeze it"
        )
        coord = self.mesh.coordinate(self.shard_dim)
        length, start, valid = padded_chunk(full_shape[0], self.group_size, coord)
        rest = full_shape[1:]

        if from_meta:
            # _materialize already allocated exactly this rank's shard
            sharded = param.data
        else:
            # an owning copy: a narrow() view would keep the full tensor alive
            sharded = torch.zeros((length, *rest), dtype=param.dtype, device=param.device)
            sharded[:valid].copy_(param.data.narrow(0, start, valid))

        buf_dtype = self.param_dtype or param.dtype
        unsharded = torch.empty(
            (length * self.group_size, *rest), dtype=buf_dtype, device=sharded.device
        )
        # shares the buffer's storage, so allocating / freeing that covers both
        full = unsharded.narrow(0, 0, full_shape[0])
        _free_storage(unsharded)

        replicate_dim = self._replicate_dim(param)
        return _ParamState(
            name, param, sharded, unsharded, full, full_shape, valid,
            replicate_dim,
        )

    def _register_hooks(self) -> None:
        for unit in self._units:
            unit.module.register_forward_pre_hook(self._make_forward_pre(unit))
            if unit.reshard_after_forward:
                unit.module.register_forward_hook(self._make_forward_post(unit))
                unit.module.register_full_backward_pre_hook(
                    self._make_backward_pre(unit)
                )
            for st in unit.params:
                st.param.register_post_accumulate_grad_hook(self._make_grad_hook(unit))

    def _start_gather(self, unit: _Unit) -> None:
        """launch the unit's all_gathers (one per gather dtype); does not wait. idempotent."""
        if unit.status != _FREE:
            return
        g = self.group_size
        for group in unit.gather_groups:
            if len(group.params) == 1:
                st = group.params[0]
                _alloc_storage(st.unsharded)
                src = st.sharded
                if src.dtype != st.unsharded.dtype:
                    src = src.to(st.unsharded.dtype)
                _, work = all_gather(
                    src, self.mesh, self.shard_dim, async_op=True, output_tensor=st.unsharded
                )
                unit.works.append((work, src, None, group))
            else:
                dev = group.params[0].sharded.device
                src = torch.empty(group.shard_numel, dtype=group.dtype, device=dev)
                torch._foreach_copy_(
                    [src[a:b].view_as(st.sharded) for st, (a, b) in zip(group.params, group.offsets, strict=True)],
                    [st.sharded for st in group.params],
                )
                dst = torch.empty(g * group.shard_numel, dtype=group.dtype, device=dev)
                _, work = all_gather(
                    src, self.mesh, self.shard_dim, async_op=True, output_tensor=dst
                )
                unit.works.append((work, src, dst, group))
        unit.status = _GATHERING

    def _wait_gather(self, unit: _Unit) -> None:
        """block until the unit's params are usable, then point them at it."""
        if unit.status == _UNSHARDED:
            return
        self._start_gather(unit)
        g = self.group_size
        for work, _src, dst, group in unit.works:
            work.wait()
            if dst is not None:
                mat = dst.view(g, group.shard_numel)
                dsts, srcs = [], []
                for st, (a, b) in zip(group.params, group.offsets, strict=True):
                    _alloc_storage(st.unsharded)
                    uv = st.unsharded.view(g, -1)
                    for r in range(g):
                        dsts.append(uv[r])
                        srcs.append(mat[r, a:b])
                torch._foreach_copy_(dsts, srcs)
        unit.works.clear()
        for st in unit.params:
            st.param.data = st.full
            self._detach_grad(st)
        unit.status = _UNSHARDED

    def _detach_grad(self, st: _ParamState) -> None:
        """
        clear `.grad` before backward accumulates an unsharded-shaped grad into
        it. zero_grad normally did already. after a sync() in the middle of an
        accumulation step `.grad` still holds the sharded grad sync() published:
        fold it back into sharded_grad so no microbatch is lost.
        """
        grad = st.param.grad
        if grad is None:
            return
        assert grad.shape == st.sharded.shape, (
            f"param {st.name!r} entered forward holding an unsharded grad "
            f"{tuple(grad.shape)}; expected the sharded {tuple(st.sharded.shape)}"
        )
        if self._hsdp_stream is not None:
            self._hsdp_stream.wait_stream(torch.cuda.current_stream())
        st.sharded_grad = grad if st.sharded_grad is None else st.sharded_grad + grad
        st.param.grad = None

    def _reshard(self, unit: _Unit) -> None:
        if unit.status == _FREE:
            return
        assert unit.status == _UNSHARDED, f"reshard of unit {unit.index} mid-gather"
        for st in unit.params:
            st.param.data = st.sharded
            _free_storage(st.unsharded)
        unit.status = _FREE

    # the hooks are @torch.compiler.disable'd: they resize storages, which
    # inductor can't compile. the graph break lands on a unit boundary, so it
    # costs nothing.

    def _make_forward_pre(self, unit: _Unit):
        @torch.compiler.disable
        def hook(module, args):
            if unit.in_backward:
                # activation checkpointing re-running this forward inside its
                # backward: already gathered, and nothing to prefetch
                return
            if unit.index == 0:
                # a new forward: the previous backward (if any) is over
                self._close_backward()
            if not self._order_checked and unit.index not in self._exec_order:
                # (a pipeline stage runs several forwards before a backward)
                self._exec_order.append(unit.index)
            self._wait_gather(unit)
            # prefetch: the next units' gathers run while this unit computes
            for nxt in self._neighbours(unit.index, forward=True):
                self._start_gather(nxt)

        return hook

    def _make_forward_post(self, unit: _Unit):
        @torch.compiler.disable
        def hook(module, args, output):
            if unit.in_backward or not self.reshard_after_forward:
                # the backward that triggered this re-run still needs the
                # weights; so does the coming one when they are kept gathered
                return
            self._reshard(unit)

        return hook

    def _make_backward_pre(self, unit: _Unit):
        @torch.compiler.disable
        def hook(module, grad_output):
            # backward runs one unit at a time, so any other unit still open
            # has seen all the grads it will get
            self._close_open_units()
            unit.in_backward = True
            self._open.append(unit)
            self._wait_gather(unit)
            for prv in self._neighbours(unit.index, forward=False):
                # not one this backward is already done with (a pipeline
                # stage whose root holds only the head: its grads come first)
                if prv.index not in self._fired:
                    self._start_gather(prv)

        return hook

    def _make_grad_hook(self, unit: _Unit):
        @torch.compiler.disable
        def hook(param):
            unit.pending -= 1
            if unit.pending == 0:
                if unit.index == 0:
                    # the root goes last; close blocks still open before it
                    self._close_open_units()
                self._post_backward(unit)

        return hook

    def _neighbours(self, index: int, forward: bool) -> list[_Unit]:
        """the next (or previous) `prefetch` units in execution order."""
        order = (
            self._exec_order if self._order_checked else list(range(len(self._units)))
        )
        try:
            pos = order.index(index)
        except ValueError:
            return []
        step = 1 if forward else -1
        out = []
        for k in range(1, self.prefetch + 1):
            j = pos + step * k
            if 0 <= j < len(order):
                out.append(self._units[order[j]])
        return out

    def _close_open_units(self) -> None:
        """
        reduce the block units whose backward ended without a grad for every
        param, in the order they began it.
        """
        for unit in self._open:
            if unit.in_backward:
                self._post_backward(unit)
        self._open.clear()

    def _close_backward(self) -> None:
        """
        the backward (if one ran) is over: close every unit it left short of
        grads. blocks first and the root last, the order a full backward gives.
        """
        self._close_open_units()
        root = self._units[0]
        started = bool(self._fired) or root.pending != len(root.params)
        if started and root.index not in self._fired:
            self._post_backward(root)

    def _pack_and_reduce_scatter(
        self, group: _ReduceGroup, grads: list[torch.Tensor | None]
    ) -> tuple[torch.Tensor, object, torch.Tensor]:
        g = self.group_size
        if len(group.params) == 1:
            st = group.params[0]
            grad = grads[0]
            if grad is None:
                grad = torch.zeros(st.full_shape, dtype=group.dtype, device=st.sharded.device)
            if grad.dtype != group.dtype:
                grad = grad.to(group.dtype)
            pad = st.unsharded.shape[0] - grad.shape[0]
            if pad:
                grad = torch.cat([grad, grad.new_zeros((pad, *grad.shape[1:]))])
            out, work = reduce_scatter(grad, self.mesh, self.shard_dim, "avg", async_op=True)
            return out, work, grad

        dev = group.params[0].sharded.device
        buf = torch.empty((g, group.shard_numel), dtype=group.dtype, device=dev)
        even_dsts, even_srcs = [], []
        for st, grad, (a, b) in zip(group.params, grads, group.offsets, strict=True):
            if grad is None:
                buf[:, a:b].zero_()
            elif grad.shape[0] == st.unsharded.shape[0]:
                gv = grad.view(g, -1)
                for r in range(g):
                    even_dsts.append(buf[r, a:b])
                    even_srcs.append(gv[r])
            else:
                length = st.sharded.shape[0]
                full_rows = grad.shape[0]
                slot = buf[:, a:b].view(g, length, *st.full_shape[1:])
                slot.zero_()
                for r in range(g):
                    r_start = r * length
                    r_valid = max(0, min(length, full_rows - r_start))
                    if r_valid:
                        slot[r, :r_valid].copy_(grad[r_start : r_start + r_valid])
        if even_dsts:
            torch._foreach_copy_(even_dsts, even_srcs)
        out, work = reduce_scatter(buf, self.mesh, self.shard_dim, "avg", async_op=True)
        return out, work, buf

    def _post_backward(self, unit: _Unit) -> None:
        unit.pending = len(unit.params)
        # drain the PREVIOUS unit's reduce-scatters first: they had this
        # unit's whole backward to complete, so the wait is usually free, and
        # it bounds in-flight unsharded grads to one unit's worth
        self._drain()

        for group in unit.reduce_groups:
            grads = []
            for st in group.params:
                grads.append(st.param.grad)
                st.param.grad = None
            out, work, buf = self._pack_and_reduce_scatter(group, grads)
            if self._hsdp_stream is not None and group.replicate_dim is not None:
                # chain dp_replicate all_reduce right behind reduce_scatter on a
                # side stream so it starts immediately without stalling compute
                buf.record_stream(self._hsdp_stream)
                out.record_stream(self._hsdp_stream)
                with torch.cuda.stream(self._hsdp_stream):
                    work.wait()
                    _, ar_work = all_reduce(
                        out, self.mesh, group.replicate_dim, "avg", async_op=True
                    )
                    self._all_reducing.append(_PendingReduce(group, out, ar_work, out))
            else:
                self._pending.append(_PendingReduce(group, out, work, buf))

        self._reshard(unit)
        unit.in_backward = False

        self._fired.add(unit.index)
        if len(self._fired) == len(self._units):
            self._fired.clear()
            self._backwards += 1
            if not self._order_checked and self._exec_order:
                self._check_order()

    def _drain(self, final: bool = False) -> None:
        """
        wait for the previous unit's reduce-scatters. under hsdp, launch their
        replica all-reduces async and finish the ones launched last time.
        `final` (from sync) waits for everything.
        """
        if self._hsdp_stream is not None:
            if final or len(self._all_reducing) >= len(self._units):
                with torch.cuda.stream(self._hsdp_stream):
                    self._finish_all_reduces()
        else:
            self._finish_all_reduces()
        while self._pending:
            p = self._pending.pop(0)
            p.work.wait()
            if p.group.replicate_dim is not None:
                _, work = all_reduce(
                    p.out, self.mesh, p.group.replicate_dim, "avg", async_op=True
                )
                self._all_reducing.append(_PendingReduce(p.group, p.out, work, p.out))
            else:
                self._accumulate_group(p.group, p.out)
        if final:
            if self._hsdp_stream is not None:
                with torch.cuda.stream(self._hsdp_stream):
                    self._finish_all_reduces()
            else:
                self._finish_all_reduces()

    def _finish_all_reduces(self) -> None:
        while self._all_reducing:
            p = self._all_reducing.pop(0)
            p.work.wait()
            self._accumulate_group(p.group, p.out)

    @staticmethod
    def _accumulate_group(group: _ReduceGroup, out: torch.Tensor) -> None:
        if len(group.params) == 1:
            st = group.params[0]
            if out.dtype != st.sharded.dtype:
                out = out.to(st.sharded.dtype)
            st.sharded_grad = out if st.sharded_grad is None else st.sharded_grad + out
            return

        flat = out.view(-1)
        # common case: all params in a unit share fp32 master shard dtype
        master_dtype = group.params[0].sharded.dtype
        if flat.dtype != master_dtype and all(st.sharded.dtype == master_dtype for st in group.params):
            flat = flat.to(master_dtype)
        add_dsts, add_srcs = [], []
        for st, (a, b) in zip(group.params, group.offsets, strict=True):
            src = flat[a:b].view_as(st.sharded)
            if src.dtype != st.sharded.dtype:
                src = src.to(st.sharded.dtype)
            if st.sharded_grad is None:
                # contiguous view directly into `flat`: avoids allocating and
                # copying every param's sharded grad on the first microbatch
                st.sharded_grad = src
            else:
                add_dsts.append(st.sharded_grad)
                add_srcs.append(src)
        if add_dsts:
            torch._foreach_add_(add_dsts, add_srcs)

    def _check_order(self) -> None:
        """
        pin the recorded forward order after the first full backward. a wrong
        order would silently turn prefetch off, so check it.
        """
        self._order_checked = True
        assert sorted(self._exec_order) == list(range(len(self._units))), (
            f"forward visited units {self._exec_order}, expected each of "
            f"{list(range(len(self._units)))} exactly once"
        )

    @property
    def shard_dims(self) -> tuple[str, ...]:
        """
        mesh axes grad state is sharded over, for clip_grad_norm. under hsdp
        grads are already averaged across dp_replicate, so only dp_shard.
        """
        return (self.shard_dim,) if self.group_size > 1 else ()

    def shard_dim_of(self, param: nn.Parameter) -> int | None:
        """the tensor dim `param` is sharded along, or None if it isn't sharded."""
        entry = self._by_param.get(id(param))
        if entry is None:
            return None
        unit, st = entry
        assert unit.status == _FREE, (
            f"param {st.name!r} is gathered (unit {unit.index} is {unit.status}); "
            "checkpoint between steps, when every param points at its shard"
        )
        return 0

    def full_shape_of(self, param: nn.Parameter) -> tuple[int, ...]:
        """`param`'s true unsharded shape (its local shard may be padded)."""
        entry = self._by_param.get(id(param))
        return tuple(param.shape) if entry is None else entry[1].full_shape

    def full_params(
        self, dtype: torch.dtype | None = None
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """
        every parameter's full value as (name in model.named_parameters(),
        tensor), padding removed, in `dtype` (None: as it is stored). for
        copying the weights elsewhere, e.g. into an inference model. buffers
        are not included: fsdp keeps them whole on every rank.

        collective along shard_dim: every rank has to iterate it, and to the
        same point. call it between steps, when every param points at its
        shard. each name comes once (a tied weight under its first name), in
        unit order, which is not named_parameters()'s.

        a unit is gathered when the iterator reaches it and freed when it moves
        on, so at most one unit is held twice. shards are cast before they
        travel. a yielded tensor is a fresh copy, except those fsdp never split
        (frozen params; everything when the shard axis has size 1): they are
        the live weights when `dtype` changes nothing.
        """
        # checked here and not at the first next(), hence the inner generator
        for unit in self._units:
            self._assert_free(unit)
        return self._full_params(dtype)

    def _assert_free(self, unit: _Unit) -> None:
        assert unit.status == _FREE, (
            f"unit {unit.index} is {unit.status}; read the full weights between steps, "
            "when every param points at its shard (reshard() after a forward with no backward)"
        )

    def _full_params(self, dtype: torch.dtype | None) -> Iterator[tuple[str, torch.Tensor]]:
        for unit in self._units:
            self._assert_free(unit)
            by_dtype: dict[torch.dtype, list[_ParamState]] = {}
            for st in unit.params:
                by_dtype.setdefault(dtype or st.sharded.dtype, []).append(st)
            for send_dtype, states in by_dtype.items():
                flat = torch.empty(
                    sum(st.sharded.numel() for st in states),
                    dtype=send_dtype, device=states[0].sharded.device,
                )
                sizes = [st.sharded.numel() for st in states]
                torch._foreach_copy_(
                    [part.view_as(st.sharded)
                     for part, st in zip(flat.split(sizes), states, strict=True)],
                    [st.sharded for st in states],
                )
                # (ranks, one rank's flat shards)
                ranks = all_gather(flat[None], self.mesh, self.shard_dim)
                for st, part in zip(states, ranks.split(sizes, dim=1), strict=True):
                    # dim 0 of the param runs over the ranks, padding last
                    full = torch.empty(
                        (len(part) * len(st.sharded), *st.full_shape[1:]),
                        dtype=send_dtype, device=part.device,
                    )
                    full.view_as(part).copy_(part)
                    yield st.name, full[: st.full_shape[0]]
        for name, param in self.model.named_parameters():
            if id(param) not in self._by_param:
                yield name, param.detach().to(dtype or param.dtype)

    def prepare_backward(self) -> None:
        """
        call before a backward that does not directly follow its own forward
        (pipeline parallel: a stage runs several forwards, then their
        backwards). the previous backward resharded every unit; the ones
        with no backward-pre hook of their own (the root, and every unit when
        reshard_after_forward is off) rely on a forward to gather them
        again, so they are gathered here. a no-op when they still are.
        """
        if self.group_size == 1:
            return
        self._close_backward()
        kept = [unit for unit in self._units if not unit.reshard_after_forward]
        for unit in kept:
            self._start_gather(unit)
        for unit in kept:
            self._wait_gather(unit)

    def reshard(self) -> None:
        """
        point every param back at its shard and free the gathered buffers. only
        needed after a forward with NO backward (eval, generation), where the
        root unit would otherwise stay gathered; a checkpoint needs every param
        sharded. a training step never has to call this.
        """
        assert not self._open and not self._fired, "reshard() in the middle of a backward"
        for unit in self._units:
            if unit.status == _GATHERING:
                self._wait_gather(unit)
            self._reshard(unit)

    def sync(self) -> None:
        """
        wait for every outstanding reduce-scatter and publish `.grad`.

        call between the last backward of a step and clip/optimizer.step, the
        same place DDP.sync() goes. afterwards every param's `.grad` is its
        sharded fp32 gradient, the same shape as `param.data`.
        """
        if self.group_size == 1:
            return
        self._close_backward()
        self._drain(final=True)
        assert not self._fired, (
            f"only units {sorted(self._fired)} of {len(self._units)} took part "
            "in the backward: some unit's output got no grad at all"
        )
        assert self._backwards > 0, (
            "sync() with no completed backward since the last sync()"
        )
        if self._hsdp_stream is not None:
            compute_stream = torch.cuda.current_stream()
            compute_stream.wait_stream(self._hsdp_stream)
        for st in self._states:
            if st.sharded_grad is not None:
                if self._hsdp_stream is not None:
                    st.sharded_grad.record_stream(compute_stream)
                # hand ownership to .grad, so zero_grad ends the accumulation
                st.param.grad = st.sharded_grad
                st.sharded_grad = None
        self._backwards = 0

    # introspection (used by tests/fsdp2.py)

    def sharded_numel(self) -> int:
        """number of param elements this rank stores."""
        return sum(st.sharded.numel() for st in self._states)

    def unsharded_bytes_live(self) -> int:
        """bytes currently held by gathered buffers (and in-flight flat gathers), across all units."""
        live = sum(st.unsharded.untyped_storage().size() for st in self._states)
        for unit in self._units:
            for _work, _src, dst, _group in unit.works:
                if dst is not None:
                    live += dst.untyped_storage().size()
        return live
