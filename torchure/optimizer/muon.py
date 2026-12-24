"""
muon: momentum, orthogonalized by newton-schulz (https://kellerjordan.github.io/posts/muon/).

one optimizer, two kinds of param group. groups with `muon: True` hold
weight matrices and take the muon update; the rest (embeddings, the head,
norms, biases, gates) take adamw, since orthogonalizing is only defined for
a matrix. both use the same lr: the muon update is scaled by
0.2 * sqrt(max(out, in)) so its rms matches adam's
(https://arxiv.org/abs/2502.16982), and weight decay is decoupled in both.

a (..., out, in) weight is a batch of matrices (GroupedLinear's expert
bank), and matrices of one shape are orthogonalized as one batch.

orthogonalizing needs the whole matrix, and under fsdp a rank holds only
some rows of each (`RowShards`). per-param state stays sharded like its
param. each step, every matrix is put together on ONE rank, its owner,
orthogonalized there and sent back in pieces:

    momentum on the shards     --all_to_all-->   each matrix whole on its owner
    newton-schulz, on the owner's share of the matrices
    the update, cut by rows    --all_to_all-->   back to the shards it came from

owners are picked so every rank gets the same share of the newton-schulz
flops: the group does the work one gpu would, split evenly, with no rank
repeating another's. the matrices travel in the dtype newton-schulz runs in
(bf16 on cuda), so the update is the one the whole matrix would have got on
one rank. a round trip moves each rank's muon shard once out and once back,
in a few collectives (two per matrix shape), next to fsdp's own two gathers
and a reduce-scatter of the whole model per microbatch. the trips run async:
the adamw groups step while matrices arrive, and one shape's results return
while the next is orthogonalized.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer

from torchure.core.collective import MeshLike, all_to_all


def _ns_dtype(t: torch.Tensor) -> torch.dtype:
    # bf16 is stable for this iteration; cpu runs fp32
    return torch.bfloat16 if t.is_cuda else torch.float32


def newton_schulz(g: torch.Tensor, steps: int) -> torch.Tensor:
    """
    g (..., out, in) -> roughly U V^T of its svd, by a quintic iteration
    whose coefficients maximize the slope at 0. singular values land in
    about [0.7, 1.2] rather than exactly at 1, which is all muon needs.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(_ns_dtype(g)).reshape(-1, *g.shape[-2:])
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    # spectral norm <= frobenius norm <= 1
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        # a x + (b gram + c gram^2) x
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    if tall:
        x = x.mT
    return x.reshape(g.shape).to(g.dtype)


@dataclass(frozen=True)
class RowShards:
    """
    the weights this rank holds only some rows of: fsdp's Shard(0) of a 2-d
    weight, every rank's chunk zero-padded to the same number of rows.

    mesh, axis   the ranks holding the other rows
    rows         id(param) -> rows of the whole matrix
    """

    mesh: MeshLike
    axis: str
    rows: dict[int, int]


@dataclass
class _Bucket:
    """muon params of one group and one matrix shape, orthogonalized as a batch."""

    group: int
    params: list[nn.Parameter]
    rows: int                           # of the whole matrix
    cols: int
    # row-sharded only: how many of `params` each coordinate orthogonalizes.
    # `params` is ordered by owner
    counts: list[int] | None = None


def adamw_group(
    state_map: dict,
    step_tensors_cache: dict[int, torch.Tensor],
    group: dict,
) -> None:
    """decoupled adamw over one param group: _fused_adamw_ on cuda, fp32 loop on cpu."""
    lr, (beta1, beta2) = group["lr"], group["betas"]
    cuda_groups: dict[tuple[torch.device, torch.dtype], tuple] = {}
    cpu_params: list[nn.Parameter] = []
    for p in group["params"]:
        if p.grad is None:
            continue
        if not p.is_cuda:
            cpu_params.append(p)
            continue
        state = state_map[p]
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        st_key = id(p)
        st_t = step_tensors_cache.get(st_key)
        if st_t is None or st_t.device != p.device:
            st_t = torch.tensor(float(state["step"]), dtype=torch.float32, device=p.device)
            step_tensors_cache[st_key] = st_t
        state["step"] += 1
        bucket = cuda_groups.setdefault((p.device, p.dtype), ([], [], [], [], []))
        bucket[0].append(p)
        bucket[1].append(p.grad)
        bucket[2].append(state["exp_avg"])
        bucket[3].append(state["exp_avg_sq"])
        bucket[4].append(st_t)

    for params, grads, exp_avgs, exp_avg_sqs, step_tensors in cuda_groups.values():
        torch._foreach_add_(step_tensors, 1.0)
        torch._fused_adamw_(
            params, grads, exp_avgs, exp_avg_sqs, [], step_tensors,
            lr=lr, beta1=beta1, beta2=beta2,
            weight_decay=group["weight_decay"], eps=group["eps"],
            amsgrad=False, maximize=False,
        )

    for p in cpu_params:
        grad, state = p.grad, state_map[p]
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        state["step"] += 1
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        correction2 = 1 - beta2 ** state["step"]
        update = exp_avg / ((exp_avg_sq / correction2).sqrt_() + group["eps"])
        p.mul_(1 - lr * group["weight_decay"])
        p.add_(update, alpha=-lr / (1 - beta1 ** state["step"]))


def plan_buckets(
    param_groups: list[dict], flag: str, shards: RowShards | None,
) -> list[_Bucket]:
    """group matrix params with `group[flag]` by (group, matrix shape) and assign sharded owners."""
    sharded_rows = shards.rows if shards is not None else {}
    buckets: dict[tuple, _Bucket] = {}
    for index, group in enumerate(param_groups):
        if not group[flag]:
            continue
        for p in group["params"]:
            sharded = id(p) in sharded_rows
            assert not sharded or p.dim() == 2, (
                f"a row-sharded matrix param must be 2-d, got {tuple(p.shape)}"
            )
            rows, cols = sharded_rows.get(id(p), p.shape[-2]), p.shape[-1]
            key = (index, sharded, rows, cols, p.dtype, p.device)
            if key not in buckets:
                buckets[key] = _Bucket(index, [], rows, cols, [] if sharded else None)
            buckets[key].params.append(p)

    if shards is not None:
        # each matrix goes to the rank with the least newton-schulz work
        # so far. every rank walks the same params in the same order, so
        # they all arrive at the same owners
        size = shards.mesh.size(shards.axis)
        load = [0] * size
        for bucket in buckets.values():
            if bucket.counts is None:
                continue
            small, large = sorted((bucket.rows, bucket.cols))
            owners = []
            for _ in bucket.params:
                owner = load.index(min(load))
                load[owner] += small * small * large
                owners.append(owner)
            order = sorted(range(len(owners)), key=owners.__getitem__)
            bucket.params = [bucket.params[i] for i in order]
            bucket.counts = [owners.count(coord) for coord in range(size)]
    return list(buckets.values())


def momentum_batch(state_map: dict, params: list[nn.Parameter], group: dict) -> torch.Tensor:
    """
    advance the params' momentum buffers. returns what to orthogonalize,
    (matrices, rows, cols) in newton-schulz's dtype: one pass over the
    buffer and one straight into the batch, per param.
    """
    first, momentum = params[0], group["momentum"]
    matrix = first.shape[-2] * first.shape[-1]
    out = torch.empty(
        (sum(p.numel() for p in params) // matrix, *first.shape[-2:]),
        dtype=_ns_dtype(first), device=first.device,
    )
    start = 0
    for p in params:
        state = state_map[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(p)
        buf = state["momentum_buffer"]
        torch.add(p.grad, buf, alpha=momentum, out=buf)
        stop = start + p.numel() // matrix
        dst = out[start:stop].view_as(p)
        if group["nesterov"]:
            torch.add(p.grad, buf, alpha=momentum, out=dst)
        else:
            dst.copy_(buf)
        start = stop
    return out


def send_sharded_bucket(state_map: dict, param_groups: list[dict], shards: RowShards, bucket: _Bucket):
    """momentum on the shards, then start them towards the matrices' owners."""
    group, mesh, axis = param_groups[bucket.group], shards.mesh, shards.axis
    for p in bucket.params:
        assert p.grad is not None, (
            "a row-sharded matrix param has no grad; every rank must send its rows"
        )
    out = momentum_batch(state_map, bucket.params, group)
    mine = bucket.counts[mesh.coordinate(axis)]
    # (ranks x my matrices, shard rows, cols), a block per sender
    pieces, work = all_to_all(
        out, mesh, axis, input_splits=bucket.counts,
        output_splits=[mine] * mesh.size(axis), async_op=True,
    )
    # `out` must outlive the collective reading it
    return pieces, work, out


def orthogonalize_sharded_bucket(
    param_groups: list[dict], shards: RowShards, bucket: _Bucket, inbound,
):
    """orthogonalize the matrices this rank owns, then start their rows back."""
    group, mesh, axis = param_groups[bucket.group], shards.mesh, shards.axis
    pieces, work, _ = inbound
    work.wait()
    size, mine = mesh.size(axis), bucket.counts[mesh.coordinate(axis)]
    length = pieces.shape[1]
    # the senders' chunks side by side are the matrix, then the padding
    whole = pieces.view(size, mine, length, bucket.cols).transpose(0, 1)
    whole = whole.reshape(mine, size * length, bucket.cols)
    update = whole
    if mine:
        update = newton_schulz(whole[:, :bucket.rows], group["ns_steps"])
        # zero updates for the padding rows, so they stay zero
        update = F.pad(update, (0, 0, 0, size * length - bucket.rows))
    update = update.view(mine, size, length, bucket.cols).transpose(0, 1)
    update = update.reshape(size * mine, length, bucket.cols).contiguous()
    updates, work = all_to_all(
        update, mesh, axis, input_splits=[mine] * size, output_splits=bucket.counts,
        async_op=True,
    )
    return updates, work, update


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        shards: RowShards | None = None,
    ):
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_steps=ns_steps, betas=tuple(betas), eps=eps, muon=True,
        )
        super().__init__(params, defaults)
        self.shards = shards
        self._adam_step_tensors: dict[int, torch.Tensor] = {}
        for group in self.param_groups:
            for p in group["params"]:
                assert not group["muon"] or p.dim() >= 2, (
                    f"muon needs matrices, got a param of shape {tuple(p.shape)}; "
                    "put it in a group with muon=False"
                )

    def add_param_group(self, param_group: dict) -> None:
        super().add_param_group(param_group)
        self._buckets = None

    def load_state_dict(self, state_dict: dict) -> None:
        super().load_state_dict(state_dict)
        # rebuild cached cuda step tensors from the restored int steps
        self._adam_step_tensors.clear()

    def _plan(self) -> list[_Bucket]:
        return plan_buckets(self.param_groups, "muon", self.shards)

    def _momentum(self, params: list[nn.Parameter], group: dict) -> torch.Tensor:
        return momentum_batch(self.state, params, group)

    def _send(self, bucket: _Bucket):
        return send_sharded_bucket(self.state, self.param_groups, self.shards, bucket)

    def _orthogonalize(self, bucket: _Bucket, inbound):
        return orthogonalize_sharded_bucket(self.param_groups, self.shards, bucket, inbound)

    def _apply(self, bucket: _Bucket, params: list[nn.Parameter], updates: torch.Tensor) -> None:
        """`updates`: (matrices, rows, cols), covering `params` in order."""
        group = self.param_groups[bucket.group]
        lr, decay = group["lr"], 1 - group["lr"] * group["weight_decay"]
        step_size = lr * 0.2 * math.sqrt(max(bucket.rows, bucket.cols))
        stride = updates.shape[1] * updates.shape[2]
        if params and params[0].is_cuda and len(params) > 1:
            slices, start = [], 0
            for p in params:
                stop = start + p.numel() // stride
                slices.append(updates[start:stop].view_as(p))
                start = stop
            if decay != 1:
                torch._foreach_mul_(params, decay)
            torch._foreach_add_(params, slices, alpha=-step_size)
            return
        start = 0
        for p in params:
            stop = start + p.numel() // stride
            if decay != 1:
                p.mul_(decay)
            p.add_(updates[start:stop].view_as(p), alpha=-step_size)
            start = stop

    def _adamw(self, group: dict) -> None:
        adamw_group(self.state, self._adam_step_tensors, group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if getattr(self, "_buckets", None) is None:
            self._buckets = self._plan()
        sharded = [b for b in self._buckets if b.counts is not None]
        # the trips overlap what follows: adamw steps while matrices arrive,
        # and a shape's results fly back while the next is orthogonalized
        inbound = [self._send(bucket) for bucket in sharded]
        for group in self.param_groups:
            if not group["muon"]:
                self._adamw(group)
        # (popping: each trip's buffers are freed as soon as it is used)
        outbound = [self._orthogonalize(bucket, inbound.pop(0)) for bucket in sharded]

        for bucket in self._buckets:
            if bucket.counts is not None:
                continue
            group = self.param_groups[bucket.group]
            params = [p for p in bucket.params if p.grad is not None]
            if not params:
                continue
            updates = newton_schulz(self._momentum(params, group), group["ns_steps"])
            self._apply(bucket, params, updates)

        for bucket in sharded:
            updates, work, _ = outbound.pop(0)
            work.wait()
            self._apply(bucket, bucket.params, updates)

        return loss
