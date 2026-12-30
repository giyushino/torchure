"""
pipeline parallel: split the model's LAYERS across the mesh's pp axis. rank s
of the axis is stage s: it holds a contiguous run of blocks (stage 0 also the
embedding, the last stage also the final norm and the head) and nothing else.
activations flow stage to stage in forward, their grads back in backward.

a step is cut into microbatches so stages can work on different ones at the
same time. two schedules, same math, same grads:

    gpipe   every forward, then every backward. each stage holds all m
            microbatches' activations at the peak
    1f1b    a stage starts running backwards as soon as the first one reaches
            it, then alternates one forward / one backward. at most
            (stages - stage) microbatches' activations are alive

    p=2, m=4      time ->
    gpipe  s0  F0 F1 F2 F3 .. .. .. .. B0 B1 B2 B3
           s1  .. F0 F1 F2 F3 B0 B1 B2 B3 .. .. ..
    1f1b   s0  F0 F1 .. F2 B0 F3 B1 .. B2 .. B3
           s1  .. F0 B0 F1 B1 F2 B2 F3 B3 .. ..

either way a stage idles (p - 1) of every (m + p - 1) slots: the bubble.

this file knows nothing about any model. the model's `pp_plan` names:

    blocks       the nn.ModuleList to cut into stages
    first        attributes of the model only stage 0 runs (the embedding)
    last         attributes only the last stage runs (final norm, head)
    hidden_dim   width of the activations passed between stages
    costs        optional, one relative cost per block, when blocks are not
                 equally expensive (a looped core runs its layers several
                 times). stages are then cut to even out their cost

what a stage doesn't own is replaced by an nn.Identity (`Absent`), in place: indices and
names stay what they were, so a stage's state_dict is a subset of the full
model's. the model's forward must accept `inputs_embeds` (the previous
stage's output, standing in for the embedding) and `return_final_hidden`;
with its norm an Identity, that returns the stage's output.

a weight shared by the first and last stage (a tied embedding / head) is kept
on both. each end's grad is half of the true one, so `sync()` swaps and adds
them, and the two copies stay equal.

every pp rank of a dp cell reads the same batch (the dataloader is keyed by
the dp coordinate): stage 0 embeds the ids, the last stage needs the labels,
and every stage derives positions from the ids.

comm: neighbours talk through `collective.send_recv`. when two neighbours
each have something for the other (1f1b's steady state: an activation going
up, a grad coming down), both sides issue the pair as ONE batched op, as
megatron does -- two blocking calls would deadlock.

two ways to build, as for TP: from full weights (tests), or from a meta
model: PP only swaps modules, then materialize, init, and call finish_init()
to copy the shared weight from stage 0 to the last stage.

usage:
    pp = PP(mesh, model, **model.pp_plan(), schedule="1f1b")
    ...
    loss = pp.step(next_batch, compute, num_microbatches)
    parallel.sync(); pp.sync(); optimizer.step()

tests: uv run tests/pipeline_parallel.py  (gloo/cpu, no gpus needed)
"""

import functools
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence

import torch
import torch.nn as nn

from torchure.core.collective import MeshLike, send_recv

SCHEDULES = ("gpipe", "1f1b")


def stage_blocks(
    num_blocks: int, stages: int, stage: int, costs: Sequence[float] | None = None
) -> range:
    """
    the block indices stage `stage` of `stages` holds: contiguous, and sizes
    within one. with `costs` (one per block) the cut instead minimizes the
    most expensive stage's cost, then how uneven the stages are.
    """
    assert num_blocks >= stages, f"pp={stages} needs at least {stages} blocks, got {num_blocks}"
    if costs is None:
        base, extra = divmod(num_blocks, stages)
        start = stage * base + min(stage, extra)
        return range(start, start + base + (stage < extra))
    assert len(costs) == num_blocks, f"{len(costs)} costs for {num_blocks} blocks"
    bounds = _balanced_cuts(tuple(float(c) for c in costs), stages)
    return range(bounds[stage], bounds[stage + 1])


@functools.cache
def _balanced_cuts(costs: tuple[float, ...], stages: int) -> tuple[int, ...]:
    """
    stage boundaries (stages + 1 of them) of the contiguous split of `costs`
    into `stages` non-empty runs with the smallest maximum run cost; among
    those, the smallest sum of squared run costs. deterministic, so every
    rank computes the same cut.
    """
    n = len(costs)
    prefix = [0.0]
    for c in costs:
        prefix.append(prefix[-1] + c)

    def split(objective) -> tuple[float, tuple[int, ...]]:
        # best[s][i]: (value, cuts) for the first i blocks in s runs
        best: list[dict[int, tuple[float, tuple[int, ...]]]] = [{0: (0.0, (0,))}]
        for s in range(1, stages + 1):
            row = {}
            for i in range(s, n - (stages - s) + 1):
                options = [
                    (objective(value, prefix[i] - prefix[j]), (*cuts, i))
                    for j, (value, cuts) in best[s - 1].items() if j < i
                ]
                options = [o for o in options if o[0] is not None]
                if options:
                    row[i] = min(options)
            best.append(row)
        return best[stages][n]

    limit, _ = split(lambda value, run: max(value, run))
    _, cuts = split(lambda value, run: value + run * run if run <= limit else None)
    return cuts


class Absent(nn.Identity):
    """stands in for a module another stage holds: returns its first input."""

    def forward(self, x, *args, **kwargs):
        return x


class PP:
    def __init__(
        self,
        mesh: MeshLike,
        model: nn.Module,
        blocks: nn.ModuleList,
        first: Iterable[str] = (),
        last: Iterable[str] = (),
        hidden_dim: int | None = None,
        dim: str = "pp",
        schedule: str = "1f1b",
        act_dtype: torch.dtype = torch.float32,
        costs: Sequence[float] | None = None,
        wire_shape: Callable[[tuple[int, int]], tuple[int, int]] | None = None,
    ):
        assert schedule in SCHEDULES, f"pp schedule {schedule!r}: expected one of {SCHEDULES}"
        self.mesh = mesh
        self.dim = dim
        self.model = model
        self.schedule = schedule
        self.stages = mesh.size(dim)
        self.stage = mesh.coordinate(dim)
        self.is_first = self.stage == 0
        self.is_last = self.stage == self.stages - 1
        self.hidden_dim = hidden_dim
        # dtype of the activations (and their grads) on the wire: the
        # autocast dtype when the forward runs under autocast
        self.act_dtype = act_dtype
        # (batch, seq) of the activations between stages, given the ids'.
        # the ids' own by default; smaller when something else shards the
        # residual stream (context parallel, tp's sequence parallel)
        self.wire_shape = wire_shape
        # seconds this rank spent computing vs blocked on a neighbour, since
        # reset_stats(): the measured bubble
        self.stats = {"compute": 0.0, "wait": 0.0}
        # cuda launches kernels async, so the plain clocks charge a stage's
        # own compute to the next blocking call (a wait). True synchronizes
        # the device around every timed section: stats then are device time,
        # at the cost of a sync per microbatch. for measuring the bubble
        # only (tests/bench_pp_bubble.py), not for training
        self.sync_stats = False
        # (module, param name) of weights shared with the other end stage
        self._tied: list[tuple[nn.Module, str]] = []
        self._tied_ids: set[int] | None = None
        if self.stages == 1:
            return
        assert hidden_dim is not None, "pp needs the plan's hidden_dim"

        first, last = list(first), list(last)
        first_modules = [getattr(model, name) for name in first]
        last_modules = [getattr(model, name) for name in last]
        first_ids = {id(p) for m in first_modules for p in m.parameters()}
        if self.is_first or self.is_last:
            for module in first_modules if self.is_first else last_modules:
                for sub in module.modules():
                    for name, param in sub._parameters.items():
                        if param is None:
                            continue
                        shared = any(id(param) == id(q) for m in last_modules for q in m.parameters())
                        if id(param) in first_ids and shared:
                            self._tied.append((sub, name))

        owned = stage_blocks(len(blocks), self.stages, self.stage, costs)
        self.block_range = owned
        for index in range(len(blocks)):
            if index not in owned:
                blocks[index] = Absent()
        if not self.is_first:
            for name in first:
                setattr(model, name, Absent())
        if not self.is_last:
            for name in last:
                setattr(model, name, Absent())

    def _tied_params(self) -> list[nn.Parameter]:
        # through the module: materializing a meta model replaces the Parameters
        return [getattr(module, name) for module, name in self._tied]

    def _other_end(self) -> int:
        return self.stages - 1 if self.is_first else 0

    def finish_init(self) -> None:
        """after initializing a model built from meta: the last stage takes stage 0's shared weights."""
        if self.stages == 1:
            return
        for param in self._tied_params():
            if self.is_first:
                send_recv(self.mesh, self.dim, send=param.data, dst=self._other_end())
            else:
                send_recv(self.mesh, self.dim, recv=param.data, src=self._other_end())

    def sync(self) -> None:
        """
        add the other end stage's grad to each shared weight's. call after
        the data-parallel sync, which may still be reducing these grads.
        """
        if self.stages == 1:
            return
        for param in self._tied_params():
            if not param.requires_grad:
                continue
            assert param.grad is not None, "a shared weight has no grad on one end stage"
            theirs = torch.empty_like(param.grad)
            other = self._other_end()
            send_recv(self.mesh, self.dim, send=param.grad, dst=other, recv=theirs, src=other)
            param.grad += theirs

    @property
    def shard_dims(self) -> tuple[str, ...]:
        return (self.dim,) if self.stages > 1 else ()

    def shard_dims_of(self, param: nn.Parameter) -> tuple[str, ...]:
        """every param lives on one stage, so the global grad norm sums over pp."""
        return self.shard_dims

    def counts(self, param: nn.Parameter) -> bool:
        """
        whether this rank's copy of `param` counts toward the global grad
        norm: a shared weight is on two stages and must be counted once.
        """
        if self.is_first or self.stages == 1:
            return True
        if self._tied_ids is None:
            self._tied_ids = {id(p) for p in self._tied_params()}
        return id(param) not in self._tied_ids

    def reset_stats(self) -> None:
        self.stats = {"compute": 0.0, "wait": 0.0}

    def _clock(self) -> float:
        if self.sync_stats and self._act_device.type == "cuda":
            torch.cuda.synchronize(self._act_device)
        return time.perf_counter()

    # one training step -----------------------------------------------------

    def step(
        self,
        next_batch: Callable[[], dict[str, torch.Tensor]],
        compute: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        num_microbatches: int,
        before_last_backward: Callable[[], None] | None = None,
        before_backward: Callable[[dict[str, torch.Tensor]], None] | None = None,
    ) -> torch.Tensor:
        """
        forward and backward of `num_microbatches` microbatches through this
        stage, in the schedule's order. grads accumulate in .grad.

        next_batch()     the next microbatch; every stage draws the same ones
        compute(batch)   this stage's forward. on the last stage it returns
                         the scalar loss (already divided by the microbatch
                         count); on the others the model's
                         `return_final_hidden` output. on every stage but the
                         first, batch["inputs_embeds"] is the previous
                         stage's output
        before_last_backward()
                         called before the step's final backward (ddp:
                         requires_sync = True)
        before_backward(batch)
                         called before every backward, with the microbatch
                         it belongs to. a stage's backward comes after later
                         microbatches' forwards, so anything a forward left
                         behind for its backward has to be put back here:
                         fsdp's gathered weights (prepare_backward), and
                         per-batch state that activation checkpointing's
                         re-run of the forward reads (context parallel's
                         documents)

        returns the summed loss on the last stage, 0 on the others.
        """
        m = num_microbatches
        self._m = m
        self._backwards = 0
        self._before_last_backward = before_last_backward
        self._before_backward = before_backward
        self._next_batch, self._compute = next_batch, compute
        # (stage input or None, stage output, microbatch) of forwards awaiting backward
        self._live: deque[tuple[torch.Tensor | None, torch.Tensor, dict]] = deque()
        self._loss = None
        # drawn up front: its shape sizes the buffers activations (and their
        # grads) are received into, the same for every microbatch
        self._first_batch = next_batch()
        self._set_wire(self._first_batch["input_ids"])

        if self.schedule == "gpipe":
            for _ in range(m):
                out = self._forward(self._comm(recv_prev=not self.is_first))
                self._comm(send_next=None if self.is_last else out)
            for _ in range(m):
                grad = self._backward(self._comm(recv_next=not self.is_last))
                self._comm(send_prev=grad)
        else:
            warmup = min(self.stages - self.stage - 1, m)
            steady = m - warmup
            for _ in range(warmup):
                out = self._forward(self._comm(recv_prev=not self.is_first))
                self._comm(send_next=out)
            x = self._comm(recv_prev=not self.is_first) if steady > 0 else None
            for i in range(steady):
                out = self._forward(x)
                # the last stage has nobody downstream: its loss needs no grad
                out_grad = None if self.is_last else self._comm(send_next=out, recv_next=True)
                grad = self._backward(out_grad)
                more = i < steady - 1
                x = self._comm(send_prev=grad, recv_prev=more and not self.is_first)
            for _ in range(warmup):
                grad = self._backward(self._comm(recv_next=True))
                self._comm(send_prev=grad)

        assert not self._live, "pp schedule left a forward without its backward"
        loss = self._loss
        self._next_batch = self._compute = self._loss = None
        self._before_last_backward = self._before_backward = None
        return loss if loss is not None else torch.zeros((), device=self._act_device)

    def _set_wire(self, ids: torch.Tensor) -> None:
        batch_seq = tuple(ids.shape)
        if self.wire_shape is not None:
            batch_seq = tuple(self.wire_shape(batch_seq))
        self._act_shape = (*batch_seq, self.hidden_dim)
        self._act_device = ids.device

    @torch.no_grad()
    def evaluate(
        self,
        batches: Iterable[dict[str, torch.Tensor]],
        compute: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    ) -> torch.Tensor:
        """
        forward only: each of `batches` through this stage, one at a time, no
        backward. `compute` as for step(), except that the last stage's loss
        is not divided by anything. returns the summed loss on the last
        stage, 0 on the others. every stage must be given the same batches.
        """
        total = None
        for batch in batches:
            self._set_wire(batch["input_ids"])
            x = self._comm(recv_prev=not self.is_first)
            if x is not None:
                batch = {**batch, "inputs_embeds": x}
            out = compute(batch)
            if self.is_last:
                total = out if total is None else total + out
            else:
                self._comm(send_next=out)
        return total if total is not None else torch.zeros((), device=self._act_device)

    def _comm(self, send_next=None, send_prev=None, recv_prev=False, recv_next=False):
        """
        one batched exchange with the neighbours; returns what was received
        (None if nothing was). activations go to / come from the next stage's
        side as (send_next, recv_prev), grads as (send_prev, recv_next). at
        most one send and one recv, and they pair up with the neighbour's:
        (send_next, recv_next) with the next stage's (send_prev, recv_prev).
        """
        if self.is_first:
            send_prev, recv_prev = None, False
        if self.is_last:
            send_next, recv_next = None, False
        assert send_next is None or send_prev is None
        assert not (recv_prev and recv_next)
        send = send_next if send_next is not None else send_prev
        dst = self.stage + 1 if send_next is not None else self.stage - 1
        recv = None
        if recv_prev or recv_next:
            recv = torch.empty(self._act_shape, dtype=self.act_dtype, device=self._act_device)
        if send is None and recv is None:
            return None
        if send is not None:
            assert tuple(send.shape) == self._act_shape and send.dtype == self.act_dtype, (
                f"pp stage {self.stage} sends {tuple(send.shape)} {send.dtype}, the protocol is "
                f"{self._act_shape} {self.act_dtype}"
            )
        start = self._clock()
        send_recv(
            self.mesh, self.dim,
            send=send, dst=dst if send is not None else None,
            recv=recv, src=(self.stage - 1 if recv_prev else self.stage + 1) if recv is not None else None,
        )
        self.stats["wait"] += self._clock() - start
        return recv

    def _forward(self, x: torch.Tensor | None) -> torch.Tensor:
        batch = self._first_batch if self._first_batch is not None else self._next_batch()
        self._first_batch = None
        start = self._clock()
        out = self._compute(batch if x is None else {**batch, "inputs_embeds": x.requires_grad_(True)})
        self._live.append((x, out, batch))
        self.stats["compute"] += self._clock() - start
        if self.is_last:
            loss = out.detach()
            self._loss = loss if self._loss is None else self._loss + loss
            return out
        return out.detach()

    def _backward(self, out_grad: torch.Tensor | None) -> torch.Tensor | None:
        """backward of the oldest live forward; returns the grad of its input."""
        if self._backwards == self._m - 1 and self._before_last_backward is not None:
            self._before_last_backward()
        x, out, batch = self._live.popleft()
        if self._before_backward is not None:
            self._before_backward(batch)
        self._backwards += 1
        start = self._clock()
        if self.is_last:
            out.backward()
        else:
            out.backward(out_grad)
        self.stats["compute"] += self._clock() - start
        return None if x is None else x.grad
