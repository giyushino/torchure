"""
context parallel: split one SEQUENCE across the mesh's cp axis, so each rank
holds 1/cp of the tokens of every row. everything token-wise (embedding,
norms, mlp, the loss) then runs on local tokens with no comm. attention is
the one op that mixes tokens, and it becomes ring attention.

ring attention: every rank keeps its queries and passes its keys / values
around the ring. after cp - 1 hops each rank has attended to every K/V block
once. the partial results are merged exactly with their logsumexps:

    out = sum_i exp(lse_i - lse) * out_i,    lse = logsumexp_i(lse_i)

where out_i / lse_i are the attention output and the log of the softmax
denominator over block i alone. backward runs the ring the other way: the
grad of a received K/V block is sent back to the rank that owns it.

layout: under causal attention a contiguous split gives the last rank ~all
the work (late tokens see everything, early tokens nothing). `zigzag` cuts
the sequence into 2*cp chunks and gives rank i chunks i and 2*cp-1-i, so
every rank holds an early and a late chunk and does the same work.
bidirectional attention uses the contiguous split.

    cp=2, 8 chunks of a 16-token row:   rank 0: tokens 0-3, 12-15
                                        rank 1: tokens 4-7, 8-11

this file knows nothing about any model. the model's `cp_plan` names:

    attention   modules with a `scaled_self_attention(Q, K, V, mask)` method
                taking (B, heads, S, head_dim) tensors (gqa ok), rope already
                applied. CP replaces the method
    positions   the modules turning position ids into rope tables (called as
                module(position_ids, ...)). CP rewrites the ids to the GLOBAL
                positions of this rank's tokens
    causal      whether attention is causal

data: all cp ranks of a dp cell read the same batch (the dataloader is keyed
by the dp coordinate, which doesn't include cp) and keep their tokens with
`cp.local(ids)`. labels are shifted on the full row first, then sliced.

loss and grads: cp ranks are data parallel over TOKENS. a rank's loss covers
its own tokens, and its grads are a partial sum of the row's grads. so the
grad sync runs over the dp axes x cp (the mesh's `dp_cp` axis; core/mesh.py),
and `loss_scale` weights each rank's mean loss so that the average over that
axis is the mean over all tokens. CP itself has nothing to sync.

attention kernel: `_block_attention` is plain matmul + softmax, fp32 scores.
it stores an (S_local x S_local) score matrix per head per ring step for
backward, where flash stores none. the flash kernel
(aten._scaled_dot_product_flash_attention) does return the lse, but as a
non-differentiable output, so using it needs a hand-written backward (flash
backward called with the MERGED out / lse). not built.

compile: the ring is opaque to torch.compile, so a compiled block splits into
graphs around its attention.

tests: uv run tests/context_parallel.py  (gloo/cpu, no gpus needed)
"""

from collections.abc import Iterable

import torch
import torch.nn as nn

from torchure.core.collective import MeshLike, all_reduce, ring_send_recv

LAYOUTS = ("zigzag", "contiguous")
# masked scores. finite, so a row with no visible key in one block gets a
# finite lse and an exactly-zero merge weight instead of nans
_MASKED = -1e30


def seq_index(seq_len: int, size: int, coord: int, layout: str) -> torch.Tensor:
    """the global positions of the tokens rank `coord` of `size` holds, ascending."""
    if layout == "contiguous":
        assert seq_len % size == 0, f"cp={size} must divide seq_len {seq_len}"
        chunk = seq_len // size
        return torch.arange(coord * chunk, (coord + 1) * chunk)
    assert seq_len % (2 * size) == 0, (
        f"zigzag context parallel needs seq_len {seq_len} divisible by 2 x cp = {2 * size}"
    )
    chunk = seq_len // (2 * size)
    late = 2 * size - 1 - coord
    return torch.cat((
        torch.arange(coord * chunk, (coord + 1) * chunk),
        torch.arange(late * chunk, (late + 1) * chunk),
    ))


class _Hop:
    """the in-flight state of one async ring hop."""

    def __init__(self):
        self.work = None
        self.sent = None


class _RingShift(torch.autograd.Function):
    """
    forward: send x to the next rank, receive the previous rank's (async; the
    result is garbage until hop.work.wait()). backward: the grad of what this
    rank received belongs to the previous rank, so the ring turns back.
    """

    @staticmethod
    def forward(ctx, x, mesh, axis, hop):
        ctx.mesh, ctx.axis = mesh, axis
        # kept until the wait: the send reads it in the background
        hop.sent = x.contiguous()
        out, hop.work = ring_send_recv(hop.sent, mesh, axis, async_op=True)
        return out

    @staticmethod
    def backward(ctx, grad):
        return ring_send_recv(grad, ctx.mesh, ctx.axis, shift=-1), None, None, None


def _block_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    attention of Q (B, H, Sq, D) over ONE K/V block (B, Hkv, Sk, D), as
    (output, lse): the softmax is normalized within the block, and lse (B, H,
    Sq), fp32, is the log of its denominator. mask (Sq, Sk) bool, True = attend.
    """
    groups = Q.shape[1] // K.shape[1]
    if groups > 1:
        K = K.repeat_interleave(groups, dim=1)
        V = V.repeat_interleave(groups, dim=1)
    scores = (Q @ K.transpose(-1, -2)).float() * Q.shape[-1] ** -0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, _MASKED)
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.exp(scores - lse.unsqueeze(-1))
    if mask is not None:
        # a fully masked row would otherwise attend uniformly; its merge
        # weight is 0 either way, this just keeps the block output clean
        probs = probs.masked_fill(~mask, 0.0)
    return probs.to(V.dtype) @ V, lse


class CP:
    """
    usage:
        cp = CP(mesh, **model.cp_plan())
        ids, labels = cp.local(ids), cp.local(shifted_labels)
        loss = mean_loss_over_local_tokens * cp.loss_scale(num_local_tokens)
        loss.backward(); parallel.sync()     # over the dp_cp axis

    cp composes with ddp / fsdp on the dp axes (they sync grads over dp x cp)
    and with tensor parallel (each tp rank runs the ring over its own heads).
    """

    def __init__(
        self,
        mesh: MeshLike,
        attention: Iterable[nn.Module] = (),
        positions: Iterable[nn.Module] = (),
        causal: bool = True,
        dim: str = "cp",
        layout: str | None = None,
    ):
        self.mesh = mesh
        self.dim = dim
        self.group_size = mesh.size(dim)
        self.coord = mesh.coordinate(dim)
        self.causal = causal
        self.layout = layout or ("zigzag" if causal else "contiguous")
        assert self.layout in LAYOUTS, f"cp layout {self.layout!r}: expected one of {LAYOUTS}"
        # (local seq len, coordinate, device) -> global positions
        self._index: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        if self.group_size == 1:
            return
        for module in attention:
            assert hasattr(module, "scaled_self_attention"), (
                f"{type(module).__name__} has no scaled_self_attention to replace"
            )
            module.scaled_self_attention = self._ring_attention
        for module in positions:
            module.register_forward_pre_hook(self._positions_pre, with_kwargs=True)

    def index(self, local_len: int, device: torch.device, coord: int | None = None) -> torch.Tensor:
        """global positions of the `local_len` tokens rank `coord` (default: this one) holds."""
        coord = self.coord if coord is None else coord
        key = (local_len, coord, device)
        if key not in self._index:
            self._index[key] = seq_index(
                local_len * self.group_size, self.group_size, coord, self.layout
            ).to(device)
        return self._index[key]

    def local(self, x: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """this rank's tokens of a full-sequence tensor, along tensor dim `dim`."""
        if self.group_size == 1:
            return x
        seq_len = x.shape[dim]
        assert seq_len % self.group_size == 0, (
            f"cp={self.group_size} must divide the sequence length {seq_len}"
        )
        return x.index_select(dim, self.index(seq_len // self.group_size, x.device))

    def loss_scale(self, count: torch.Tensor) -> torch.Tensor:
        """
        what to multiply this rank's mean loss over its `count` local tokens
        by: averaged over the cp ranks, the scaled losses are the mean over
        all of the row's tokens. a collective (one scalar over cp).
        """
        if self.group_size == 1:
            return torch.ones((), device=count.device)
        total = all_reduce(count.detach().float(), self.mesh, self.dim, "sum")
        return self.group_size * count / total.clamp_min(1)

    def _positions_pre(self, module: nn.Module, args: tuple, kwargs: dict):
        position_ids = args[0]
        assert kwargs.get("cacheable", False), (
            "context parallel needs plain arange positions: no padding mask, no doc mask"
        )
        index = self.index(position_ids.shape[1], position_ids.device)
        return (index[position_ids], *args[1:]), kwargs

    @torch.compiler.disable
    def _ring_attention(self, Q, K, V, attention_mask=None):
        assert attention_mask is None, (
            "context parallel doesn't support attention masks (padding, doc mask)"
        )
        g, mesh, axis = self.group_size, self.mesh, self.dim
        local_len, device = Q.shape[-2], Q.device
        q_pos = self.index(local_len, device)

        kv = torch.stack((K, V))
        outs, lses = [], []
        for step in range(g):
            # launch the next hop first: it flies while this block computes
            hop = _Hop()
            incoming = _RingShift.apply(kv, mesh, axis, hop) if step < g - 1 else None

            mask = None
            if self.causal:
                # after `step` hops this rank holds the block of coord - step
                k_pos = self.index(local_len, device, (self.coord - step) % g)
                mask = q_pos[:, None] >= k_pos[None, :]
            out, lse = _block_attention(Q, kv[0], kv[1], mask)
            outs.append(out)
            lses.append(lse)

            if incoming is not None:
                hop.work.wait()
                hop.sent = None
                kv = incoming

        lses = torch.stack(lses)
        weights = torch.exp(lses - torch.logsumexp(lses, dim=0))
        merged = outs[0] * weights[0].unsqueeze(-1).to(outs[0].dtype)
        for out, weight in zip(outs[1:], weights[1:], strict=True):
            merged = merged + out * weight.unsqueeze(-1).to(out.dtype)
        return merged
