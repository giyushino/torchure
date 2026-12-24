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
    windows     optional, one per attention module: its sliding window (a
                query sees the `window` most recent positions, itself
                included) or None for full attention

data: all cp ranks of a dp cell read the same batch (the dataloader is keyed
by the dp coordinate, which doesn't include cp) and keep their tokens with
`cp.local(ids)`. labels are shifted on the full row first, then sliced.

document masking (`doc_eos`): each token attends only to earlier tokens of
its own document and positions restart per document, as models/layers.py
doc_mask does on one process. documents are found on the FULL row, which
every cp rank reads anyway: `set_documents(ids)` before the forward. the
ring then masks each K/V block by document as well, and the position hook
hands rope this rank's per-document positions. the model's own doc mask
stays off (it would only see this rank's tokens). the ring uses the
documents of the LAST set_documents call, also when activation checkpointing
re-runs it in backward: a backward that doesn't directly follow its own
forward (pipeline parallel) must call set_documents again first.

loss and grads: cp ranks are data parallel over TOKENS. a rank's loss covers
its own tokens, and its grads are a partial sum of the row's grads. so the
grad sync runs over the dp axes x cp (the mesh's `dp_cp` axis; core/mesh.py),
and `loss_scale` weights each rank's mean loss so that the average over that
axis is the mean over all tokens. CP itself has nothing to sync.

attention kernel: the default `_block_attention` is plain matmul + softmax.
it stores an (S_local x S_local) fp32 score matrix per head per ring step.
`cp.flex` (`--flex-cp`) instead fuses each non-empty block on cuda with
compiled FlexAttention over a cached `BlockMask`, skipping empty hops while
keeping the same ring and compiled LSE merge. the different reduction order
changes bf16 rounding.

compile: the ring is opaque to torch.compile, so a compiled block splits into
graphs around its attention.

tests: uv run tests/context_parallel.py  (gloo/cpu, no gpus needed)
"""

from collections.abc import Iterable
from functools import partial

import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention

from torchure.core.collective import MeshLike, all_reduce, ring_send_recv

LAYOUTS = ("zigzag", "contiguous")
FLEX_BLOCK = 128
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
    Sq), fp32, is the log of its denominator. mask (Sq, Sk) or (B, 1, Sq, Sk)
    bool, True = attend.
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


_flex = torch.compile(flex_attention, dynamic=False)


def _merge_two(out0: torch.Tensor, lse0: torch.Tensor, out1: torch.Tensor, lse1: torch.Tensor) -> torch.Tensor:
    # sigmoid(lse1 - lse0) is exact for two blocks and fuses into one pass
    w1 = torch.sigmoid(lse1 - lse0).unsqueeze(-1).to(out0.dtype)
    return out0 + w1 * (out1 - out0)


def _merge_many(outs: list[torch.Tensor], lses: list[torch.Tensor]) -> torch.Tensor:
    stacked = torch.stack(lses)
    weights = torch.exp(stacked - torch.logsumexp(stacked, dim=0))
    merged = outs[0] * weights[0].unsqueeze(-1).to(outs[0].dtype)
    for out, weight in zip(outs[1:], weights[1:], strict=True):
        merged = merged + out * weight.unsqueeze(-1).to(out.dtype)
    return merged


_merge_two_compiled = torch.compile(_merge_two, dynamic=False)
_merge_many_compiled = torch.compile(_merge_many, dynamic=False)


def _cp_block_mask(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    window: int | None = None,
    q_doc: torch.Tensor | None = None,
    k_doc: torch.Tensor | None = None,
) -> tuple[BlockMask | None, bool]:
    """
    build a BlockMask for one ring hop directly from monotonic global positions
    (and optional per-row monotonic doc ids), skipping empty tiles and using
    full tiles where every pair attends. returns (block_mask, has_any).
    """
    Sq, Sk = len(q_pos), len(k_pos)
    qb = -(-Sq // FLEX_BLOCK)
    kb = -(-Sk // FLEX_BLOCK)
    q_first = torch.arange(qb, device=q_pos.device) * FLEX_BLOCK
    q_last = (q_first + FLEX_BLOCK - 1).clamp_max(Sq - 1)
    k_first = torch.arange(kb, device=k_pos.device) * FLEX_BLOCK
    k_last = (k_first + FLEX_BLOCK - 1).clamp_max(Sk - 1)

    q_lo, q_hi = q_pos[q_first], q_pos[q_last]
    k_lo, k_hi = k_pos[k_first], k_pos[k_last]
    full_tile = (
        (q_last - q_first + 1 == FLEX_BLOCK)[:, None]
        & (k_last - k_first + 1 == FLEX_BLOCK)[None, :]
    )
    some = q_hi[:, None] >= k_lo[None, :]
    every = (q_lo[:, None] >= k_hi[None, :]) & full_tile
    if window is not None:
        some = some & ((q_lo[:, None] - k_hi[None, :]) < window)
        every = every & ((q_hi[:, None] - k_lo[None, :]) < window)

    if q_doc is not None:
        qd_lo, qd_hi = q_doc[:, q_first], q_doc[:, q_last]
        kd_lo, kd_hi = k_doc[:, k_first], k_doc[:, k_last]
        doc_some = (qd_hi[:, :, None] >= kd_lo[:, None, :]) & (kd_hi[:, None, :] >= qd_lo[:, :, None])
        doc_every = (
            (qd_lo[:, :, None] == qd_hi[:, :, None])
            & (kd_lo[:, None, :] == kd_hi[:, None, :])
            & (qd_lo[:, :, None] == kd_lo[:, None, :])
        )
        some = some[None] & doc_some
        every = every[None] & doc_every
    else:
        some = some[None]
        every = every[None]

    if not bool(some.any().item()):
        return None, False

    def ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dense = dense[:, None].to(torch.int32)
        return (
            dense.sum(dim=-1, dtype=torch.int32),
            dense.argsort(dim=-1, descending=True, stable=True).to(torch.int32),
        )

    if q_doc is None and window is None:
        def mask_mod(b, h, q, k):
            return q_pos[q] >= k_pos[k]
    elif q_doc is None:
        def mask_mod(b, h, q, k):
            d = q_pos[q] - k_pos[k]
            return (d >= 0) & (d < window)
    elif window is None:
        def mask_mod(b, h, q, k):
            return (q_pos[q] >= k_pos[k]) & (q_doc[b, q] == k_doc[b, k])
    else:
        def mask_mod(b, h, q, k):
            d = q_pos[q] - k_pos[k]
            return (d >= 0) & (d < window) & (q_doc[b, q] == k_doc[b, k])

    bm = BlockMask.from_kv_blocks(
        *ordered(some & ~every), *ordered(every),
        BLOCK_SIZE=FLEX_BLOCK, mask_mod=mask_mod, seq_lengths=(Sq, Sk),
    )
    return bm, True


def _flex_block(Q, K, V, block_mask):
    # unlike flash SDPA, flex exposes a differentiable log denominator:
    # the ring merge sends gradients through both outputs.
    out, aux = _flex(
        Q, K, V, block_mask=block_mask,
        enable_gqa=True, return_aux=AuxRequest(lse=True),
    )
    # a fully masked block row gets -inf and thus zero merge weight.
    # every query sees at least itself in its own block.
    return out, aux.lse


class CP:
    """
    usage:
        cp = CP(mesh, **model.cp_plan())
        cp.set_documents(ids)                # only matters with doc_eos set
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
        windows: Iterable[int | None] | None = None,
        doc_eos: int | None = None,
    ):
        self.mesh = mesh
        self.dim = dim
        self.group_size = mesh.size(dim)
        self.coord = mesh.coordinate(dim)
        self.causal = causal
        self.flex = False
        self.layout = layout or ("zigzag" if causal else "contiguous")
        assert self.layout in LAYOUTS, f"cp layout {self.layout!r}: expected one of {LAYOUTS}"
        # (local seq len, coordinate, device) -> global positions
        self._index: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        # cached BlockMasks for cp.flex: static (causal/window) and per-batch (doc)
        self._flex_masks: dict[tuple[int, int, int | None, torch.device], tuple[BlockMask | None, bool]] = {}
        self._doc_flex_masks: dict[tuple[int, int, int | None, torch.device], tuple[BlockMask | None, bool]] = {}
        # document masking: the eos id documents end at, and for the rows of
        # the last set_documents() call, each token's document number (B, S,
        # full rows) and this rank's tokens' positions within their document
        assert doc_eos is None or causal, "document masking needs causal attention"
        self.doc_eos = doc_eos
        self._doc: torch.Tensor | None = None
        self._doc_positions: torch.Tensor | None = None
        if self.group_size == 1:
            return
        attention = list(attention)
        windows = [None] * len(attention) if windows is None else list(windows)
        assert len(windows) == len(attention), (
            f"cp plan: {len(windows)} windows for {len(attention)} attention modules"
        )
        assert causal or all(w is None for w in windows), "a sliding window needs causal attention"
        for module, window in zip(attention, windows, strict=True):
            assert hasattr(module, "scaled_self_attention"), (
                f"{type(module).__name__} has no scaled_self_attention to replace"
            )
            module.scaled_self_attention = partial(self._ring_attention, window=window)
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

    def set_documents(self, ids: torch.Tensor) -> None:
        """
        call with each batch's FULL rows (B, S) before the model runs on
        `local(ids)`. with `doc_eos` set it records where the documents are
        (a document ends at, and includes, an eos); otherwise a no-op.
        """
        if self.doc_eos is None or self.group_size == 1:
            return
        B, S = ids.shape
        starts = torch.ones_like(ids, dtype=torch.bool)
        starts[:, 1:] = ids[:, :-1] == self.doc_eos
        idx = torch.arange(S, device=ids.device).expand(B, S)
        positions = idx - torch.where(starts, idx, 0).cummax(dim=1).values
        self._doc = starts.cumsum(dim=1)
        self._doc_positions = positions[:, self.index(S // self.group_size, ids.device)]
        self._doc_flex_masks.clear()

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
            "context parallel needs plain arange positions from the model: no padding "
            "mask, and document masking through CP(doc_eos=...), not the model's own"
        )
        if self.doc_eos is not None:
            assert self._doc_positions is not None and (
                self._doc_positions.shape == position_ids.shape
            ), "document masking under cp: call cp.set_documents(full ids) before the forward"
            # they change every batch
            return (self._doc_positions, *args[1:]), {**kwargs, "cacheable": False}
        index = self.index(position_ids.shape[1], position_ids.device)
        return (index[position_ids], *args[1:]), kwargs

    def _flex_mask(
        self,
        local_len: int,
        src_coord: int,
        window: int | None,
        device: torch.device,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
        q_doc: torch.Tensor | None,
    ) -> tuple[BlockMask | None, bool]:
        key = (local_len, src_coord, window, device)
        cache = self._doc_flex_masks if q_doc is not None else self._flex_masks
        if key not in cache:
            k_doc = self._doc[:, k_pos] if q_doc is not None else None
            cache[key] = _cp_block_mask(q_pos, k_pos, window, q_doc, k_doc)
        return cache[key]

    @torch.compiler.disable
    def _ring_attention(self, Q, K, V, attention_mask=None, window: int | None = None):
        assert attention_mask is None, (
            "context parallel doesn't support attention masks (padding, doc mask)"
        )
        g, mesh, axis = self.group_size, self.mesh, self.dim
        local_len, device = Q.shape[-2], Q.device
        q_pos = self.index(local_len, device)

        q_doc = None
        if self.doc_eos is not None:
            assert self._doc is not None and self._doc.shape == (Q.shape[0], local_len * g), (
                "document masking under cp: call cp.set_documents(full ids) before the forward"
            )
            q_doc = self._doc[:, q_pos]

        kv = torch.stack((K, V))
        outs, lses, skipped = [], [], []
        for step in range(g):
            # launch the next hop first: it flies while this block computes
            hop = _Hop()
            incoming = _RingShift.apply(kv, mesh, axis, hop) if step < g - 1 else None

            src_coord = (self.coord - step) % g
            if self.flex:
                if not self.causal:
                    out, lse = _flex_block(Q, kv[0], kv[1], None)
                    outs.append(out)
                    lses.append(lse)
                else:
                    k_pos = self.index(local_len, device, src_coord)
                    bm, has_any = self._flex_mask(
                        local_len, src_coord, window, device, q_pos, k_pos, q_doc
                    )
                    if has_any:
                        out, lse = _flex_block(Q, kv[0], kv[1], bm)
                        outs.append(out)
                        lses.append(lse)
                    else:
                        # keep the skipped hop in the autograd graph so
                        # _RingShift.backward runs on every rank in lockstep
                        skipped.append(kv)
            else:
                mask = None
                if self.causal:
                    # after `step` hops this rank holds the block of coord - step
                    k_pos = self.index(local_len, device, src_coord)
                    mask = q_pos[:, None] >= k_pos[None, :]
                    if window is not None:
                        mask &= (q_pos[:, None] - k_pos[None, :]) < window
                    if q_doc is not None:
                        # (B, 1, Sq, Sk): same document, per row
                        same = q_doc[:, :, None] == self._doc[:, k_pos][:, None, :]
                        mask = mask[None, None] & same[:, None]
                out, lse = _block_attention(Q, kv[0], kv[1], mask)
                outs.append(out)
                lses.append(lse)

            if incoming is not None:
                hop.work.wait()
                hop.sent = None
                kv = incoming

        if len(outs) == 1:
            merged = outs[0]
        elif len(outs) == 2:
            fn = _merge_two_compiled if Q.is_cuda else _merge_two
            merged = fn(outs[0], lses[0], outs[1], lses[1])
        else:
            fn = _merge_many_compiled if Q.is_cuda else _merge_many
            merged = fn(outs, lses)
        if skipped:
            zero = sum(t.sum() * 0 for t in skipped)
            merged = merged + zero.to(merged.dtype)
        return merged
