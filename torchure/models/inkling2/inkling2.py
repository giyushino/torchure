"""
self contained inkling 2 mini (thinking machines lab, 2026-11): the text
decoder, at the released size by default (26.1B total; the vision tower and
the mtp drafter are not built).

a looped sparse-moe transformer: 24 layers in four blocks of six, and the
two middle blocks (layers 6..17) run three times with shared weights, so a
token makes 48 layer visits through 24 layers of weights. follows the
reference in transformers (`models/inkling2_loop`):

  - looping. every pass through the core starts from the SAME input, the
    output of layers 0..5. passes talk through messages: in pass p > 1 each
    core layer reads the previous pass's block sums with four learned
    queries of its own (one message each for its query, key, value and moe
    input), and a rank-64 gate mixes each in:
        h <- (1 - tanh(forget)) * h + tanh(write) * message
    only the last pass's output goes on to layers 18..23.
  - block attention residuals. a layer's input is not the running residual
    but a softmax mix (a learned query per sublayer over rmsnormed sources)
    of the embedding, every finished block's sum and the current block's
    partial sum. full-attention layers mix three inputs, for q, k and v.
    the mix returns normalized values. the final norm reads one more mix.
  - attention. 5 sliding-window layers (1024) then 1 full layer per block,
    24 query / 8 kv heads. no rope: positions come from a learned relative
    bias (each query mixes a bank of bias-vs-distance profiles, up to 1024
    tokens back) and from short causal convs (k=4) on keys and values, with
    per-token taps in the full layers. queries and keys are l2-clipped, not
    normed; values are rmsnormed. every query also has a sink logit that
    only absorbs probability, and the output is gated by a sigmoid of the
    layer input. full layers scale queries by 1 + 0.1 log(pos / 8192) past
    position 8192.
  - moe. sigmoid router, top 8 of 128 softcapped-swiglu experts, the picked
    scores renormalised and scaled by 8. no shared expert. load balancing
    is aux-loss free: a router bias steers the choice (see balance_step).
  - a short causal conv follows attention and the moe; the embedding is
    rmsnormed; the head is untied and the logits are softcapped at 30.

two things are done differently from the reference, for training:

  - the reference materializes (B, H, S, S) scores for every layer. on cuda
    both sliding and full layers use FlexAttention with cached `BlockMask`
    and exact `sigmoid(lse - sink)` scaling; on cpu a sliding layer scores
    chunks of `window` queries against at most `2 * window - 1` keys
    (O(S * window)).
  - the routed experts are one stacked bank driven by a sort and a grouped
    matmul (models/moe.py), which is also what expert parallel shards.

trainer contract, same as qwen3: `blocks`, `norm`, `lm_head.weight`,
`init_weights()`, `tp_plan()`, `activation_checkpointing`,
forward(..., return_final_hidden=True). the core is ONE module in
`self.blocks` (as in models/looped), so fsdp gathers it once per step and
its backward is one unit. the loss has to apply `logit_softcap`; the fused
loss does (loss/fused_linear_ce.py). tp is vocab-only; the scaling paths are
fsdp/dp over `blocks` and expert parallel over the experts (`ep_plan`).
"""

from functools import partial
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from torch.utils.checkpoint import checkpoint

from torchure.models.decode_state import ConvSpec, DecodeState, KVSpec, Plan, VisitState
from torchure.models.layers import (
    FLEX_BLOCK,
    LanguageModel,
    causal_block_mask,
    to_compute_dtype,
)
from torchure.models.moe import (
    ExpertBank,
    GroupedLinear,
    allow_compiled_graphs,
    balance_router_bias,
    sort_by_expert,
)


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    """rmsnorm without a gain."""
    return F.rms_norm(x, x.shape[-1:], eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """scale vectors longer than `threshold` down to it; shorter ones pass."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _depth_mix(
    sources: tuple[torch.Tensor, ...], query: torch.Tensor
) -> list[torch.Tensor]:
    """
    attention over depth: for each row of `query` (Q, D), a softmax mix of the
    sources (B, S, D), weighted by query . source / sqrt(D) at every position.
    the sources are already rmsnormed, so each is normalized once however
    many layers read it.
    """
    scale = query.shape[-1] ** -0.5
    scores = torch.stack([F.linear(s, query.to(s.dtype)) for s in sources])   # (N, B, S, Q)
    alpha = (scores.float() * scale).softmax(dim=0).to(sources[0].dtype)
    return [
        sum(alpha[i, ..., j : j + 1] * s for i, s in enumerate(sources))
        for j in range(query.shape[0])
    ]


_depth_mix_compiled = torch.compile(_depth_mix, dynamic=False)


def depth_mix(
    sources: tuple[torch.Tensor, ...], query: torch.Tensor
) -> list[torch.Tensor]:
    if query.is_cuda and not torch.compiler.is_compiling():
        return _depth_mix_compiled(sources, query)
    return _depth_mix(sources, query)


def score_bias(
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    first_query: int,
    first_key: int,
    past_fill: float,
) -> torch.Tensor:
    """
    everything added to the q . k scores of n consecutive queries (the first
    at position `first_query`) against the keys from `first_key` up to the
    last query, plus a final column for the sink: (B, H, n, keys + 1).

    rel_logits (B, H, n, R) is each query's bias per backward distance
    0..R-1, sink (B, H, n) its sink logit. a key after the query gets -inf
    (the causal mask), one R or more back gets `past_fill`: 0, or -inf when
    R is also the attention window.

    no index tensor and no separate mask: with the logits flipped and each
    row followed by n fill entries, re-reading the rows one entry shorter
    shifts row i right by i, which lines every row up by key position.
    """
    B, H, n, R = rel_logits.shape
    width = n + R - 1
    # row i's fill: its first n - 1 - i entries stay in the row, to the right
    # (keys after the query); the rest wrap to the left of row i + 1
    step = torch.arange(n, device=rel_logits.device)
    fill = torch.full((n, n), past_fill, dtype=rel_logits.dtype, device=rel_logits.device)
    fill = fill.masked_fill(step[:, None] + step[None, :] < n - 1, float("-inf"))
    padded = torch.cat([rel_logits.flip(-1), fill.expand(B, H, n, n)], dim=-1)
    skewed = padded.flatten(-2)[..., : n * width].reshape(B, H, n, width)
    # column c is now the key at first_query - (R - 1) + c, in every row
    start = first_key - (first_query - (R - 1))
    if start < 0:
        skewed, start = F.pad(skewed, (-start, 0), value=past_fill), 0
    return torch.cat([skewed[..., start:], sink.unsqueeze(-1)], dim=-1)


# queries scored at a time (see sink_attention). a chunk of n queries is
# scored against every key any of them sees, n + window - 1 (sliding) or all
# before its end (full), so smaller chunks waste fewer masked scores, until
# the per-chunk launches cost more. fwd+bwd at 4 x 4096, 12 heads, h100:
# sliding 21.7 ms at 1024, 19.3 at 512, 25.8 at 128; full 53.9 ms unchunked,
# 34.7 at 512, 48.3 at 128
ATTN_CHUNK = 512

_flex_attention = torch.compile(flex_attention, dynamic=False)


def _flex_sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    window: int | None,
) -> torch.Tensor:
    """
    fused flex attention with relative bias and exact sink scaling. a sink
    key/value of zero with logit s multiplies the un-sinked output by
    exp(lse) / (exp(lse) + exp(s)) = sigmoid(lse - s), avoiding materialized
    score matrices and the chunked loop.
    """
    R = rel_logits.shape[-1]
    bm = causal_block_mask(q.shape[2], window, q.device)

    def score_mod(score, b, h, q_idx, kv_idx):
        dist = q_idx - kv_idx
        in_range = (dist >= 0) & (dist < R)
        safe = torch.where(in_range, dist, 0)
        return score + torch.where(in_range, rel_logits[b, h, q_idx, safe], 0.0)

    fn = flex_attention if torch.compiler.is_compiling() else _flex_attention
    out, aux = fn(
        q, k, v,
        score_mod=score_mod,
        block_mask=bm,
        enable_gqa=(q.shape[1] != k.shape[1]),
        return_aux=AuxRequest(lse=True),
    )
    return out * torch.sigmoid(aux.lse - sink.float()).to(out.dtype).unsqueeze(-1)


def sink_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    window: int | None = None,
    key_mask: torch.Tensor | None = None,
    chunk: int | None = None,
) -> torch.Tensor:
    """
    causal grouped-query attention with a relative position bias and a sink.

    q (B, H, S, d); k, v (B, K, S, d) with H a multiple of K; rel_logits
    (B, H, S, R): each query's bias per backward distance 0..R-1, zero
    further back; sink (B, H, S), one more logit per query that takes
    probability and returns nothing. `window`: a query sees itself and the
    window - 1 tokens before it (R must then be the window). key_mask (B, S)
    bool, False on padding. returns (B, H, S, d).

    on cuda without padding or an explicit chunk size, uses flex attention
    with exact sigmoid(lse - sink) scaling. otherwise scores queries `chunk`
    at a time against only the keys their chunk can see.
    """
    B, H, S, d = q.shape
    K = k.shape[1]
    assert window is None or rel_logits.shape[-1] == window, "a sliding layer's bias spans its window"
    if q.is_cuda and key_mask is None and chunk is None and S >= FLEX_BLOCK:
        return _flex_sink_attention(q, k, v, rel_logits, sink, window)
    past_fill = 0.0 if window is None else float("-inf")
    chunk = chunk or min(window or S, ATTN_CHUNK)
    q = q * d ** -0.5
    zero = k.new_zeros(B, K, 1, d)
    # split once: slicing each chunk out separately makes backward scatter
    # every chunk into a fresh full-size gradient, and rel_logits is the
    # largest tensor here (S x R per head)
    q_chunks, rel_chunks, sink_chunks = (t.split(chunk, dim=2) for t in (q, rel_logits, sink))
    out = []
    for i, start in enumerate(range(0, S, chunk)):
        end = min(start + chunk, S)
        first = 0 if window is None else max(0, start - window + 1)
        n, m = end - start, end - first + 1
        bias = score_bias(rel_chunks[i].float(), sink_chunks[i].float(), start, first, past_fill)
        if key_mask is not None:
            padding = F.pad(~key_mask[:, None, None, first:end], (0, 1))
            bias = bias.masked_fill(padding, float("-inf"))
        keys = torch.cat([k[:, :, first:end], zero], dim=2)             # (B, K, m, d)
        values = torch.cat([v[:, :, first:end], zero.to(v.dtype)], dim=2)
        scores = q_chunks[i].reshape(B, K, H // K, n, d) @ keys[:, :, None].transpose(-1, -2)
        # (a bf16 score plus the fp32 bias is fp32, for the softmax)
        probs = (scores.reshape(B, H, n, m) + bias).softmax(dim=-1).to(v.dtype)
        mixed = probs.reshape(B, K, H // K, n, m) @ values[:, :, None]
        out.append(mixed.reshape(B, H, n, d))
    return out[0] if len(out) == 1 else torch.cat(out, dim=2)


class ShortConv(nn.Module):
    """
    causal depthwise conv plus the input, scaled to keep the variance:
    `(x_t + sum_lag taps[lag] * x_{t - lag}) / sqrt(kernel + 1)`.

    dynamic (`tap_dim` given): each token adds its own taps to the static
    ones, projected from `taps_from` (the layer input) and shared within a
    head; the scale is then 1 / sqrt(2 * kernel + 1).

    written as a window product, not F.conv1d: cudnn's depthwise backward
    is several times slower.
    """

    def __init__(self, width: int, kernel: int, tap_dim: int | None = None, num_heads: int = 1):
        super().__init__()
        self.kernel = kernel
        self.num_heads = num_heads
        # taps[lag] weights the token `lag` steps back
        self.taps = nn.Parameter(torch.empty(kernel, width))
        self.tap_proj = (
            nn.Linear(tap_dim, num_heads * kernel, bias=False) if tap_dim is not None else None
        )
        self.out_scale = ((1 if tap_dim is None else 2) * kernel + 1) ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        taps_from: torch.Tensor | None = None,
        state: VisitState | None = None,
        name: str = "",
    ) -> torch.Tensor:
        """state / name: when decoding, where the inputs before x are kept."""
        B, S, width = x.shape
        if state is None:
            # padding is zeros to the conv, like the tokens before the sequence
            context = x if key_mask is None else x * key_mask[:, :, None].to(x.dtype)
            context = F.pad(context, (0, 0, self.kernel - 1, 0))
        else:
            # (right padding comes after every real token: no need to zero it)
            context = state.conv(name, x)
        # (B, S, width, kernel), the last dim running back in time
        windows = context.unfold(1, self.kernel, 1).flip(-1)
        taps = self.taps.t().to(x.dtype)                                 # (width, kernel)
        if self.tap_proj is not None:
            dynamic = self.tap_proj(taps_from).reshape(B, S, self.num_heads, 1, self.kernel)
            taps = taps.reshape(self.num_heads, -1, self.kernel) + dynamic
            taps = taps.reshape(B, S, width, self.kernel)
        return ((windows * taps).sum(dim=-1) + x) * self.out_scale


class InklingAttention(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        # None: a full-attention layer (dynamic convs, log scaling)
        window: int | None,
        rel_dim: int,
        rel_extent: int,
        conv_kernel: int,
        log_scale_floor: int,
        log_scale_alpha: float,
        norm_eps: float,
    ):
        super().__init__()
        assert num_heads % num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.window = window
        self.rel_dim = rel_dim
        self.norm_eps = norm_eps
        self.log_scale_floor = log_scale_floor
        self.log_scale_alpha = log_scale_alpha
        # 2 sqrt(d): 22.63 for the q/k heads, 8 for the relative states
        self.qk_clip = 2 * math.sqrt(head_dim)
        self.rel_clip = 2 * math.sqrt(rel_dim)
        q_out, kv_out = num_heads * head_dim, num_kv_heads * head_dim

        self.q_proj = nn.Linear(emb_dim, q_out, bias=False)
        self.k_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.v_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.o_proj = nn.Linear(q_out, emb_dim, bias=False)
        self.q_scale = nn.Parameter(torch.ones(num_heads, head_dim))
        # a full layer's key / value convs have per-token taps
        tap_dim = emb_dim if window is None else None
        self.k_conv = ShortConv(kv_out, conv_kernel, tap_dim, num_kv_heads)
        self.v_conv = ShortConv(kv_out, conv_kernel, tap_dim, num_kv_heads)
        self.out_gate = nn.Linear(emb_dim, q_out, bias=False)
        self.sink_proj = nn.Linear(emb_dim, num_heads, bias=False)
        # relative position bias: per-head states mixing a bank of
        # bias-vs-distance profiles. a sliding layer's reaches its window
        self.rel_proj = nn.Linear(emb_dim, num_heads * rel_dim, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(num_heads, rel_dim))
        self.rel_bank = nn.Parameter(torch.empty(rel_dim, rel_extent if window is None else window))

    def forward(
        self,
        x: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        key_mask: torch.Tensor | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        """x is the query-side input: it also drives the bias, the sink and the gate."""
        B, S, _ = x.shape
        H, K, d = self.num_heads, self.num_kv_heads, self.head_dim

        q = l2_clip(self.q_proj(x).reshape(B, S, H, d).float() * self.q_scale, self.qk_clip)
        rel = self.rel_proj(x).reshape(B, S, H, self.rel_dim).float() * self.rel_scale
        rel = l2_clip(rel, self.rel_clip)
        if self.window is None and state is not None:
            # by true position, however few tokens this call has. always
            # computed (it is exactly 1 up to the floor): no branch on data
            position = (state.position_ids + 1) / self.log_scale_floor
            tau = 1.0 + self.log_scale_alpha * torch.log(position.clamp(min=1.0))
            q, rel = q * tau[:, :, None, None], rel * tau[:, :, None, None]
        elif self.window is None and S > self.log_scale_floor:
            position = torch.arange(1, S + 1, device=x.device) / self.log_scale_floor
            tau = 1.0 + self.log_scale_alpha * torch.log(position.clamp(min=1.0))
            q, rel = q * tau[:, None, None], rel * tau[:, None, None]
        k = self.k_conv(self.k_proj(k_in), key_mask, k_in, state, "k").reshape(B, S, K, d)
        k = l2_clip(k.float(), self.qk_clip)
        v = self.v_conv(self.v_proj(v_in), key_mask, v_in, state, "v").reshape(B, S, K, d)
        v = rms(v, self.norm_eps)

        dtype = v.dtype
        q, k, v = q.to(dtype).transpose(1, 2), k.to(dtype).transpose(1, 2), v.transpose(1, 2)
        rel_logits = (rel.to(dtype) @ self.rel_bank.to(dtype)).transpose(1, 2)
        sink = self.sink_proj(x).transpose(1, 2)
        if state is None:
            out = sink_attention(q, k, v, rel_logits, sink, self.window, key_mask)
        else:
            out = state.attend("kv", q, k, v, rel_logits=rel_logits, sink=sink)
        out = out.transpose(1, 2).reshape(B, S, H * d)
        return self.o_proj(out * torch.sigmoid(self.out_gate(x)))


def _softcapped_swiglu(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    return (
        gate_softcap * torch.tanh(gate / gate_softcap) * torch.sigmoid(gate)
    ) * (up_softcap * torch.tanh(up / up_softcap))


class InklingMoE(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        expert_dim: int,
        num_experts: int,
        experts_per_token: int,
        route_scale: float,
        gate_softcap: float,
        up_softcap: float,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.experts_per_token = experts_per_token
        self.route_scale = route_scale
        self.gate_softcap = gate_softcap
        self.up_softcap = up_softcap
        self.router = nn.Linear(emb_dim, num_experts, bias=False)
        # aux-loss-free balancing: added to the scores only to pick experts,
        # and moved by Inkling2.balance_step, not by gradient
        self.register_buffer("router_bias", torch.zeros(num_experts))
        # tokens each expert got since the last balance_step
        self.register_buffer("load", torch.zeros(num_experts), persistent=False)
        self.experts = ExpertBank(
            num_experts, emb_dim, expert_dim, emb_dim,
            partial(_softcapped_swiglu, gate_softcap=gate_softcap, up_softcap=up_softcap),
        )

    def _act(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        # swiglu whose sigmoid sees the raw gate; the softcaps bound the
        # linear gate factor and `up`, so the output is bounded by their product
        return (
            self.gate_softcap * torch.tanh(gate / self.gate_softcap) * torch.sigmoid(gate)
        ) * (self.up_softcap * torch.tanh(up / self.up_softcap))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        # (a norm's fp32 gain made x fp32; the bank's fast path is bf16)
        z = to_compute_dtype(x).reshape(B * S, D)
        scores = torch.sigmoid(self.router(z).float())
        _, indices = (scores + self.router_bias.float()).topk(self.experts_per_token, dim=-1)
        # mixing weights come from the unbiased scores of the picked experts
        picked = scores.gather(-1, indices)
        weights = picked / (picked.sum(dim=-1, keepdim=True) + 1e-20) * self.route_scale

        # the (token, expert) pairs, grouped by expert
        token, slot, counts = sort_by_expert(indices, self.num_experts)
        if torch.is_grad_enabled():
            # count only training passes, not eval. (a checkpointed layer
            # counts twice, forward and re-run; balance_step reads ratios)
            self.load += counts
        routed = self.experts(z[token], counts)
        routed = routed * weights[token, slot].unsqueeze(-1).to(routed.dtype)
        return torch.zeros_like(z).index_add_(0, token, routed.to(z.dtype)).reshape(B, S, D)


class MessageGate(nn.Module):
    """`(1 - forget) * h + write * message`, both gates a tanh of a low-rank read of the two."""

    def __init__(self, emb_dim: int, rank: int, norm_eps: float):
        super().__init__()
        self.norm_eps = norm_eps
        self.down_proj = nn.Linear(2 * emb_dim, rank, bias=False)
        self.forget_proj = nn.Linear(rank, emb_dim, bias=False)
        self.write_proj = nn.Linear(rank, emb_dim, bias=False)

    def forward(self, h: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        read = self.down_proj(torch.cat([rms(h, self.norm_eps), rms(message, self.norm_eps)], dim=-1))
        forget = torch.tanh(self.forget_proj(read))
        write = torch.tanh(self.write_proj(read))
        return (1 - forget) * h + write * message


class InklingLayer(nn.Module):
    def __init__(
        self,
        index: int,
        emb_dim: int,
        attn: InklingAttention,
        ffn: InklingMoE,
        block_size: int,
        conv_kernel: int,
        # a core layer: the gates for the messages of the pass before
        gate_rank: int | None,
        norm_eps: float,
    ):
        super().__init__()
        self.attn = attn
        self.ffn = ffn
        self.norm_eps = norm_eps
        # the first layer of a block: its input is the previous block's sum
        self.is_boundary = index % block_size == 0
        # a full layer mixes (and norms) separate inputs for q, k and v
        streams = 3 if attn.window is None else 1
        # layer 0 reads the embedding as it is
        self.attn_res_q = nn.Parameter(torch.zeros(streams, emb_dim)) if index > 0 else None
        self.ffn_res_q = nn.Parameter(torch.zeros(1, emb_dim))
        self.attn_norms = nn.ModuleList(nn.RMSNorm(emb_dim, eps=norm_eps) for _ in range(streams))
        self.norm2 = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.attn_conv = ShortConv(emb_dim, conv_kernel)
        self.ffn_conv = ShortConv(emb_dim, conv_kernel)
        # for the q, k, v and moe inputs
        self.message_gates = (
            nn.ModuleList(MessageGate(emb_dim, gate_rank, norm_eps) for _ in range(4))
            if gate_rank is not None else None
        )

    def forward(
        self,
        x: torch.Tensor,
        sources: tuple[torch.Tensor, ...],
        key_mask: torch.Tensor | None = None,
        messages: tuple[torch.Tensor, ...] | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        """
        x: the current block's partial sum; at a block boundary, the previous
        block's finished sum. sources: the rmsnormed embedding and finished
        block sums (at a boundary, `x` is already the last of them).
        returns the block's partial sum after this layer.
        """
        if self.attn_res_q is None:
            inputs = [x]
        elif self.is_boundary:
            inputs = depth_mix(sources, self.attn_res_q)
        else:
            inputs = depth_mix((*sources, rms(x, self.norm_eps)), self.attn_res_q)
        if messages is not None:
            inputs = [
                gate(inputs[i % len(inputs)], messages[i])
                for i, gate in enumerate(self.message_gates[:3])
            ]
        norms = self.attn_norms
        inputs = [norms[i % len(norms)](h) for i, h in enumerate(inputs)]
        q_in, k_in, v_in = inputs if len(inputs) == 3 else inputs * 3

        out = self.attn(q_in, k_in, v_in, key_mask, state)
        out = self.attn_conv(out, key_mask, None, state, "attn_out")
        partial = out if self.is_boundary else x + out

        h = depth_mix((*sources, rms(partial, self.norm_eps)), self.ffn_res_q)[0]
        if messages is not None:
            h = self.message_gates[3](h, messages[3])
        return partial + self.ffn_conv(self.ffn(self.norm2(h)), key_mask, None, state, "ffn_out")


    def decode_spec(self) -> dict:
        """the state of one visit of this layer."""
        attn = self.attn
        d = attn.head_dim
        width = self.attn_conv.taps.shape[1]
        return {
            "kv": KVSpec(attn.num_kv_heads, d, d, attn.window),
            "k": ConvSpec(attn.num_kv_heads * d, attn.k_conv.kernel),
            "v": ConvSpec(attn.num_kv_heads * d, attn.v_conv.kernel),
            "attn_out": ConvSpec(width, self.attn_conv.kernel),
            "ffn_out": ConvSpec(width, self.ffn_conv.kernel),
        }


def run_layers(
    layers,
    x: torch.Tensor,
    sources: tuple[torch.Tensor, ...],
    key_mask: torch.Tensor | None,
    norm_eps: float,
    use_checkpoint: bool,
    previous: tuple[torch.Tensor, ...] | None = None,
    message_q: torch.Tensor | None = None,
    state: DecodeState | None = None,
    visit: int = 0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """
    `layers` in order; returns the last partial sum and the sources, grown at
    each block boundary. previous / message_q: the last pass's (rmsnormed)
    block sums and each layer's queries over them, in a core's later passes.
    state / visit: when decoding, and the index of the first layer's visit.
    """
    for i, layer in enumerate(layers):
        if layer.is_boundary:
            sources = (*sources, rms(x, norm_eps))
        messages = None if previous is None else tuple(depth_mix(previous, message_q[i]))
        if use_checkpoint:
            x = checkpoint(layer, x, sources, key_mask, messages, use_reentrant=False)
        else:
            x = layer(x, sources, key_mask, messages,
                      None if state is None else state.visit(visit + i))
    return x, sources


class InklingCore(nn.Module):
    """
    the looped layers, `num_passes` times. every pass starts from the same
    input; from the second on, each layer gets four messages mixed (with its
    own queries) from the previous pass's block sums.
    """

    def __init__(self, layers: list[InklingLayer], num_passes: int, emb_dim: int, norm_eps: float):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.num_passes = num_passes
        self.norm_eps = norm_eps
        # per layer: queries for its q, k, v and moe messages
        self.message_q = nn.Parameter(torch.zeros(len(layers), 4, emb_dim))
        # set per forward by Inkling2.run_block
        self.activation_checkpointing = False

    def compile_units(self, checkpointing: bool = False) -> list[nn.Module]:
        """
        compile each inner layer rather than the outer loop: with activation
        checkpointing dynamo does not trace into `checkpoint(layer, ...)`, so
        compiling `core.forward` leaves all 36 core visits eager (inkling2
        mini 2b, one h100, micro 4: 5.1k -> 8.5k tok/s).
        """
        return list(self.layers)

    def forward(
        self,
        x: torch.Tensor,
        sources: tuple[torch.Tensor, ...],
        key_mask: torch.Tensor | None = None,
        state: DecodeState | None = None,
        visit: int = 0,
    ) -> tuple[torch.Tensor, ...]:
        """
        returns (the last pass's partial sum, *the rmsnormed sums of the
        blocks it finished after its first): what the layers after the loop
        add to their sources.
        """
        previous = None
        for p in range(self.num_passes):
            h, grown = run_layers(
                self.layers, x, sources, key_mask, self.norm_eps,
                # per layer application: checkpointing the whole core would
                # recompute (and hold) every pass at once
                self.activation_checkpointing, previous, self.message_q,
                state, visit + p * len(self.layers),
            )
            # past the given sources and this pass's entry (x itself)
            finished = grown[len(sources) + 1 :]
            previous = (*finished, rms(h, self.norm_eps))
        return (h, *finished)


class Inkling2(LanguageModel):
    parallel_axes = frozenset(("tp", "ep"))

    def __init__(
        self,
        num_layers: int = 24,
        emb_dim: int = 2304,
        num_heads: int = 24,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        # the tokenizer has 200058 entries; the checkpoint pads to this
        vocab_size: int = 201_024,
        # layers per attention-residual block; the last of each is full attention
        block_size: int = 6,
        # layers [loop_start, loop_end) run num_passes times
        loop_start: int = 6,
        loop_end: int = 18,
        num_passes: int = 3,
        gate_rank: int = 64,
        sliding_window: int = 1024,
        rel_dim: int = 16,
        rel_extent: int = 1024,
        conv_kernel: int = 4,
        num_experts: int = 128,
        experts_per_token: int = 8,
        expert_dim: int = 1152,
        route_scale: float = 8.0,
        gate_softcap: float = 4.0,
        up_softcap: float = 25.0,
        logit_softcap: float | None = 30.0,
        log_scale_floor: int = 8192,
        log_scale_alpha: float = 0.1,
        norm_eps: float = 1e-6,
        router_bias_rate: float = 1e-3,
    ):
        super().__init__()
        assert num_passes >= 1, f"num_passes {num_passes} must be at least 1"
        assert 0 < loop_start < loop_end <= num_layers, (
            f"the loop [{loop_start}, {loop_end}) must leave a layer before it "
            f"and fit in {num_layers} layers"
        )
        assert loop_start % block_size == 0 and loop_end % block_size == 0, (
            f"the loop [{loop_start}, {loop_end}) must cover whole blocks of {block_size} layers"
        )
        self.emb_dim = emb_dim
        self.norm_eps = norm_eps
        self.logit_softcap = logit_softcap
        # how far balance_step moves a router bias per optimizer step
        self.router_bias_rate = router_bias_rate
        # layer visits per token; sets the residual init scale
        self.depth = num_layers + (num_passes - 1) * (loop_end - loop_start)

        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.emb_norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        layers = []
        for i in range(num_layers):
            full = (i + 1) % block_size == 0
            attn = InklingAttention(
                emb_dim, num_heads, num_kv_heads, head_dim,
                None if full else sliding_window, rel_dim, rel_extent, conv_kernel,
                log_scale_floor, log_scale_alpha, norm_eps,
            )
            ffn = InklingMoE(
                emb_dim, expert_dim, num_experts, experts_per_token, route_scale,
                gate_softcap, up_softcap,
            )
            looped = loop_start <= i < loop_end
            layers.append(InklingLayer(
                i, emb_dim, attn, ffn, block_size, conv_kernel,
                gate_rank if looped else None, norm_eps,
            ))
        core = InklingCore(layers[loop_start:loop_end], num_passes, emb_dim, norm_eps)
        self.blocks = nn.ModuleList([*layers[:loop_start], core, *layers[loop_end:]])
        # an index, not a submodule attribute: registering the core twice
        # would duplicate its weights in the state_dict
        self.core_index = loop_start
        # a layer's graph depends on its place in its block, how many sources
        # it mixes and, in the core, whether it gets messages (passes 2+)
        allow_compiled_graphs(num_layers + (loop_end - loop_start))
        self.final_res_q = nn.Parameter(torch.zeros(1, emb_dim))
        self.norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        # untied
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)

    @property
    def core(self) -> InklingCore:
        return self.blocks[self.core_index]

    def layers(self) -> list[InklingLayer]:
        """every distinct layer, in depth order (the core's once)."""
        out = []
        for block in self.blocks:
            out += list(block.layers) if isinstance(block, InklingCore) else [block]
        return out

    def init_weights(self, std: float = 0.02) -> None:
        """same contract as qwen3: every param/buffer set, elementwise."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding, GroupedLinear)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, ShortConv):
                # a dynamic conv starts from its per-token taps alone
                if module.tap_proj is None:
                    nn.init.normal_(module.taps, mean=0.0, std=std)
                else:
                    nn.init.zeros_(module.taps)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
        for name, param in self.named_parameters():
            # the depth mixes start uniform
            if name.endswith(("res_q", "message_q")):
                nn.init.zeros_(param)
            elif name.endswith(("q_scale", "rel_scale")):
                nn.init.ones_(param)
            elif name.endswith("rel_bank"):
                nn.init.normal_(param, mean=0.0, std=std)
        for name, buf in self.named_buffers():
            if name.endswith(("router_bias", "load")):
                buf.zero_()

        residual_scale = (2 * self.depth) ** -0.5
        for layer in self.layers():
            layer.attn.o_proj.weight.data.mul_(residual_scale)
            layer.ffn.experts.down.weight.data.mul_(residual_scale)

    def decode_plan(self) -> Plan:
        """
        one entry per layer visit: every pass through the core has its own.
        depth mixes and messages combine values of one token, so a later call
        recomputes them and they are not state.
        """
        plan = []
        for block in self.blocks:
            looped = isinstance(block, InklingCore)
            layers = list(block.layers) * block.num_passes if looped else [block]
            plan += [layer.decode_spec() for layer in layers]
        return plan

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        """
        vocab only. the tp engine shards (b, s, d) regions with one input, and
        a layer here reads up to three depth-mixed inputs plus messages and
        dispatches to experts, so layer weights stay replicated over tp and
        dp/fsdp/ep do the sharding. no regions, so the trainer turns sequence
        parallel off for this model.
        """
        return {
            "column": [], "row": [], "regions": [], "shared": [],
            "embeddings": [self.token_emb],
            "heads": [self.lm_head],
            "vocab": [self.token_emb, self.lm_head] if vocab_parallel else [],
            "seq_local": [],
        }

    def cp_plan(self) -> dict:
        raise NotImplementedError(
            "context parallel is not supported for inkling2: the ring kernel has no "
            "relative position bias or sink, and the short convs read the tokens "
            "before a chunk, which live on another rank"
        )

    def pp_plan(self) -> dict:
        raise NotImplementedError(
            "pipeline parallel is not supported for inkling2 yet: a layer reads every "
            "earlier block's sum, so a stage boundary would carry a list of "
            "activations, and pp passes one tensor per microbatch"
        )

    def moe_layers(self) -> list[InklingMoE]:
        return [layer.ffn for layer in self.layers()]

    def ep_plan(self) -> list[ExpertBank]:
        """
        the expert banks expert parallel shards across the mesh's ep axis.
        everything else (routers, attention, gates) stays dense.
        """
        return [moe.experts for moe in self.moe_layers()]

    def balance_step(self, reduce=None) -> dict[str, torch.Tensor]:
        """
        router-bias load balancing over every moe layer (moe.balance_router_bias).
        a core layer's load counts each pass.
        """
        return balance_router_bias(self.moe_layers(), self.router_bias_rate, reduce)

    def run_block(self, block: nn.Module, x: torch.Tensor, sources, key_mask,
                  state: DecodeState | None = None, visit: int = 0):
        use_checkpoint = self.activation_checkpointing and torch.is_grad_enabled()
        if isinstance(block, InklingCore):
            block.activation_checkpointing = use_checkpoint
            h, *finished = block(x, sources, key_mask, state, visit)
            # the core's entry and the blocks its last pass finished
            return h, (*sources, rms(x, self.norm_eps), *finished)
        return run_layers([block], x, sources, key_mask, self.norm_eps, use_checkpoint,
                          state=state, visit=visit)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        state: DecodeState | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        x: token ids (B, S). attention_mask (B, S), False on padding: padded
        tokens are not attended to and are zeros to the convs. positions are
        the row index either way (there is no absolute position).
        state: what earlier calls left behind (models/decode_state.py); x is
        then the tokens after it, and padding is state.valid.
        """
        assert state is None or attention_mask is None, "decoding takes its padding from state.valid"
        key_mask = None if attention_mask is None else attention_mask.bool()
        # (cast after the norm: its fp32 gain would make the stream fp32)
        h = to_compute_dtype(self.emb_norm(self.token_emb(x)))
        hidden_states: list[torch.Tensor] = [h] if return_hidden_states else []

        sources: tuple[torch.Tensor, ...] = ()
        visit = 0
        for block in self.blocks:
            h, sources = self.run_block(block, h, sources, key_mask, state, visit)
            visit += len(block.layers) * block.num_passes if isinstance(block, InklingCore) else 1
            if return_hidden_states:
                hidden_states.append(h)
        h = depth_mix((*sources, rms(h, self.norm_eps)), self.final_res_q)[0]

        # for fused lm_head + cross-entropy (torchure/loss/fused_linear_ce.py),
        # which applies the softcap itself
        if return_final_hidden:
            return self.norm(h)

        logits = self.lm_head(self.norm(h))
        if self.logit_softcap is not None:
            logits = self.logit_softcap * torch.tanh(logits.float() / self.logit_softcap)
        if return_hidden_states:
            return logits, hidden_states
        return logits


if __name__ == "__main__":
    with torch.device("meta"):
        model = Inkling2()
    total = sum(p.numel() for p in model.parameters())
    # active in one visit of every layer: everything except the token
    # embedding and the experts a token does not pick
    inactive = model.token_emb.weight.numel()
    for moe in model.moe_layers():
        per_expert = sum(p.numel() for p in moe.experts.parameters()) // moe.num_experts
        inactive += per_expert * (moe.num_experts - moe.experts_per_token)
    full = sum(layer.attn.window is None for layer in model.layers())
    print(f"inkling 2 mini: {total / 1e9:.2f}B total, "
          f"{(total - inactive) / 1e9:.2f}B active per pass (excl. token embedding)")
    print(f"layers: {len(model.layers())} ({len(model.layers()) - full} sliding + {full} full), "
          f"{model.depth} visits per token")
