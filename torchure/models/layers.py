"""
building blocks the model files share: rope, swiglu, the position-id rule,
document masking.

attribute names inside these modules are part of every model's state_dict
(`ffn.gate_proj.weight`, ...), so renaming one breaks existing checkpoints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    BlockMask,
    create_mask,
    flex_attention,
)

# flex attention's block size (its default)
FLEX_BLOCK = 128


class LanguageModel(nn.Module):
    """
    what the trainer, the parallelism engines and the objectives need from a
    model, in one place. a model also provides:

        blocks          nn.ModuleList: the units fsdp gathers and compile traces
        norm            the final norm
        lm_head         nn.Linear; the fused loss reads lm_head.weight directly
        init_weights()  sets ALL state (buffers too) elementwise, so it also
                        fills a model built on the meta device or sharded
        tp_plan()       which modules tensor parallel splits and how
        cp_plan()       what context parallel hooks (attention, positions)
        pp_plan()       how pipeline parallel cuts the model into stages
        forward(ids, ..., return_final_hidden=True) -> the final norm's output

    the attributes below are optional features, off unless a model turns
    them on.
    """

    # model-dependent strategies, checked before allocating any weights.
    # vocab-only tp has no regions between which to shard the residual stream.
    parallel_axes: frozenset[str] = frozenset()

    @classmethod
    def sequence_parallel(cls, tp_config: dict) -> bool:
        return "sp" in cls.parallel_axes and tp_config["sequence_parallel"]

    # recompute each block's activations in backward instead of storing them:
    # trades roughly one extra forward for most activation memory
    activation_checkpointing: bool = False
    # document masking (doc_mask below): a model that supports it sets
    # supports_doc_mask, and the trainer sets doc_mask_eos to the eos id
    supports_doc_mask: bool = False
    doc_mask_eos: int | None = None
    # a vlm's image spec, read by the dataloader for caption sources
    image_size: int | None = None
    num_image_tokens: int | None = None
    # logits are `logit_softcap * tanh(logits / logit_softcap)`. the model's
    # forward applies it; the fused loss, which reads lm_head.weight, is told
    logit_softcap: float | None = None

    def init_weights(self) -> None:
        raise NotImplementedError

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        raise NotImplementedError(f"{type(self).__name__} doesn't support tensor parallel")

    def cp_plan(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} doesn't support context parallel")

    def pp_plan(self) -> dict:
        raise NotImplementedError(f"{type(self).__name__} doesn't support pipeline parallel")

    def decode_plan(self) -> list[dict]:
        """the state each layer visit carries between tokens (models/decode_state.py)."""
        raise NotImplementedError(f"{type(self).__name__} doesn't support decoding")

    def ep_plan(self) -> list[nn.Module]:
        """the expert banks expert parallel shards; none for a dense model."""
        return []

    def balance_step(self, reduce=None) -> dict[str, torch.Tensor]:
        """moe load balancing, once per optimizer step; a dense model has none."""
        return {}


def to_compute_dtype(x: torch.Tensor) -> torch.Tensor:
    """
    `x` in the autocast dtype when autocast is on, else unchanged. for the
    embedding output: nn.Embedding isn't autocast, so with fp32 weights (ddp)
    the whole residual stream, the norms on it and everything saved for
    backward would run in fp32, while under fsdp (bf16 gathered weights) it
    is bf16. casting here makes both train the same numerics.
    """
    device = x.device.type
    if torch.is_autocast_enabled(device):
        return x.to(torch.get_autocast_dtype(device))
    return x


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[a, b, c, d, e, f, g, h] -> [-e, -f, -g, -h, a, b, c, d]"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)


class RotaryEmbedding(nn.Module):
    """
    rope cos/sin tables. plain rope by default; a subclass overrides
    `frequencies` for another schedule (olmo's yarn).

    `inv_freq` is a non-persistent buffer filled by `init_buffers`, so a
    model built on the meta device gets it from the model's `init_weights`.
    """

    def __init__(self, head_dim: int, base: float = 10_000):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires even head_dim"
        self.head_dim = head_dim
        self.base = base
        # multiplies cos and sin (yarn's attention factor); 1 for plain rope
        self.scale = 1.0
        self.register_buffer("inv_freq", torch.empty(head_dim // 2), False)
        # cos/sin per (seq_len, device) for the packed, no-mask training path
        self._cache: dict[tuple[int, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}
        self.init_buffers()

    def frequencies(self, device: torch.device) -> tuple[torch.Tensor, float]:
        """(inv_freq, scale)."""
        exponent = torch.arange(0, self.head_dim, 2, device=device).float()
        return 1.0 / (self.base ** (exponent / self.head_dim)), 1.0

    @torch.no_grad()
    def init_buffers(self) -> None:
        """(re)compute inv_freq in place, e.g. after a meta-device build."""
        inv_freq, self.scale = self.frequencies(self.inv_freq.device)
        self.inv_freq.copy_(inv_freq)
        self._cache.clear()

    def _cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # (B, S, 1) * (1, 1, D/2) -> (B, S, D/2)
        freqs = position_ids.float()[:, :, None] * self.inv_freq[None, None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        # (B, 1, S, D), fp32; apply_rotary casts to the Q/K dtype
        cos = emb.cos()[:, None, :, :]
        sin = emb.sin()[:, None, :, :]
        if self.scale != 1.0:
            cos, sin = cos * self.scale, sin * self.scale
        return cos, sin

    def forward(
        self, position_ids: torch.Tensor, cacheable: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # cacheable: position_ids is arange(seq_len) broadcast over the batch
        if not cacheable:
            return self._cos_sin(position_ids)

        # cache a single row (1, 1, S, D) so it broadcasts over any batch size
        key = (position_ids.shape[1], position_ids.device)
        cached = self._cache.get(key)
        if cached is None:
            cached = self._cos_sin(position_ids[:1])
            self._cache[key] = cached
        return cached


def positions(
    ids: torch.Tensor, attention_mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """
    (position_ids, bool attention mask or None, cacheable) for a batch of
    token ids (B, S). with a mask only non-pad tokens are numbered, so left
    padding works with rope. cacheable: the positions are a plain arange.
    """
    B, S = ids.shape
    if attention_mask is None:
        return torch.arange(S, device=ids.device).unsqueeze(0).expand(B, -1), None, True
    attention_mask = attention_mask.bool()
    position_ids = attention_mask.long().cumsum(dim=1) - 1
    return position_ids.masked_fill(~attention_mask, 0), attention_mask, False


def doc_mask(
    ids: torch.Tensor, eos_id: int, windows=(None,)
) -> tuple[torch.Tensor, dict[int | None, BlockMask]]:
    """
    document masking for packed rows: each token attends only to earlier
    tokens of its own document, and positions restart at 0 per document.
    a document ends at (and includes) an eos; a row starting mid-document
    numbers that fragment from 0 too.

    returns (position_ids, {window: BlockMask}) for each sliding window size
    in `windows` (None = no window). built once per forward, outside the
    compiled blocks, and shared by every layer.
    """
    B, S = ids.shape
    starts = torch.ones_like(ids, dtype=torch.bool)
    starts[:, 1:] = ids[:, :-1] == eos_id
    doc = starts.cumsum(dim=1)
    idx = torch.arange(S, device=ids.device).expand(B, S)
    position_ids = idx - torch.where(starts, idx, 0).cummax(dim=1).values

    def mask_for(window):
        def mask_mod(b, h, q, kv):
            keep = (doc[b, q] == doc[b, kv]) & (q >= kv)
            return keep if window is None else keep & (q - kv < window)
        return _doc_block_mask(doc, mask_mod, window)

    return position_ids, {w: mask_for(w) for w in windows}


def _doc_block_mask(doc: torch.Tensor, mask_mod, window: int | None) -> BlockMask:
    """
    the BlockMask create_block_mask(mask_mod, ...) would build for doc_mask's
    mask_mod, from the doc ids (B, S) directly. create_block_mask evaluates
    the mask on all S x S pairs under vmap, which torch.compile takes ~10s to
    trace at every start (the inductor cache doesn't cover tracing).

    doc ids don't decrease along a row, so which blocks see each other
    follows from the docs at each block's two ends. for query block i and an
    earlier key block j:
      some pair attends   block j's last token and block i's first, the
                          closest pair, are in one doc (and within the window)
      every pair attends  block j's first token and block i's last, the
                          farthest pair, are (a "full" block, which flex
                          attention runs without evaluating mask_mod)
    the diagonal block always has some pair (a token sees itself) and never
    every pair (causal).
    """
    B, S = doc.shape
    blocks = -(-S // FLEX_BLOCK)
    first = torch.arange(blocks, device=doc.device) * FLEX_BLOCK
    last = (first + FLEX_BLOCK - 1).clamp_max(S - 1)
    lo, hi = doc[:, first], doc[:, last]                   # (B, blocks)
    i, j = first[:, None] // FLEX_BLOCK, first[None, :] // FLEX_BLOCK
    some = (j < i) & (hi[:, None, :] == lo[:, :, None])    # (B, i, j)
    # a short last block is never full: its padding is masked
    every = (j < i) & (lo[:, None, :] == hi[:, :, None]) & (last - first + 1 == FLEX_BLOCK)[:, None]
    if window is not None:
        some = some & ((i - j - 1) * FLEX_BLOCK + 1 < window)
        every = every & ((i - j + 1) * FLEX_BLOCK - 1 < window)
    some = some | (i == j)

    def ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(count, indices) of each query block's key blocks, as BlockMask stores them."""
        dense = dense[:, None].to(torch.int32)             # one mask for all heads
        return (
            dense.sum(dim=-1, dtype=torch.int32),
            dense.argsort(dim=-1, descending=True, stable=True).to(torch.int32),
        )

    return BlockMask.from_kv_blocks(
        *ordered(some & ~every), *ordered(every),
        BLOCK_SIZE=FLEX_BLOCK, mask_mod=mask_mod, seq_lengths=(S, S),
    )


# compiled once: eager flex_attention materializes the full score matrix
_flex_attention = torch.compile(flex_attention, dynamic=False)
_CAUSAL_MASKS: dict[tuple[int, int | None, torch.device], BlockMask] = {}


@torch.compiler.disable
def causal_block_mask(S: int, window: int | None, device: torch.device) -> BlockMask:
    """cached causal (and optional sliding-window) BlockMask built without vmap."""
    key = (S, window, device)
    bm = _CAUSAL_MASKS.get(key)
    if bm is not None:
        return bm
    blocks = -(-S // FLEX_BLOCK)
    first = torch.arange(blocks, device=device) * FLEX_BLOCK
    last = (first + FLEX_BLOCK - 1).clamp_max(S - 1)
    i, j = first[:, None] // FLEX_BLOCK, first[None, :] // FLEX_BLOCK
    full_tile = (
        (last - first + 1 == FLEX_BLOCK)[:, None]
        & (last - first + 1 == FLEX_BLOCK)[None, :]
    )
    some = j <= i
    every = (j < i) & full_tile
    if window is not None:
        some = some & ((i - j - 1) * FLEX_BLOCK + 1 < window)
        every = every & ((i - j + 1) * FLEX_BLOCK - 1 < window)

    def ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dense = dense[None, None].to(torch.int32)
        return (
            dense.sum(dim=-1, dtype=torch.int32),
            dense.argsort(dim=-1, descending=True, stable=True).to(torch.int32),
        )

    if window is None:
        def mask_mod(b, h, q, kv):
            return q >= kv
    else:
        def mask_mod(b, h, q, kv):
            d = q - kv
            return (d >= 0) & (d < window)

    bm = BlockMask.from_kv_blocks(
        *ordered(some & ~every), *ordered(every),
        BLOCK_SIZE=FLEX_BLOCK, mask_mod=mask_mod, seq_lengths=(S, S),
    )
    _CAUSAL_MASKS[key] = bm
    return bm


def masked_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, block_mask: BlockMask
) -> torch.Tensor:
    """flex attention under a BlockMask; (B, H, S, D) in and out, gqa ok."""
    gqa = Q.size(1) != K.size(1)
    if Q.device.type == "cpu":
        # compiled flex backward is unsupported on cpu: same mask, dense, through sdpa
        B, _, S, _ = Q.shape
        dense = create_mask(block_mask.mask_mod, B, 1, S, S, device=Q.device)
        return F.scaled_dot_product_attention(Q, K, V, attn_mask=dense, enable_gqa=gqa)
    fn = flex_attention if torch.compiler.is_compiling() else _flex_attention
    return fn(Q, K, V, block_mask=block_mask, enable_gqa=gqa)


def swiglu_ffn_dim(emb_dim: int) -> int:
    """8/3 * emb_dim rounded up to a multiple of 256."""
    return 256 * ((int(8 * emb_dim / 3) + 255) // 256)


class SwiGLU(nn.Module):
    def __init__(self, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
