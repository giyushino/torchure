"""
One prompt batch, then one token per row per call. Inference only.

rows of different lengths are left-padded and passed with their attention
mask: a row's real tokens then end at the same slot in every row, so each
later call appends one column. positions count real tokens only (as
models/layers.positions does), so a padded row computes what it would alone.
"""

import torch
import torch.nn.functional as F

from torchure.models.dense import combine_heads
from torchure.models.layers import to_compute_dtype
from torchure.models.llama3.llama3 import Llama3
from torchure.models.qwen3.qwen3 import Qwen3


class CachedDecoder:
    """Request-local KV storage for an unsharded causal Qwen3 or Llama3."""

    def __init__(self, model, capacity: int):
        # subclasses include the looped model, which needs one slot per visit
        if type(model) not in (Qwen3, Llama3) or not getattr(model, "causal", True):
            raise ValueError("kv caching supports causal Qwen3 and Llama3 only")
        if model.training or model.doc_mask_eos is not None:
            raise ValueError("kv caching needs eval mode without document masking")
        self.model = model
        self.capacity = capacity
        self.length = 0
        self.layers = []
        # left-padded prefill only: (batch, capacity) bool, True = a real token,
        # and each row's real token count (its next position)
        self.keep = None
        self.count = None

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Return next-token logits (batch, vocab); pass only the new ids.
        attention_mask (first call only): True = real token, left padding.
        """
        batch, n = ids.shape
        start, end = self.length, self.length + n
        if not n or end > self.capacity:
            raise ValueError(f"invalid token range [{start}, {end}) for capacity {self.capacity}")
        if start and (n != 1 or batch != self.layers[0][0].size(0)):
            raise ValueError("after prefill pass one token per original batch row")
        if start and attention_mask is not None:
            raise ValueError("the attention mask belongs to the prefill call")
        model = self.model
        mask = None
        if attention_mask is not None and not attention_mask.all():
            real = attention_mask.bool()
            # left padding: once a row starts it has no more pad, and it is not empty
            if not (real[:, -1].all() and (real[:, 1:] | ~real[:, :-1]).all()):
                raise ValueError("kv caching needs left padding and no empty row")
            self.keep = real.new_ones(batch, self.capacity)
            self.keep[:, :n] = real
            self.count = real.sum(1)
            positions = (real.long().cumsum(1) - 1).clamp_(min=0)
            causal = torch.ones(n, n, dtype=torch.bool, device=ids.device).tril()
            # a pad query sees only itself: a row with nothing to attend to is nan
            mask = (causal & real[:, None, :]) | torch.eye(n, dtype=torch.bool, device=ids.device)
            mask = mask[:, None]
        elif self.keep is not None:
            positions = self.count[:, None]
            self.count = self.count + 1
            mask = self.keep[:, None, None, :end]
        else:
            positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
        x = to_compute_dtype(model.token_emb(ids))
        cos, sin = model.rope(positions)
        for i, block in enumerate(model.blocks):
            attn = block.gqa if type(model) is Qwen3 else block.attn
            q, k, v = attn.project_qkv(block.norm1(x), cos, sin)
            if not start:
                shape = (batch, k.size(1), self.capacity, k.size(-1))
                self.layers.append((k.new_empty(shape), v.new_empty(shape)))
            keys, values = self.layers[i]
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            # a one-token query is at the *end* of its context. sdpa's
            # upper-left causal mask would let it see only the first key.
            if mask is None:
                out = F.scaled_dot_product_attention(
                    q, keys[:, :, :end], values[:, :, :end], is_causal=start == 0, enable_gqa=True,
                )
            else:
                out = F.scaled_dot_product_attention(
                    q, keys[:, :, :end], values[:, :, :end], attn_mask=mask, enable_gqa=True,
                )
            x = x + attn.o_proj(combine_heads(out, attn.head_dim))
            x = x + block.ffn(block.norm2(x))
        self.length = end
        return model.lm_head(model.norm(x[:, -1]))
