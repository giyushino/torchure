"""One unpadded prompt batch, then one token per row per call. Inference only."""

import torch
import torch.nn.functional as F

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

    @torch.no_grad()
    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits (batch, vocab); pass only the new ids."""
        batch, n = ids.shape
        start, end = self.length, self.length + n
        if not n or end > self.capacity:
            raise ValueError(f"invalid token range [{start}, {end}) for capacity {self.capacity}")
        if start and (n != 1 or batch != self.layers[0][0].size(0)):
            raise ValueError("after prefill pass one token per original batch row")
        model = self.model
        x = to_compute_dtype(model.token_emb(ids))
        positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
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
            out = F.scaled_dot_product_attention(
                q, keys[:, :, :end], values[:, :, :end], is_causal=start == 0, enable_gqa=True,
            )
            x = x + attn.o_proj(attn.combine_heads(out))
            x = x + block.ffn(block.norm2(x))
        self.length = end
        return model.lm_head(model.norm(x[:, -1]))
