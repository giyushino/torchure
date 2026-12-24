"""
self contained llama 3: pre-norm decoder with rope, gqa, swiglu and rmsnorm.

against qwen3 (models/qwen3/qwen3.py) it differs in exactly the ways that
test the model contract:

  - no qk-norm: attention has no per-head norm, so the tensor parallel plan
    has no `shared` modules
  - untied embedding / lm_head by default (llama 3 8B / 70B, llama 3.1);
    `tie_embeddings: true` ties them (llama 3.2 1B / 3B)
  - `rope_scaling` (llama 3.1 and later) stretches the slow rope frequencies
    for a longer context; None is llama 3's plain rope
  - head_dim is emb_dim / num_heads, rope base 500k, norm eps 1e-5, and the
    mlp width is given, not derived (14336 at 8B)

defaults are the llama 3 8B shape. attribute names follow the other models
(`token_emb`, `blocks`, `norm`, `lm_head`; `attn` / `ffn` / `norm1` / `norm2`
per block), not the hf checkpoint's.

trainer contract, same as qwen3: `blocks`, `norm`, `lm_head.weight`,
`init_weights()`, `tp_plan()`, `cp_plan()`, `pp_plan()`, and a forward taking
`return_final_hidden` / `inputs_embeds`.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchure.models.decode_state import VisitState
from torchure.models.dense import (
    BlockLayout,
    DenseDecoder,
    combine_heads,
    dense_kv_spec,
    split_heads,
)
from torchure.models.layers import (
    BlockMask,
    RotaryEmbedding,
    SwiGLU,
    apply_rotary,
    masked_attention,
)


class Llama3RotaryEmbedding(RotaryEmbedding):
    """
    llama 3.1's rope: frequencies slower than original_max / low_freq_factor
    positions per turn are divided by `factor`, those faster than
    original_max / high_freq_factor stay, and the ones between interpolate.
    """

    def __init__(self, head_dim: int, base: float, factor: float, low_freq_factor: float,
                 high_freq_factor: float, original_max: int):
        # needed by `frequencies`, which the base constructor calls
        self.scaling = {"factor": factor, "low_freq_factor": low_freq_factor,
                        "high_freq_factor": high_freq_factor, "original_max": original_max}
        super().__init__(head_dim, base)

    def frequencies(self, device: torch.device) -> tuple[torch.Tensor, float]:
        inv_freq, scale = super().frequencies(device)
        s = self.scaling
        # turns within original_max positions
        turns = s["original_max"] * inv_freq / (2 * math.pi)
        low, high = s["low_freq_factor"], s["high_freq_factor"]
        keep = ((turns - low) / (high - low)).clamp(0, 1)
        return inv_freq * (keep + (1 - keep) / s["factor"]), scale


class Llama3Attention(nn.Module):
    """causal mha / gqa, no qk-norm."""

    def __init__(self, num_heads: int, emb_dim: int, num_kv_heads: int):
        super().__init__()
        assert emb_dim % num_heads == 0, "emb_dim must be a multiple of num_heads"
        assert num_heads % num_kv_heads == 0 and num_heads >= num_kv_heads, \
            "num_heads must be a positive multiple of num_kv_heads"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = emb_dim // num_heads
        self.emb_dim = emb_dim

        kv_out = num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.v_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.o_proj = nn.Linear(emb_dim, emb_dim, bias=False)

    def scaled_self_attention(self, Q, K, V, attention_mask):
        # (context parallel replaces this method with ring attention)
        # document masking (layers.doc_mask)
        if isinstance(attention_mask, BlockMask):
            return masked_attention(Q, K, V, attention_mask)
        # no mask (packed training): is_causal lets sdpa use the flash kernel
        if attention_mask is None:
            return F.scaled_dot_product_attention(Q, K, V, is_causal=True, enable_gqa=True)
        # padding: one bool mask, True = attend
        S = Q.size(-2)
        causal = torch.ones(S, S, dtype=torch.bool, device=Q.device).tril()
        attn_mask = causal[None, None] & attention_mask[:, None, None, :].bool()
        return F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask, enable_gqa=True)

    def project_qkv(self, x, cos, sin):
        Q = apply_rotary(split_heads(self.q_proj(x), self.head_dim), cos, sin)
        K = apply_rotary(split_heads(self.k_proj(x), self.head_dim), cos, sin)
        V = split_heads(self.v_proj(x), self.head_dim)
        return Q, K, V

    def kv_spec(self):
        return dense_kv_spec(self)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        Q, K, V = self.project_qkv(x, cos, sin)
        if state is None:
            out = self.scaled_self_attention(Q, K, V, attention_mask)
        else:
            out = state.attend("kv", Q, K, V)
        return self.o_proj(combine_heads(out, self.head_dim))


class Llama3TransformerBlock(nn.Module):
    def __init__(
        self, num_heads: int, emb_dim: int, num_kv_heads: int, ffn_dim: int, norm_eps: float
    ):
        super().__init__()
        self.attn = Llama3Attention(num_heads, emb_dim, num_kv_heads)
        self.ffn = SwiGLU(emb_dim, ffn_dim)
        self.norm1 = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.norm2 = nn.RMSNorm(emb_dim, eps=norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        state: VisitState | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attention_mask, state)
        x = x + self.ffn(self.norm2(x))
        return x

    def tp_layout(self) -> BlockLayout:
        return BlockLayout(
            self.attn, self.ffn, seq_local=(self.norm1, self.norm2),
        )


class Llama3(DenseDecoder):
    def __init__(
        self,
        num_layers: int = 32,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        emb_dim: int = 4096,
        vocab_size: int = 128_256,
        ffn_dim: int = 14_336,
        norm_eps: float = 1e-5,
        rope_base: float = 500_000,
        tie_embeddings: bool = False,
        # llama 3.1+: {factor, low_freq_factor, high_freq_factor, original_max}
        rope_scaling: dict | None = None,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        head_dim = emb_dim // num_heads
        self.rope = (RotaryEmbedding(head_dim, base=rope_base) if rope_scaling is None
                     else Llama3RotaryEmbedding(head_dim, rope_base, **rope_scaling))
        self.blocks = nn.ModuleList(
            Llama3TransformerBlock(num_heads, emb_dim, num_kv_heads, ffn_dim, norm_eps)
            for _ in range(num_layers)
        )
        self.norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

    def cp_plan(self) -> dict:
        """what context parallel hooks (parallelism/context_parallel.py)."""
        return {
            "attention": [block.attn for block in self.transformer_blocks()],
            "positions": [self.rope],
            "causal": True,
        }


if __name__ == "__main__":
    # the real llama 3 8B shape
    with torch.device("meta"):
        model = Llama3()
    total = sum(p.numel() for p in model.parameters())
    print(f"llama3-8b shape: {total / 1e9:.2f}B params, {len(model.blocks)} layers")
