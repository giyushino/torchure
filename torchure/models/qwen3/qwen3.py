"""
self contained dense qwen3

TODO: maybe remove the rope cache, it doesn't seem to give any speedup
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchure.models.dense import BlockLayout, DenseDecoder
from torchure.models.layers import (
    BlockMask,
    RotaryEmbedding,
    SwiGLU,
    masked_attention,
    swiglu_ffn_dim,
)
from torchure.models.norm_triton import add_rmsnorm
from torchure.models.rope_triton import qk_rmsnorm_rope


class Qwen3RotaryEmbedding(RotaryEmbedding):
    """plain rope at qwen3's base."""

    def __init__(self, head_dim: int, base: int = 1_000_000):
        super().__init__(head_dim, base)


class Qwen3GroupQueryAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        emb_dim: int,
        num_kv_heads: int = 8,
        head_dim: int | None = None,
        norm_eps: float = 1e-6,
        causal: bool = True,
    ):
        super().__init__()
        assert num_heads % num_kv_heads == 0 and num_heads >= num_kv_heads, \
            "num_heads must be a positive multiple of num_kv_heads"

        self.num_heads = num_heads
        self.emb_dim = emb_dim
        # Qwen3 decouples head_dim from emb_dim / num_heads
        self.head_dim = head_dim if head_dim is not None else emb_dim // num_heads
        self.num_kv_heads = num_kv_heads
        # False for bidirectional attention (diffusion lms)
        self.causal = causal

        q_out = num_heads * self.head_dim
        kv_out = num_kv_heads * self.head_dim
        
        self.q_proj = nn.Linear(emb_dim, q_out, bias=False)
        self.k_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.v_proj = nn.Linear(emb_dim, kv_out, bias=False)
        self.o_proj = nn.Linear(q_out, emb_dim, bias=False)

        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)

    # head counts are read off the tensor, not self.num_heads: under tensor
    # parallel each rank holds only its slice of the heads

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, S, heads * head_dim) -> (B, heads, S, head_dim)
        B, S, width = x.shape
        return x.reshape(B, S, width // self.head_dim, self.head_dim).transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, heads, S, head_dim) -> (B, S, heads * head_dim)
        B, heads, S, _ = x.shape
        return x.transpose(1, 2).reshape(B, S, heads * self.head_dim)

    def scaled_self_attention(self, Q, K, V, attention_mask):
        # document masking (layers.doc_mask)
        if isinstance(attention_mask, BlockMask):
            return masked_attention(Q, K, V, attention_mask)

        # no mask (packed training): is_causal lets sdpa use the flash kernel
        if attention_mask is None:
            return F.scaled_dot_product_attention(
                Q, K, V, is_causal=self.causal, enable_gqa=True
            )

        # padding: is_causal can't be combined with a mask, so build one bool
        # mask (True = attend)
        attn_mask = attention_mask[:, None, None, :].bool()    # (B,1,1,S)
        if self.causal:
            S = Q.size(-2)
            causal = torch.ones(S, S, dtype=torch.bool, device=Q.device).tril()
            attn_mask = causal[None, None] & attn_mask          # (B,1,S,S)
        return F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask, enable_gqa=True)

    def project_qkv(self, x, cos, sin):
        B, S, _ = x.shape
        Q = qk_rmsnorm_rope(self.q_proj(x).reshape(B, S, -1, self.head_dim), self.q_norm, cos, sin)
        K = qk_rmsnorm_rope(self.k_proj(x).reshape(B, S, -1, self.head_dim), self.k_norm, cos, sin)
        V = self.split_heads(self.v_proj(x))
        return Q, K, V

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q, K, V = self.project_qkv(x, cos, sin)
        attn_output = self.scaled_self_attention(Q, K, V, attention_mask)
        return self.o_proj(self.combine_heads(attn_output))


class Qwen3TransformerBlock(nn.Module):
    def __init__(
        self,
        num_heads: int,
        emb_dim: int,
        num_kv_heads: int = 8,
        head_dim: int | None = None,
        ffn_dim: int | None = None,
        norm_eps: float = 1e-6,
        causal: bool = True,
    ):
        super().__init__()
        self.gqa = Qwen3GroupQueryAttention(
            num_heads, emb_dim, num_kv_heads, head_dim, norm_eps, causal
        )
        self.norm1 = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.norm2 = nn.RMSNorm(emb_dim, eps=norm_eps)

        if ffn_dim is None:
            ffn_dim = swiglu_ffn_dim(emb_dim)
        self.ffn = SwiGLU(emb_dim, ffn_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x, normed = add_rmsnorm(x, self.gqa(self.norm1(x), cos, sin, attention_mask), self.norm2)
        return x + self.ffn(normed)

    def tp_layout(self) -> BlockLayout:
        return BlockLayout(
            self.gqa, self.ffn, seq_local=(self.norm1, self.norm2),
            shared=(self.gqa.q_norm, self.gqa.k_norm),
        )


class Qwen3(DenseDecoder):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        emb_dim: int,
        head_dim: int,
        vocab_size: int,
        ffn_dim: int | None = None,
        # explicit: nn.RMSNorm's default eps depends on input dtype
        norm_eps: float = 1e-6,
        # False: bidirectional attention, for the masked diffusion objective
        causal: bool = True,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.causal = causal
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.rope = Qwen3RotaryEmbedding(head_dim)
        self.blocks = nn.ModuleList(
            Qwen3TransformerBlock(
                num_heads, emb_dim, num_kv_heads, head_dim, ffn_dim, norm_eps, causal
            )
            for _ in range(num_layers)
        )
        # blocks applied per forward; more than len(self.blocks) when a
        # subclass reuses blocks (looped). sets the residual init scale
        self.depth = num_layers
        self.norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

    def init_weights(self, std: float = 0.02) -> None:
        """
        gpt/llama-style init. projections that write into the residual stream
        (o_proj, down_proj) are scaled by 1/sqrt(2 * num_layers) so variance
        doesn't compound with depth.

        initializes ALL state, buffers included, so it is also what gives a
        model built on the meta device its values. every init here is
        elementwise, so it stays correct when fsdp hands it shards.
        """
        self.rope.init_buffers()
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.RMSNorm) and module.weight is not None:
                nn.init.ones_(module.weight)

        residual_scale = (2 * self.depth) ** -0.5
        for block in self.transformer_blocks():
            block.gqa.o_proj.weight.data.mul_(residual_scale)
            block.ffn.down_proj.weight.data.mul_(residual_scale)

    def cp_plan(self) -> dict:
        """what context parallel hooks (parallelism/context_parallel.py)."""
        return {
            "attention": [block.gqa for block in self.transformer_blocks()],
            "positions": [self.rope],
            "causal": self.causal,
        }


if __name__ == "__main__":
    config = {
        "num_layers": 28,
        "num_heads": 16,
        "num_kv_heads": 8,
        "emb_dim": 1024,
        "head_dim": 128,
        "vocab_size": 151_936,
    }

    model = Qwen3(**config)
    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(total_params)
