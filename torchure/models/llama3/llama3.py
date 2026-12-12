"""
self contained llama 3: pre-norm decoder with rope, gqa, swiglu and rmsnorm.

against qwen3 (models/qwen3/qwen3.py) it differs in exactly the ways that
test the model contract:

  - no qk-norm: attention has no per-head norm, so the tensor parallel plan
    has no `shared` modules
  - untied embedding / lm_head by default (llama 3 8B / 70B, llama 3.1);
    `tie_embeddings: true` ties them (llama 3.2 1B / 3B)
  - head_dim is emb_dim / num_heads, rope base 500k, norm eps 1e-5, and the
    mlp width is given, not derived (14336 at 8B)

defaults are the llama 3 8B shape. attribute names follow the other models
(`token_emb`, `blocks`, `norm`, `lm_head`; `attn` / `ffn` / `norm1` / `norm2`
per block), not the hf checkpoint's.

trainer contract, same as qwen3: `blocks`, `norm`, `lm_head.weight`,
`init_weights()`, `tp_plan()`, `cp_plan()`, `pp_plan()`, and a forward taking
`return_final_hidden` / `inputs_embeds`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from torchure.models.layers import (
    BlockMask,
    LanguageModel,
    RotaryEmbedding,
    SwiGLU,
    apply_rotary,
    doc_mask,
    masked_attention,
    positions,
    to_compute_dtype,
)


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

    # head counts are read off the tensor, not self.num_heads: under tensor
    # parallel each rank holds only its slice of the heads

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, S, width = x.shape
        return x.reshape(B, S, width // self.head_dim, self.head_dim).transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, heads, S, _ = x.shape
        return x.transpose(1, 2).reshape(B, S, heads * self.head_dim)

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

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q = apply_rotary(self.split_heads(self.q_proj(x)), cos, sin)
        K = apply_rotary(self.split_heads(self.k_proj(x)), cos, sin)
        V = self.split_heads(self.v_proj(x))
        out = self.scaled_self_attention(Q, K, V, attention_mask)
        return self.o_proj(self.combine_heads(out))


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
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attention_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class Llama3(LanguageModel):
    parallel_axes = frozenset(("tp", "sp", "cp", "pp"))
    supports_doc_mask = True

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
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.token_emb = nn.Embedding(vocab_size, emb_dim)
        self.rope = RotaryEmbedding(emb_dim // num_heads, base=rope_base)
        self.blocks = nn.ModuleList(
            Llama3TransformerBlock(num_heads, emb_dim, num_kv_heads, ffn_dim, norm_eps)
            for _ in range(num_layers)
        )
        self.norm = nn.RMSNorm(emb_dim, eps=norm_eps)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.token_emb.weight

    def init_weights(self, std: float = 0.02) -> None:
        """same contract as qwen3: every param / buffer set, elementwise."""
        self.rope.init_buffers()
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.RMSNorm) and module.weight is not None:
                nn.init.ones_(module.weight)

        # projections writing into the residual stream, scaled by depth
        residual_scale = (2 * len(self.blocks)) ** -0.5
        for block in self.transformer_blocks():
            block.attn.o_proj.weight.data.mul_(residual_scale)
            block.ffn.down_proj.weight.data.mul_(residual_scale)

    def transformer_blocks(self) -> list[Llama3TransformerBlock]:
        """this rank's blocks: under pipeline parallel the other stages' are nn.Identity."""
        return [block for block in self.blocks if not isinstance(block, nn.Identity)]

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        """
        same vocabulary as qwen3.tp_plan: attention (q/k/v column, o row) and
        the mlp (gate/up column, down row) are the two regions per block.
        there is no per-head norm, so nothing is `shared`. a tied weight is
        listed under both the embedding and the head and sharded once.
        """
        attn = self.transformer_blocks()[0].attn
        assert attn.num_kv_heads % tp_size == 0, (
            f"tp={tp_size} must divide num_kv_heads={attn.num_kv_heads}: shards "
            "hold whole kv heads together with their q heads"
        )
        plan: dict[str, list[nn.Module]] = {
            "column": [], "row": [], "regions": [], "shared": [],
            "embeddings": [self.token_emb],
            "heads": [self.lm_head],
            "vocab": [self.token_emb, self.lm_head] if vocab_parallel else [],
            "seq_local": [self.norm],
        }
        for block in self.transformer_blocks():
            attn, ffn = block.attn, block.ffn
            plan["column"] += [attn.q_proj, attn.k_proj, attn.v_proj, ffn.gate_proj, ffn.up_proj]
            plan["row"] += [attn.o_proj, ffn.down_proj]
            plan["regions"] += [attn, ffn]
            plan["seq_local"] += [block.norm1, block.norm2]
        return plan

    def cp_plan(self) -> dict:
        """what context parallel hooks (parallelism/context_parallel.py)."""
        return {
            "attention": [block.attn for block in self.transformer_blocks()],
            "positions": [self.rope],
            "causal": True,
        }

    def pp_plan(self) -> dict:
        """how pipeline parallel cuts the model (parallelism/pipeline_parallel.py)."""
        return {
            "blocks": self.blocks,
            "first": ["token_emb"],
            "last": ["norm", "lm_head"],
            "hidden_dim": self.emb_dim,
        }

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        x: token ids (B, S). inputs_embeds, if given, replaces token_emb(x)
        (a pipeline stage's input); x still sets the positions.
        """
        if self.doc_mask_eos is not None and attention_mask is None:
            position_ids, masks = doc_mask(x, self.doc_mask_eos)
            attention_mask, cacheable = masks[None], False
        else:
            position_ids, attention_mask, cacheable = positions(x, attention_mask)

        x = to_compute_dtype(self.token_emb(x) if inputs_embeds is None else inputs_embeds)
        cos, sin = self.rope(position_ids, cacheable=cacheable)
        hidden_states: list[torch.Tensor] = [x] if return_hidden_states else []

        use_checkpoint = self.activation_checkpointing and torch.is_grad_enabled()
        for block in self.blocks:
            # an Identity is a block another pipeline stage holds
            if use_checkpoint and not isinstance(block, nn.Identity):
                x = checkpoint(block, x, cos, sin, attention_mask, use_reentrant=False)
            else:
                x = block(x, cos, sin, attention_mask)
            if return_hidden_states:
                hidden_states.append(x)

        # for fused lm_head + cross-entropy (torchure/loss/fused_linear_ce.py)
        if return_final_hidden:
            return self.norm(x)

        logits = self.lm_head(self.norm(x))
        if return_hidden_states:
            return logits, hidden_states
        return logits


if __name__ == "__main__":
    # the real llama 3 8B shape
    with torch.device("meta"):
        model = Llama3()
    total = sum(p.numel() for p in model.parameters())
    print(f"llama3-8b shape: {total / 1e9:.2f}B params, {len(model.blocks)} layers")
