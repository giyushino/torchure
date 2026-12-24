"""Shared execution and layout of dense RoPE decoders, not the block math."""

from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from torchure.models.decode_state import DecodeState, KVSpec, Plan
from torchure.models.layers import LanguageModel, doc_mask, positions, to_compute_dtype


def split_heads(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """(B, S, heads * head_dim) -> (B, heads, S, head_dim); reads head count off `x` for tp."""
    B, S, width = x.shape
    return x.reshape(B, S, width // head_dim, head_dim).transpose(1, 2)


def combine_heads(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """(B, heads, S, head_dim) -> (B, S, heads * head_dim)."""
    B, heads, S, _ = x.shape
    return x.transpose(1, 2).reshape(B, S, heads * head_dim)


def dense_kv_spec(attention: nn.Module, window: int | None = None) -> KVSpec:
    """the kv cache of an attention with `num_kv_heads` heads of `head_dim`."""
    d = attention.head_dim
    return KVSpec(attention.num_kv_heads, d, d, window)


@dataclass(frozen=True)
class BlockLayout:
    """The same projections, but different norm placement across architectures."""
    attention: nn.Module
    ffn: nn.Module
    seq_local: tuple[nn.Module, ...]
    shared: tuple[nn.Module, ...] = ()


class DenseDecoder(LanguageModel):
    parallel_axes = frozenset(("tp", "sp", "cp", "pp"))
    supports_doc_mask = True

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True) -> dict[str, list[nn.Module]]:
        """
        which modules tensor parallel splits and how (see
        parallelism/tensor_parallel.py for the vocabulary). two regions per
        block: attention (q/k/v column, o row) and the mlp (gate/up column,
        down row).

        q/k/v split by whole heads, and a kv head must stay with the q heads
        that share it, so tp has to divide num_kv_heads. q_norm/k_norm (if present) are one
        weight shared by every head: replicated, but each rank only sees its
        own heads.

        vocab_parallel shards the embedding / lm_head weights by vocab
        rows; otherwise it is replicated. the norms on the residual stream
        are always replicated.
        """
        plan: dict[str, list[nn.Module]] = {
            "column": [], "row": [], "regions": [], "shared": [],
            "embeddings": [self.token_emb],
            "heads": [self.lm_head],
            "vocab": [self.token_emb, self.lm_head] if vocab_parallel else [],
            "seq_local": [self.norm],
        }
        for block in self.transformer_blocks():
            layout = block.tp_layout()
            gqa, ffn = layout.attention, layout.ffn
            assert gqa.num_kv_heads % tp_size == 0, (
                f"tp={tp_size} must divide num_kv_heads={gqa.num_kv_heads}"
            )
            plan["column"] += [gqa.q_proj, gqa.k_proj, gqa.v_proj, ffn.gate_proj, ffn.up_proj]
            plan["row"] += [gqa.o_proj, ffn.down_proj]
            plan["regions"] += [gqa, ffn]
            plan["shared"] += layout.shared
            plan["seq_local"] += layout.seq_local
        return plan

    def pp_plan(self) -> dict:
        """
        how pipeline parallel cuts the model (parallelism/pipeline_parallel.py).
        the last stage also runs the final norm, head and fused loss; at a 152k
        vocab that costs several blocks' worth of compute, so weight the last
        block accordingly so every stage does the same work per step.
        """
        costs = [1.0] * len(self.blocks)
        if costs:
            head_params = self.lm_head.weight.numel()
            block_params = sum(p.numel() for p in self.blocks[0].parameters())
            costs[-1] += 0.6 * head_params / max(block_params, 1)
        return {
            "blocks": self.blocks,
            "first": ["token_emb"],
            "last": ["norm", "lm_head"],
            "hidden_dim": self.emb_dim,
            "costs": costs,
        }

    def init_weights(self, std: float = 0.02) -> None:
        """
        gpt/llama-style init. projections that write into the residual stream
        (o_proj, down_proj) are scaled by 1/sqrt(2 * depth) so variance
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

        depth = getattr(self, "depth", len(self.blocks))
        residual_scale = (2 * depth) ** -0.5
        for block in self.transformer_blocks():
            layout = block.tp_layout()
            layout.attention.o_proj.weight.data.mul_(residual_scale)
            layout.ffn.down_proj.weight.data.mul_(residual_scale)

    def transformer_blocks(self) -> list[nn.Module]:
        """
        every distinct transformer block (what init and tp touch). under
        pipeline parallel only this stage's: the rest are nn.Identity.
        """
        return [block for block in self.blocks if not isinstance(block, nn.Identity)]

    def run_block(self, block: nn.Module, x: torch.Tensor, *args) -> torch.Tensor:
        # an Identity is a block another pipeline stage holds
        if (
            self.activation_checkpointing and torch.is_grad_enabled()
            and not isinstance(block, nn.Identity)
        ):
            return checkpoint(block, x, *args, use_reentrant=False)
        return block(x, *args)

    def decode_block(self, block: nn.Module, x: torch.Tensor, cos, sin, state: DecodeState,
                     visit: int) -> tuple[torch.Tensor, int]:
        """(the block's output, the index of the next visit)."""
        return block(x, cos, sin, None, state.visit(visit)), visit + 1

    def decode_plan(self) -> Plan:
        """one kv cache per block; a block's attention knows its own shape."""
        if not getattr(self, "causal", True):
            raise NotImplementedError("a bidirectional model has no next token to decode")
        return [{"kv": block.tp_layout().attention.kv_spec()} for block in self.blocks]

    def document_mask(self, ids: torch.Tensor):
        position_ids, masks = doc_mask(ids, self.doc_mask_eos)
        return position_ids, masks[None]

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_hidden_states: bool = False,
        return_final_hidden: bool = False,
        inputs_embeds: torch.Tensor | None = None,
        state: DecodeState | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """
        x: token ids (B, S). inputs_embeds, if given, replaces token_emb(x)
        (the vlm splices image features in); x still sets the positions.
        state: what earlier calls left behind (models/decode_state.py); x is
        then the tokens after it, and padding is state.valid.
        """
        if state is not None:
            assert attention_mask is None and self.doc_mask_eos is None, (
                "decoding takes its padding from state.valid and has no document mask"
            )
            position_ids, cacheable = state.position_ids, False
        elif self.doc_mask_eos is not None and attention_mask is None:
            position_ids, attention_mask = self.document_mask(x)
            cacheable = False
        else:
            position_ids, attention_mask, cacheable = positions(x, attention_mask)

        x = to_compute_dtype(self.token_emb(x) if inputs_embeds is None else inputs_embeds)
        cos, sin = self.rope(position_ids, cacheable=cacheable)
        hidden_states: list[torch.Tensor] = [x] if return_hidden_states else []

        visit = 0
        for block in self.blocks:
            if state is None:
                x = self.run_block(block, x, cos, sin, attention_mask)
            else:
                x, visit = self.decode_block(block, x, cos, sin, state, visit)
            if return_hidden_states:
                hidden_states.append(x)

        # for fused lm_head + cross-entropy (torchure/loss/fused_linear_ce.py)
        if return_final_hidden:
            return self.norm(x)

        logits = self.lm_head(self.norm(x))
        if return_hidden_states:
            return logits, hidden_states

        return logits
