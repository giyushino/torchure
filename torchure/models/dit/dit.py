"""
text-to-image diffusion transformer on the qwen3 blocks: one bidirectional
sequence holds the caption tokens and the noised image patches (in-context
conditioning, as in u-vit / sd3's joint attention, with one set of weights).

    [<|vision_start|>, <|image_pad|> x num_image_tokens, <|vision_end|>, caption, eos, pad...]

the same rows the vlm trains on (dataloader/sources.py caption rows), read
the other way around: there the image conditions the caption, here the
caption conditions the image. each noised p x p patch is embedded by a
linear layer and replaces one `image_token_id` placeholder; the final hidden
state at each placeholder is projected back to a patch.

what the model predicts and how the noise is drawn is the objective's
business (objectives/flow_matching.py); the model only maps (ids, noised
image, noise level) -> an image-shaped prediction.

the noise level enters as a sinusoidal embedding -> mlp, added to every patch
embedding (not dit's adaLN: that would put a per-block modulation into the
shared qwen3 block). patches also get a learned 2d position embedding, on
top of the 1d rope the sequence already has.

the patch / time / position modules sit in fsdp's root unit and are not
compiled, as the vlm's vision tower. tensor and context parallel are not
supported, for the vlm's reasons.
"""

import math

import torch
import torch.nn as nn

from torchure.models.qwen3.qwen3 import Qwen3


def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10_000) -> torch.Tensor:
    """(B,) noise levels in [0, 1] -> (B, dim) sinusoidal features (ddpm's, at t * 1000)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * 1000 * freqs
    return torch.cat([args.cos(), args.sin()], dim=-1)


class Qwen3DiT(Qwen3):
    parallel_axes = frozenset()

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        emb_dim: int,
        head_dim: int,
        vocab_size: int,
        image_token_id: int,
        image_size: int,
        patch_size: int,
        ffn_dim: int | None = None,
        norm_eps: float = 1e-6,
        time_dim: int = 256,
    ):
        super().__init__(
            num_layers, num_heads, num_kv_heads, emb_dim, head_dim, vocab_size,
            ffn_dim, norm_eps, causal=False,
        )
        assert image_size % patch_size == 0, "image_size must be a multiple of patch_size"
        assert time_dim % 2 == 0, "time_dim must be even"
        self.image_token_id = image_token_id
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        self.time_dim = time_dim
        # the dataloader reads these two off the model
        self.image_size = image_size
        self.num_image_tokens = self.grid**2

        patch_dim = 3 * patch_size**2
        self.patch_in = nn.Linear(patch_dim, emb_dim)
        self.patch_pos = nn.Embedding(self.num_image_tokens, emb_dim)
        self.time_in = nn.Linear(time_dim, emb_dim)
        self.time_out = nn.Linear(emb_dim, emb_dim)
        self.patch_out = nn.Linear(emb_dim, patch_dim)

    def init_weights(self, std: float = 0.02) -> None:
        super().init_weights(std)
        # the prediction starts at zero (dit, and most diffusion models)
        nn.init.zeros_(self.patch_out.weight)

    def tp_plan(self, tp_size: int, vocab_parallel: bool = True):
        raise NotImplementedError("tensor parallel is not supported for the dit yet")

    def cp_plan(self) -> dict:
        raise NotImplementedError(
            "context parallel is not supported for the dit yet: patches are spliced in "
            "by placeholder order, which a rank holding part of a row can't see"
        )

    def pp_plan(self) -> dict:
        raise NotImplementedError("pipeline parallel is not supported for the dit yet")

    def patchify(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) -> (B, grid * grid, 3 * p * p), patches in raster order."""
        B, g, p = images.shape[0], self.grid, self.patch_size
        return images.view(B, 3, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(B, g * g, 3 * p * p)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        B, g, p = patches.shape[0], self.grid, self.patch_size
        return patches.view(B, g, g, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, 3, g * p, g * p)

    def forward(
        self,
        x: torch.Tensor,
        noised: torch.Tensor | None = None,     # (B, 3, H, W)
        timesteps: torch.Tensor | None = None,  # (B,) noise levels in [0, 1]
        **kwargs,
    ):
        """
        x: token ids (B, S), each row with num_image_tokens placeholders.
        returns the (B, 3, H, W) prediction for `noised`; without `noised`
        this is a plain bidirectional qwen3.
        """
        if noised is None:
            return super().forward(x, **kwargs)

        dtype = self.patch_in.weight.dtype
        time = timestep_embedding(timesteps, self.time_dim).to(dtype)
        time = self.time_out(nn.functional.silu(self.time_in(time)))
        patches = self.patch_in(self.patchify(noised).to(dtype))
        patches = patches + self.patch_pos.weight + time[:, None]

        embeds = self.token_emb(x)
        slots = x == self.image_token_id
        embeds = embeds.masked_scatter(slots.unsqueeze(-1), patches.to(embeds.dtype))
        hidden = super().forward(x, inputs_embeds=embeds, return_final_hidden=True, **kwargs)
        out = self.patch_out(hidden[slots].view(x.shape[0], self.num_image_tokens, -1))
        return self.unpatchify(out)
