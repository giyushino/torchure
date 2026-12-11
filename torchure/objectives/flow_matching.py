"""
flow matching objective for image diffusion (rectified flow: Liu et al. 2022,
Lipman et al. 2022; the form sd3 and flux train with).

forward process: each image x draws a noise level t ~ U(0, 1) and gaussian
noise e, and the model sees the straight-line mix

    x_t = (1 - t) * x + t * e          (t = 0: the image, t = 1: pure noise)

and predicts the velocity along that line, v = e - x. the loss is the mean
squared error on v. sampling integrates dx/dt = v from t = 1 down to 0
(inference/image_generate.py).

classifier-free guidance: with probability `cond_drop` a row's caption is
replaced by `null_token_id`, so the same model also learns the unconditional
velocity and the sampler can extrapolate from it towards the conditional one.

batches are the caption rows of dataloader/sources.py: `labels` is set
exactly on the caption (+ eos) span, which is how the caption is found here.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def to_unit_range(pixel_values: torch.Tensor) -> torch.Tensor:
    """uint8 pixels (what the loader sends) -> floats in [-1, 1]."""
    return pixel_values.float() / 127.5 - 1.0


class FlowMatchingObjective:
    def __init__(
        self,
        ignore_index: int = -100,
        # probability of training a row without its caption (for
        # classifier-free guidance), and the token the caption becomes
        cond_drop: float = 0.1,
        null_token_id: int | None = None,
    ):
        assert cond_drop == 0 or null_token_id is not None, "cond_drop needs null_token_id"
        self.ignore_index = ignore_index
        self.cond_drop = cond_drop
        self.null_token_id = null_token_id
        # set by the trainer, as for ARObjective; neither is supported
        self.tp = None
        self.cp = None

    def target_count(self, labels: torch.Tensor) -> torch.Tensor:
        # the loss is a mean per image, and every row has one: the trainer's
        # per-token reweighting (valid / tokens per microbatch) comes out as 1
        return torch.tensor(labels.numel(), device=labels.device)

    def drop_captions(self, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """ids with the caption of a random `cond_drop` of the rows blanked."""
        if self.cond_drop == 0:
            return ids
        drop = torch.rand(ids.shape[0], 1, device=ids.device) < self.cond_drop
        return torch.where(drop & (labels != self.ignore_index), self.null_token_id, ids)

    def noise(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(x_t, the velocity target, t per row) for images in [-1, 1]."""
        t = torch.rand(images.shape[0], device=images.device)
        e = torch.randn_like(images)
        t_ = t.view(-1, 1, 1, 1)
        return (1 - t_) * images + t_ * e, e - images, t

    def compute_loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.tp is None and self.cp is None, (
            "the flow matching objective doesn't support tensor or context parallel"
        )
        ids = self.drop_captions(batch["input_ids"], batch["labels"])
        noised, velocity, t = self.noise(to_unit_range(batch["pixel_values"]))
        pred = model(ids, noised=noised, timesteps=t)
        return F.mse_loss(pred.float(), velocity)
