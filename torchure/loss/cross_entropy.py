"""unfused next-token cross-entropy fallback (used when `fused_linear_ce: false`)."""

import torch
import torch.nn.functional as F


def cross_entropy_loss(
    labels: torch.Tensor, logits: torch.Tensor, ignore_index: int,
    token_loss: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    next-token cross entropy. `labels` are the unshifted input ids, shifted
    here: position i is scored against token i+1, and the last position
    (which has no target) is ignored. `token_loss`, a (B, S) buffer, is
    filled with each position's loss (0 where ignored; no grad).
    """
    B, S, V = logits.shape
    targets = torch.full_like(labels, ignore_index)
    targets[:, :-1] = labels[:, 1:]
    if token_loss is None:
        summed = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                                 ignore_index=ignore_index, reduction="sum")
    else:
        losses = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1),
                                 ignore_index=ignore_index, reduction="none")
        token_loss.copy_(losses.detach().view(B, S))
        summed = losses.sum()
    return summed / (targets != ignore_index).sum().clamp_min(1)
