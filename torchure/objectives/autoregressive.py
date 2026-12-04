"""
autoregressive next-token objective
"""

import torch
import torch.nn as nn

from torchure.loss.cross_entropy import cross_entropy_loss
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy


def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """batch entries the model takes besides the ids (e.g. a vlm's pixel_values)."""
    return {k: v for k, v in batch.items() if k not in ("input_ids", "labels")}


class ARObjective:
    def __init__(
        self,
        ignore_index: int = -100,
        fused_linear_ce: bool = True,
        ce_chunk_size: int = 4096,
    ):
        # fused_linear_ce needs the model to expose lm_head.weight and accept
        # return_final_hidden
        self.ignore_index = ignore_index
        self.fused_linear_ce = fused_linear_ce
        self.ce_chunk_size = ce_chunk_size
        # the run's tensor parallel, if any (set by the trainer). the fused
        # path reads the head weight directly, so it has to do what the head's
        # tp hooks would have done
        self.tp = None
        # the run's context parallel, if any (set by the trainer): the model
        # then sees only this rank's tokens of each row
        self.cp = None

    def target_count(self, labels: torch.Tensor) -> torch.Tensor:
        return (labels[:, 1:] != self.ignore_index).sum()

    def compute_loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.fused_linear_ce:
            ids = batch["input_ids"]
            # next-token shift; the last position has no target
            labels = torch.full_like(batch["labels"], self.ignore_index)
            labels[:, :-1] = batch["labels"][:, 1:]
            if self.cp is not None:
                # document masking finds the documents on the full row
                self.cp.set_documents(ids)
                # after the shift: a token's target may be on another rank
                ids, labels = self.cp.local(ids), self.cp.local(labels)
            hidden = model(ids, return_final_hidden=True, **model_inputs(batch))
            if self.tp is not None:
                hidden = self.tp.head_input(hidden)
            loss = fused_linear_cross_entropy(
                hidden,
                model.lm_head.weight,
                labels,
                self.ignore_index,
                self.ce_chunk_size,
                vocab_axis=self.tp.vocab_axis if self.tp is not None else None,
            )
            if self.cp is not None:
                # this rank's share of the mean over the whole row
                loss = loss * self.cp.loss_scale((labels != self.ignore_index).sum())
            return loss

        assert self.cp is None, "context parallel needs objective fused_linear_ce"
        logits = model(batch["input_ids"], **model_inputs(batch))
        return cross_entropy_loss(batch["labels"], logits, self.ignore_index)
