"""
autoregressive next-token objective
"""

import torch
import torch.nn as nn

from torchure.loss.cross_entropy import cross_entropy_loss
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.objectives.image_control import shuffle_images


def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """batch entries the model takes besides the ids (e.g. a vlm's pixel_values)."""
    return {k: v for k, v in batch.items() if k not in ("input_ids", "labels", "source")}


class SourceLoss:
    """
    the training loss of a mix, split by source. the loader labels each row
    of a mix with its source (batch["source"]); an objective adds every
    microbatch's per-token losses here, and the trainer reads and resets the
    totals at its log points.

    stats is (2, num_sources): the summed token losses and the token counts
    they average over. both are plain sums of this rank's tokens, so the
    totals over dp x cp ranks (and the last pipeline stage) are the run's.
    """

    def __init__(self, num_sources: int, device: torch.device):
        self.stats = torch.zeros(2, num_sources, dtype=torch.float64, device=device)

    def add(
        self, source: torch.Tensor, token_loss: torch.Tensor, counted: torch.Tensor,
        scale: float | torch.Tensor = 1.0,
    ) -> None:
        """
        source: (B,) source index per row. token_loss, counted: the rows'
        per-token losses (times `scale`) and which tokens the mean counts,
        (B, S) or flat.
        """
        B = len(source)
        self.stats[0].index_add_(0, source, token_loss.detach().view(B, -1).sum(1).double() * scale)
        self.stats[1].index_add_(0, source, counted.view(B, -1).sum(1).double())


class ARObjective:
    def __init__(
        self,
        ignore_index: int = -100,
        fused_linear_ce: bool = True,
        ce_chunk_size: int = 4096,
        # the vlm control (objectives/image_control.py): in eval mode, give
        # every row another row's image
        shuffle_images: bool = False,
    ):
        # fused_linear_ce needs the model to expose lm_head.weight and accept
        # return_final_hidden
        self.ignore_index = ignore_index
        self.fused_linear_ce = fused_linear_ce
        self.ce_chunk_size = ce_chunk_size
        self.shuffle_images = shuffle_images
        # the run's tensor parallel, if any (set by the trainer). the fused
        # path reads the head weight directly, so it has to do what the head's
        # tp hooks would have done
        self.tp = None
        # the run's context parallel, if any (set by the trainer): the model
        # then sees only this rank's tokens of each row
        self.cp = None
        # per-source loss of a mix, if the trainer logs it (SourceLoss)
        self.source_loss: SourceLoss | None = None

    def target_count(self, labels: torch.Tensor) -> torch.Tensor:
        return (labels[:, 1:] != self.ignore_index).sum()

    def compute_loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.shuffle_images and not model.training:
            batch = shuffle_images(batch)
        # a batch held by an older checkpoint has no source
        source = batch.get("source") if self.source_loss is not None else None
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
            token_loss = None
            if source is not None:
                token_loss = torch.zeros(labels.numel(), device=labels.device)
            loss = fused_linear_cross_entropy(
                hidden,
                model.lm_head.weight,
                labels,
                self.ignore_index,
                self.ce_chunk_size,
                vocab_axis=self.tp.vocab_axis if self.tp is not None else None,
                softcap=model.logit_softcap,
                token_loss=token_loss,
            )
            if token_loss is not None:
                self.source_loss.add(source, token_loss, labels != self.ignore_index)
            if self.cp is not None:
                # this rank's share of the mean over the whole row
                loss = loss * self.cp.loss_scale((labels != self.ignore_index).sum())
            return loss

        assert self.cp is None, "context parallel needs objective fused_linear_ce"
        logits = model(batch["input_ids"], **model_inputs(batch))
        if source is None:
            return cross_entropy_loss(batch["labels"], logits, self.ignore_index)
        token_loss = torch.zeros(batch["labels"].shape, device=logits.device)
        loss = cross_entropy_loss(batch["labels"], logits, self.ignore_index, token_loss)
        counted = torch.zeros_like(batch["labels"], dtype=torch.bool)
        counted[:, :-1] = batch["labels"][:, 1:] != self.ignore_index
        self.source_loss.add(source, token_loss, counted)
        return loss
