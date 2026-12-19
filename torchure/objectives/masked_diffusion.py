"""
masked diffusion objective (MDLM, Sahoo et al. 2024 / LLaDA, Nie et al. 2025).

forward process: each sequence draws a noise level t ~ U(eps, 1) and every
token is independently replaced by [MASK] with probability t. the model sees
the noised sequence with bidirectional attention (model config
`causal: false`) and predicts the original token at every masked position.

loss, an upper bound on the sequence nll:

    E_t [ (1/t) * sum over masked i of -log p(x_i | x_t) ] / num_tokens

no next-token shift: position i predicts its own token.

evaluation: one pass is a one-sample estimate of the expectation over t (and
over the masks), and a noisy one: most of its variance is the number of
tokens a row happens to mask against the 1/t it is weighted by. with
`eval_samples` K > 1 a model in eval mode gets K passes per batch, averaged.
`eval_sampling` says how a row's K noise levels are drawn:

    "count"       (default) the row masks exactly l of its n tokens, l uniform
                  on 1..n, weighted n / l: the same expectation as t ~ U(0, 1)
                  with independent masks (integrate t out: both give a mask
                  set of size m the weight (m-1)! (n-m)! / n!), without the
                  variance of the count. llada's evaluation form (Nie et al.
                  2025, eq. 6; Ou et al. 2024). it is the bound itself; the
                  training loss is the same integral cut off at t >= eps.
    "stratified"  t = eps + (1 - eps) * (u + k / K mod 1) for one u per row,
                  independent masks: the training loss's own expectation,
                  one level in each K-th of the range.
    "iid"         K independent passes of the training loss.

with "count" the K counts of a row are stratified over 1..n the same way.

document masking (`doc_eos_id`): packed documents otherwise attend to each
other in both directions. the model's own doc mask (layers.doc_mask) can't do
it: it is causal, and it finds the documents by eos in the ids it is given,
which here may have been replaced by [MASK]. so the documents are found on
the CLEAN ids, before the noise, and the model gets a block mask without the
causal term, plus positions that restart per document.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.models.layers import FLEX_BLOCK
from torchure.objectives.autoregressive import SourceLoss, model_inputs


EVAL_SAMPLINGS = ("count", "stratified", "iid")


def document_ids(ids: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (doc, position_ids) of packed rows (B, S), as layers.doc_mask numbers
    them: a document ends at (and includes) an eos, positions restart at 0
    per document, and a row starting mid-document numbers that fragment from
    0 too. `ids` must be the clean ids.
    """
    B, S = ids.shape
    starts = torch.ones_like(ids, dtype=torch.bool)
    starts[:, 1:] = ids[:, :-1] == eos_id
    doc = starts.cumsum(dim=1)
    idx = torch.arange(S, device=ids.device).expand(B, S)
    return doc, idx - torch.where(starts, idx, 0).cummax(dim=1).values


def bidirectional_doc_mask(doc: torch.Tensor) -> BlockMask:
    """
    the flex attention BlockMask of "a token attends to every token of its
    own document", from doc ids (B, S) that don't decrease along a row. as
    layers._doc_block_mask, built from the docs at each block's two ends
    instead of evaluating the mask on all S x S pairs:
      some pair of blocks i, j attends   their doc ranges overlap
      every pair attends                 both blocks lie in one and the same
                                         doc (and neither is a short last
                                         block, whose padding is masked)
    """
    B, S = doc.shape
    blocks = -(-S // FLEX_BLOCK)
    first = torch.arange(blocks, device=doc.device) * FLEX_BLOCK
    last = (first + FLEX_BLOCK - 1).clamp_max(S - 1)
    lo, hi = doc[:, first], doc[:, last]                              # (B, blocks)
    # [b, i, j]: query block i, key block j
    some = (lo[:, :, None] <= hi[:, None, :]) & (lo[:, None, :] <= hi[:, :, None])
    whole = (lo == hi) & (last - first + 1 == FLEX_BLOCK)             # one doc, full length
    every = whole[:, :, None] & whole[:, None, :] & (lo[:, :, None] == lo[:, None, :])

    def mask_mod(b, h, q, kv):
        return doc[b, q] == doc[b, kv]

    def ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dense = dense[:, None].to(torch.int32)                        # one mask for all heads
        return (
            dense.sum(dim=-1, dtype=torch.int32),
            dense.argsort(dim=-1, descending=True, stable=True).to(torch.int32),
        )

    return BlockMask.from_kv_blocks(
        *ordered(some & ~every), *ordered(every),
        BLOCK_SIZE=FLEX_BLOCK, mask_mod=mask_mod, seq_lengths=(S, S),
    )


@contextmanager
def documents(model: nn.Module, clean_ids: torch.Tensor, eos_id: int | None):
    """
    run `model` with bidirectional document masking over the documents of
    `clean_ids`. the model asks `self.document_mask(ids)` for (positions,
    mask) when its doc_mask_eos is set (models/dense.py); for the duration
    that is answered from the clean ids, whatever ids the forward is given.
    """
    if eos_id is None:
        yield
        return
    assert not getattr(model, "causal", True), (
        "the objective's document masking is bidirectional: it needs model config "
        "causal: false (a causal model uses the top-level doc_mask)"
    )
    doc, position_ids = document_ids(clean_ids, eos_id)
    mask = bidirectional_doc_mask(doc)
    before = model.doc_mask_eos
    model.doc_mask_eos = eos_id
    model.document_mask = lambda ids: (position_ids, mask)
    try:
        yield
    finally:
        del model.document_mask
        model.doc_mask_eos = before


class MaskedDiffusionObjective:
    def __init__(
        self,
        mask_token_id: int,
        ignore_index: int = -100,
        # floor on t, so 1/t stays bounded
        eps: float = 1e-3,
        fused_linear_ce: bool = True,
        ce_chunk_size: int = 4096,
        # passes per batch when the model is in eval mode: the monte carlo
        # estimate of the nll bound over t. 1: one draw per row, as training
        eval_samples: int = 1,
        # how a row's eval_samples noise levels are drawn (module docstring)
        eval_sampling: str = "count",
        # bidirectional document masking for packed rows: the eos id that
        # ends a document (None: documents attend to each other)
        doc_eos_id: int | None = None,
    ):
        assert eval_samples >= 1, "eval_samples must be at least 1"
        assert eval_sampling in EVAL_SAMPLINGS, f"unknown eval_sampling {eval_sampling!r}"
        self.mask_token_id = mask_token_id
        self.ignore_index = ignore_index
        self.eps = eps
        self.fused_linear_ce = fused_linear_ce
        self.ce_chunk_size = ce_chunk_size
        self.eval_samples = eval_samples
        self.eval_sampling = eval_sampling
        self.doc_eos_id = doc_eos_id
        # set by the trainer, as for ARObjective
        self.tp = None
        self.cp = None
        self.source_loss: SourceLoss | None = None

    def target_count(self, labels: torch.Tensor) -> torch.Tensor:
        return (labels != self.ignore_index).sum()

    def noise(
        self, ids: torch.Tensor, labels: torch.Tensor, t: torch.Tensor | None = None,
        exact_count: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        (noised ids, targets with ignore_index off the masked positions, t per row).
        t: the rows' noise levels (B, 1); drawn from U(eps, 1) if not given.
        exact_count: a row masks exactly round(t * n) of its n valid tokens,
        chosen uniformly, instead of each one with probability t.
        """
        B, S = ids.shape
        valid = labels != self.ignore_index
        if t is None:
            t = self.eps + (1 - self.eps) * torch.rand(B, 1, device=ids.device)
        if exact_count:
            count = (t * valid.sum(1, keepdim=True)).round().long()
            # a random order of each row's valid tokens; the first `count` are masked
            order = torch.rand(B, S, device=ids.device).masked_fill(~valid, 2.0)
            rank = order.argsort(dim=1).argsort(dim=1)
            masked = (rank < count) & valid
        else:
            masked = (torch.rand(B, S, device=ids.device) < t) & valid
        noised = torch.where(masked, self.mask_token_id, ids)
        targets = torch.where(masked, labels, self.ignore_index)
        return noised, targets, t

    def noise_levels(
        self, labels: torch.Tensor, samples: int, sampling: str | None = None
    ) -> torch.Tensor:
        """
        (samples, B, 1) noise levels for `samples` passes over rows with
        these labels (see the module docstring). each level on its own has
        the distribution a single pass would draw from.
        """
        sampling = sampling or self.eval_sampling
        assert sampling in EVAL_SAMPLINGS, f"unknown eval_sampling {sampling!r}"
        B, device = labels.shape[0], labels.device
        if sampling == "iid":
            u = torch.rand(samples, B, 1, device=device)
        else:
            # a randomly shifted lattice: one level in each 1/samples of the range
            offsets = torch.arange(samples, device=device).view(-1, 1, 1) / samples
            u = (torch.rand(1, B, 1, device=device) + offsets) % 1.0
        if sampling != "count":
            return self.eps + (1 - self.eps) * u
        # l uniform on 1..n, as the fraction l / n the weights divide by
        n = (labels != self.ignore_index).sum(1, keepdim=True).clamp_min(1)
        return ((u * n).floor().clamp_max(n - 1) + 1) / n

    def nll_bound(
        self, model: nn.Module, batch: dict[str, torch.Tensor], samples: int,
        sampling: str | None = None,
    ) -> torch.Tensor:
        """
        the batch's nll bound per token (nats), averaged over `samples`
        passes with the noise levels of `noise_levels`. exp of it bounds the
        perplexity from above.
        """
        sampling = sampling or self.eval_sampling
        total = 0.0
        for t in self.noise_levels(batch["labels"], samples, sampling):
            total = total + self._loss(model, batch, t, exact_count=sampling == "count")
        return total / samples

    def compute_loss(self, model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.eval_samples > 1 and not model.training:
            return self.nll_bound(model, batch, self.eval_samples)
        return self._loss(model, batch)

    def _loss(
        self, model: nn.Module, batch: dict[str, torch.Tensor], t: torch.Tensor | None = None,
        exact_count: bool = False,
    ) -> torch.Tensor:
        labels = batch["labels"]
        noised, targets, t = self.noise(batch["input_ids"], labels, t, exact_count)
        weights = (1 / t).expand_as(targets)
        if self.cp is not None:
            assert self.doc_eos_id is None, (
                "the objective's document masking doesn't support context parallel"
            )
            # noise is drawn on the full row (cp peers share the rng stream,
            # so they draw the same), then each rank keeps its tokens
            assert self.fused_linear_ce, "context parallel needs objective fused_linear_ce"
            noised, targets, weights, labels = (
                self.cp.local(x) for x in (noised, targets, weights, labels)
            )
        num_tokens = self.target_count(labels)
        # per-source loss of a mix: each source's 1/t-weighted nll over its
        # own tokens. a batch held by an older checkpoint has no source
        source = batch.get("source") if self.source_loss is not None else None

        if self.fused_linear_ce:
            with documents(model, batch["input_ids"], self.doc_eos_id):
                hidden = model(noised, return_final_hidden=True, **model_inputs(batch))
            if self.tp is not None:
                hidden = self.tp.head_input(hidden)
            # only masked positions carry a target (~50% of tokens on average),
            # so drop unmasked rows before the vocab GEMMs; under tp all peers
            # hold the same targets so every rank keeps the same row count.
            flat_targets = targets.reshape(-1)
            masked_idx = (flat_targets != self.ignore_index).nonzero(as_tuple=False).squeeze(1)
            num_masked = masked_idx.numel()
            if num_masked == 0:
                if source is not None:
                    self.source_loss.add(
                        source,
                        torch.zeros(flat_targets.numel(), device=targets.device),
                        labels != self.ignore_index,
                    )
                loss = hidden.sum() * 0.0
                if model.lm_head.weight.requires_grad:
                    loss = loss + model.lm_head.weight.sum() * 0.0
                return loss
            # the fused loss averages over the masked tokens; rescale so the
            # result averages over all tokens instead
            scale = num_masked / num_tokens.clamp_min(1)
            flat_hidden = hidden.reshape(-1, hidden.shape[-1]).index_select(0, masked_idx)
            flat_weights = weights.reshape(-1).index_select(0, masked_idx) * scale
            sel_targets = flat_targets.index_select(0, masked_idx)
            sel_token_loss = None
            if source is not None:
                sel_token_loss = torch.zeros(num_masked, device=targets.device)
            loss = fused_linear_cross_entropy(
                flat_hidden,
                model.lm_head.weight,
                sel_targets,
                self.ignore_index,
                self.ce_chunk_size,
                vocab_axis=self.tp.vocab_axis if self.tp is not None else None,
                weights=flat_weights,
                softcap=model.logit_softcap,
                token_loss=sel_token_loss,
            )
            if sel_token_loss is not None:
                token_loss = torch.zeros(flat_targets.numel(), device=targets.device)
                token_loss.index_copy_(0, masked_idx, sel_token_loss)
                # undo the rescale folded into the weights
                self.source_loss.add(
                    source, token_loss, labels != self.ignore_index,
                    scale=num_tokens.clamp_min(1) / num_masked,
                )
            if self.cp is not None:
                loss = loss * self.cp.loss_scale(num_tokens)
            return loss

        with documents(model, batch["input_ids"], self.doc_eos_id):
            logits = model(noised, **model_inputs(batch))
        nll = F.cross_entropy(
            logits.flatten(0, 1).float(), targets.flatten(),
            ignore_index=self.ignore_index, reduction="none",
        )
        nll = nll * weights.flatten()
        if source is not None:
            self.source_loss.add(source, nll, labels != self.ignore_index)
        return nll.sum() / num_tokens.clamp_min(1)
