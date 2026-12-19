"""
the shuffled-image control for a vlm: the caption loss with each row's own
image against the loss with the images permuted within the batch. a model
that reads the image scores the true pairing clearly lower; one that has
learned captions as a language model alone scores the two the same, whatever
its loss.

    stats = image_control(model, objective, batches)
    stats["gap"]      # shuffled - true, nats per caption token

the permutation is a cyclic shift, so every row gets another row's image
(a random permutation leaves some rows their own). captions of the same
batch are the hardest negatives a loader gives for free; nothing is drawn
from a second pass over the data.

inside a training run: `ARObjective(shuffle_images=True)` shifts the images
whenever the model is in eval mode, so a config that differs only in that
key reports the shuffled loss as its eval loss, to hold against the same
checkpoint's ordinary eval.
"""

from collections.abc import Iterable

import torch
import torch.nn as nn


def shuffle_images(batch: dict[str, torch.Tensor], shift: int = 1) -> dict[str, torch.Tensor]:
    """`batch` with row i's image replaced by row (i - shift)'s. one image per row."""
    pixels = batch["pixel_values"]
    rows = batch["input_ids"].shape[0]
    assert pixels.shape[0] == rows, (
        f"{pixels.shape[0]} images for {rows} rows: the control needs one image per row"
    )
    assert rows > 1 and shift % rows != 0, "shuffling needs at least 2 rows and a real shift"
    return {**batch, "pixel_values": pixels.roll(shift, dims=0)}


@torch.no_grad()
def image_control(
    model: nn.Module, objective, batches: Iterable[dict[str, torch.Tensor]], shift: int = 1,
) -> dict[str, float]:
    """
    {"true", "shuffled", "gap", "tokens"}: the objective's loss per target
    token over `batches` with the true and the shifted images. the model is
    run in eval mode and put back.
    """
    training = model.training
    model.eval()
    totals = {"true": 0.0, "shuffled": 0.0}
    tokens = 0
    try:
        for batch in batches:
            count = int(objective.target_count(batch["labels"]))
            for name, inputs in (("true", batch), ("shuffled", shuffle_images(batch, shift))):
                totals[name] += float(objective.compute_loss(model, inputs)) * count
            tokens += count
    finally:
        model.train(training)
    assert tokens, "no target tokens in the batches"
    true, shuffled = totals["true"] / tokens, totals["shuffled"] / tokens
    return {"true": true, "shuffled": shuffled, "gap": shuffled - true, "tokens": tokens}
