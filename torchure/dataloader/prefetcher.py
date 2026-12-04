"""
host->device prefetching for the training loop.

the prefetcher always holds one batch the loop hasn't consumed, so the
dataloader's own state is one batch ahead of training. a checkpoint saves that
held batch (`state_dict`) and resume hands it back as `first_batch`, so the
resumed run sees every batch exactly once.

the loader never runs out (each source starts its next epoch itself); if
one does, the prefetcher ends too.
"""

import torch


def move_batch(batch: dict[str, torch.Tensor], device, non_blocking=False):
    """Packed-text labels are the input tensor itself. Transfer it just once."""
    shared = batch["labels"] is batch["input_ids"]
    moved = {k: v.to(device, non_blocking=non_blocking) for k, v in batch.items()
             if not (shared and k == "labels")}
    if shared:
        moved["labels"] = moved["input_ids"]
    return moved


class CUDAPrefetcher:
    """
    copies batch N+1 to the gpu on a side stream while batch N computes.
    needs pin_memory=True on the dataloader, or the copy silently blocks.

    on a cpu device (the trainer's test path) there is no copy and no
    stream; it only holds the one batch ahead, so checkpoints look the same.
    """
    def __init__(
        self,
        loader_iter,
        device: torch.device,
        first_batch: dict[str, torch.Tensor] | None = None,
    ):
        self.loader_iter = loader_iter
        self.device = device
        self.stream = torch.cuda.Stream() if device.type == "cuda" else None
        self.next_batch: dict[str, torch.Tensor] | None = None
        # first_batch: the held batch from a checkpoint; it goes out before
        # anything is pulled from the (already advanced) loader
        self._preload(first_batch)

    def state_dict(self) -> dict:
        """the batch pulled from the loader but not yet handed to training."""
        if self.next_batch is None:
            return {"next_batch": None}
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
        return {"next_batch": move_batch(self.next_batch, "cpu")}

    def _preload(self, batch: dict[str, torch.Tensor] | None = None) -> None:
        if batch is None:
            try:
                batch = next(self.loader_iter)
            except StopIteration:
                self.next_batch = None
                return
        if self.stream is None:
            self.next_batch = batch
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = move_batch(batch, self.device, non_blocking=True)

    def __iter__(self):
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        if self.next_batch is None:
            raise StopIteration
        batch = self.next_batch
        if self.stream is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            # so the allocator doesn't free them while compute still uses them
            current = torch.cuda.current_stream()
            for v in set(batch.values()):
                v.record_stream(current)
        self._preload()
        return batch
