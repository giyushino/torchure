"""
host->device prefetching for the training loop.

the prefetcher always holds one batch the loop hasn't consumed, so the
dataloader's own state is one batch ahead of training. a checkpoint saves that
held batch (`state_dict`) and resume hands it back as `first_batch`, so the
resumed run sees every batch exactly once.

the loader never runs out (each source starts its next epoch itself); if
one does, the prefetcher ends too.

`wait_seconds` / `wait_max` are how long the training thread was blocked on
the loader (the `next()` that refills the held batch) since `take_wait()`
last read them: host time, exact on cuda too. the trainer reports them per
rank at log points, so a slow window can be put down to a starved loader
(a window boundary, an epoch restart) or cleared of it.
"""

import time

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
        # seconds blocked on the loader since take_wait(): total, longest single wait
        self.wait_seconds = 0.0
        self.wait_max = 0.0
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

    def take_wait(self) -> tuple[float, float]:
        """(total, longest) seconds blocked on the loader since the last call."""
        waited = self.wait_seconds, self.wait_max
        self.wait_seconds = self.wait_max = 0.0
        return waited

    def _preload(self, batch: dict[str, torch.Tensor] | None = None) -> None:
        if batch is None:
            t0 = time.perf_counter()
            try:
                batch = next(self.loader_iter)
            except StopIteration:
                self.next_batch = None
                return
            finally:
                waited = time.perf_counter() - t0
                self.wait_seconds += waited
                self.wait_max = max(self.wait_max, waited)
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
