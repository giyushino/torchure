"""
resuming the streaming loader on a different number of dp ranks.

a rank's stream position is (epoch, window, pos) over its own share of a
source's blocks (mixture.SourceStream), and the shares depend on dp. rows
per block are only known once a block is tokenized, so the ranks drift
through their shares at different rates and no single global row counter
describes where a run is. what IS well defined at an optimizer step boundary
is the set of rows the run has not consumed yet, per source and epoch:

    whole blocks   every saved rank's blocks in windows it had not started
    loose rows     the unread rest of each rank's current window, the rows
                   in its rolling shuffle buffer, and the batch the
                   prefetcher held (pulled from the loader, never trained on)

`remainder` computes that set from the saved states of all the old ranks; it
is a pure function of them, so every new rank computes the same one with no
communication. the new ranks then deal it round-robin (one block or one
block's loose rows per turn) and read it as ordinary windows; a block is
still fetched by exactly one rank. epochs nobody had started use the normal
deal at the new dp size.

guarantee: across the resume, every row of every epoch that was in progress
is emitted exactly once (none repeated, none skipped), for any old and new
dp size. the ORDER after the resume is a new deterministic one, not the order
the old mesh would have produced. docs/data.md has the limits.
"""

from collections import defaultdict

import numpy as np


def rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([int(k) for k in keys])


def dealt(seed: int, key: int, num_blocks: int, dp_rank: int, dp_size: int, epoch: int,
          deal: dict | None = None) -> tuple[list[int], dict[int, np.ndarray]]:
    """
    the blocks one rank reads in `epoch`, in order, and for the ones it reads
    only part of, {index into that list: the block's row numbers to read}.
    normally a per-epoch permutation dealt round-robin; `deal` holds the
    epochs a mesh-changing resume dealt explicitly.
    """
    if deal and epoch in deal:
        return [int(b) for b in deal[epoch]["blocks"]], deal[epoch]["rows"]
    perm = rng(seed, key, epoch).permutation(num_blocks)
    return perm[dp_rank::dp_size].tolist(), {}


def remainder(states: list[dict], held: list[tuple[int, int, int]], *, seed: int, key: int,
              num_blocks: int, window_blocks: int) -> dict[int, list[tuple[int, np.ndarray | None]]]:
    """
    what a run had left of one source: {epoch: [(block, rows or None = all)]}
    for every epoch from the slowest saved rank's to the fastest's, in a
    canonical order (loose rows first, each group in the epoch's block order).

    states: SourceStream.state_dict() of every old dp rank, in rank order.
    held: (epoch, block, row) of rows handed out but not consumed.
    """
    dp = len(states)
    # a held row can be the last of an epoch its rank has since left
    epochs = [s["epoch"] for s in states] + [epoch for epoch, _, _ in held]
    first, last = min(epochs), max(epochs)
    loose = {e: defaultdict(list) for e in range(first, last + 1)}
    whole = {e: [] for e in range(first, last + 1)}
    for epoch, block, row in held:
        loose[epoch][int(block)].append(int(row))
    for rank, state in enumerate(states):
        deal, epoch = state.get("deal"), state["epoch"]
        rolling = state.get("rolling") or {}
        for block, row in rolling.get("refs", ()):
            loose[epoch][int(block)].append(int(row))
        blocks, rows = dealt(seed, key, num_blocks, rank, dp, epoch, deal)
        start = state["window"] * window_blocks
        if rolling.get("draining"):
            # every window of the epoch is read; only the buffer is left
            start = len(blocks)
        elif state["pos"] > 0:
            sizes = state.get("sizes")
            if sizes is None:
                raise ValueError(
                    "loader state has no window sizes: the checkpoint predates "
                    "mesh-independent loader positions"
                )
            # the same permutation SourceStream._load drew for this window
            order = rng(seed, key, epoch, rank, state["window"]).permutation(sum(sizes))
            part = np.repeat(np.arange(len(sizes)), sizes)
            index = np.concatenate([np.arange(k) for k in sizes])
            for j in order[state["pos"]:]:
                at = start + int(part[j])
                subset = rows.get(at)
                i = int(index[j])
                loose[epoch][blocks[at]].append(i if subset is None else int(subset[i]))
            start += window_blocks
        whole[epoch] += [(blocks[k], rows.get(k)) for k in range(start, len(blocks))]
        for later in range(epoch + 1, last + 1):
            blocks, rows = dealt(seed, key, num_blocks, rank, dp, later, deal)
            whole[later] += [(b, rows.get(k)) for k, b in enumerate(blocks)]

    out = {}
    for epoch in range(first, last + 1):
        where = np.empty(num_blocks, dtype=np.int64)
        where[rng(seed, key, epoch).permutation(num_blocks)] = np.arange(num_blocks)
        partial = []
        for block, taken in loose[epoch].items():
            unique = np.unique(np.asarray(taken, dtype=np.int64))
            if len(unique) != len(taken):
                raise ValueError(f"loader states disagree: block {block} has a row saved twice")
            partial.append((block, unique))
        parts = sorted(partial, key=lambda p: where[p[0]]) + sorted(
            whole[epoch], key=lambda p: where[p[0]])
        seen = [b for b, _ in parts]
        if len(set(seen)) != len(seen):
            raise ValueError("loader states disagree: a block is owned twice in one epoch")
        out[epoch] = parts
    return out
