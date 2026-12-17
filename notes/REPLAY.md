# Fixed-token replay

## Work log

- Traced source discovery, global batch slicing, launch records, held-out
  evaluation and the trainer's one-batch lookahead. Streaming checkpoints
  contain rank-local state; replay must instead record consumed global rows.
- Checked the official DCLM baseline listing: `.jsonl.zst` shards, not
  seekable JSONL ranges. Plan: sample without replacement, tokenize in
  chunks into a shared read-only uint32 cache, then shuffle fixed rows.
- Borrow Zephon's separation of data order from execution settings and its
  continuation tests. Indexed rows need neither virtual lanes nor tracking
  of in-flight documents.
- Added `ReplayLoader`, training-only config dispatch and a global cursor
  in `trainer.pt`. The cursor excludes the held batch. Evaluation retains
  the streaming path. Launch records include the exact token prefix SHA-256.

## Running

```sh
uv run -m torchure.train.train --config configs/qwen3_dense_dclm_replay.json
```

This single-GPU example pins the DCLM dataset revision and trains for 4,578
steps (about two passes at 32 x 4096). The first launch downloads and tokenizes
the subset before step one. Even `--steps 1` builds the full configured cache.
To use eight data ranks, set `mesh.dp` to 8 and launch with `torchrun --nproc-per-node 8`.

For one raw text `data.source`, add this inside `data`:

```json
"replay": {
  "tokens": 300000000,
  "subset_seed": 42,
  "shuffle_seed": 123,
  "cache_dir": "~/.cache/torchure/replay"
}
```

Only `tokens` is required. Seeds default independently to `data.seed`.
Omit `replay` for streaming. Mix scripts, conversations, images and token
shards aren't replay inputs.

## Semantics and costs

- Sample blocks without replacement: `data.block_mb` ranges for JSONL,
  whole shards for gzip/zstd, row groups for Parquet. This is **not**
  uniform document sampling: DCLM may draw from only a few large shards.
  Keep file order inside blocks, append EOS per document and take exactly
  the requested prefix, possibly ending mid-document. An undersized source
  fails instead of repeating. Packing spans blocks.
- One process builds under a filesystem lock, then publishes by atomic
  rename. Use a writable POSIX cache (prefer node-local SSD). The token file
  uses 4 bytes/token, shared via read-only mmap; pages are reclaimable, not
  pinned. Budget extra host memory for a compressed shard, tokenization and
  the OS page cache. No download or tokenizer workers during replay.
- Launch the largest budget first. Smaller budgets reuse its prefix; growing
  a cache rebuilds from scratch and temporarily needs space for both files.
  Sequence length, shuffle seed and topology don't affect token selection.
  Use immutable HTTP URLs; local identity uses absolute paths, sizes and
  mtimes. Pin Hub revisions to avoid resolving a moving branch on cache hits.
- Shuffle complete rows each epoch, dropping only the final partial row
  (300M at length 4096: 73,242 rows, 768 tokens unused). Never truncate
  an epoch for divisibility. Epoch boundaries may fall inside a microbatch.
- With `checkpointing.resume_dataloader=true`, resume at a step boundary
  with the same source, tokenizer, budget, seeds, sequence length and global
  batch. DP and microbatch size may change subject to normal divisibility.
  This guarantees data, not identical floating-point reductions or RNG.
  Setting it false starts a new shuffle. Use separate held-out eval data.

## Verification

- `tests/data_sources.py` passed: Zstd and multi-range JSONL, one read-only
  cache across nested budgets and sequence lengths, rejected over-budget
  builds, complete epochs and identical batches at DP 1/2/4/8.
- `tests/trainer.py --experiments-only` passed on CPU/Gloo. Resumed a
  one-rank checkpoint on two ranks at row 16 of a 17-row epoch; steps 3-8
  matched uninterrupted losses within the trainer suite's tolerance.
- `tests/config.py`, `tests/mixture_loader.py`, validation of the new example,
  `uvx ruff@0.14.0 check .` and `git diff --check` passed.
- Scale smoke: injected synthetic uint32 chunks at the tokenizer output,
  wrote 300M tokens once, mapped the same 1,200,000,000-byte file in two
  loader instances and checked 100 microbatches per instance. This checks
  storage and indexing, not real tokenization throughput or physical RSS.
- Live Hub check: enumerated 27,838 pinned DCLM shards and decoded ten
  records with string `text` from a 1 MiB range of the first sampled shard.
  No full 300M DCLM build or GPU training run yet.
