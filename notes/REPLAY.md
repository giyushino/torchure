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
- Added document-level holdout, token-budgeted external text evaluation,
  padding for uneven DP stripes and shared selection for standalone perplexity.
  Existing external batch-count evaluation still uses streaming.

## Running

```sh
uv run -m torchure.train.train --config configs/qwen3_dense_dclm_replay_mixed.json
```

This single-GPU example pins the DCLM dataset revision and trains for 4,578
steps (about 12 passes at 32 x 4096). The first launch downloads and tokenizes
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

## Mixing across shards

For data efficiency, start with `configs/qwen3_dense_dclm_replay_mixed.json`
(50M), then `configs/qwen3_dense_dclm_replay_mixed_25m.json` (25M).
Both use the same update budget, so the smaller pool repeats twice as often.
Build the larger pool first so the smaller one reuses its cache. Both
evaluate on the same fixed holdout. This samples across the full catalog
but does not guarantee a particular topic distribution. Check multiple
`subset_seed` values for sensitivity to the sampled files.

Changing the sampler or shuffle mode changes replay identity. The old
300M-token config keeps its original token order and cache key. Do not
set `shuffle_buffer_rows` for replay: it already has global random access.

```json
"replay": {
  "tokens": 50000000,
  "sample_blocks": 128,
  "subset_seed": 42,
  "shuffle_seed": 123,
  "shuffle_documents": true,
  "validation_tokens": 1048576,
  "validation_blocks": 32,
  "split_seed": 2026
}
```

- `sample_blocks` selects N distinct blocks without replacement. For compressed
  DCLM JSONL each block is a file. For plain JSONL or Parquet multiple blocks
  may come from the same file. Eligible documents are randomly permuted within
  each selected block, not taken from its contiguous prefix.
- Take the next document from whichever block has contributed the fewest
  tokens so far. This approximately balances tokens, not document counts.
  For a nested 25M comparison change only `tokens` and the run name: the
  first 25M cached tokens are identical, even when building independently.
  Match the schedule separately to the desired number of epochs or updates.
- `validation_blocks` independently enables this algorithm for the hash-split
  holdout. It uses `split_seed`, not `subset_seed`. Documents can come from
  the same files as training but identical text cannot cross the split.
- Each selected block must have at least `ceil(tokens / sample_blocks)`
  eligible tokens; the same requirement applies to validation. A short block
  fails explicitly rather than repeating or silently changing the sample.
  Cold builds read all selected blocks, including full downloads/decompression
  of compressed files. Budget RAM for one block's decoded text plus the
  selected token pool and per-document overhead. Cache hits skip this work.
- `shuffle_documents` permutes EOS-delimited documents globally per epoch,
  then packs rows from the shuffled stream using offsets into the existing
  mmap. As with row shuffle, the final incomplete row is excluded. A trailing
  fragment without EOS stays last to avoid fusing it to another document.
  The order is deterministic across ranks and resume. Changing this setting
  reuses the raw cache but invalidates an existing training cursor.

## Semantics and costs

- By default, sample blocks without replacement: `data.block_mb` ranges for JSONL,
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
  Setting it false starts a new shuffle.

## Validation

`configs/qwen3_dense_dclm_replay_eval.json` trains on 300M tokens, reserves
another 5M from DCLM, and evaluates 1M each from that holdout and ClimbMix
every 100 steps. To use only the internal split, omit `eval.sources`. To
use only external data, omit `validation_tokens` and `split_seed`.

- `validation_tokens` enables a fixed document partition before tokenization.
  SHA-256 of the split seed (default 2026) and exact UTF-8 text assigns
  roughly 10% of documents to the validation pool, 90% to train. Exact
  duplicate texts stay together, not near duplicates. These are candidate
  pools, not budget proportions: each must independently supply its budget.
  A small corpus may need a smaller holdout. A cold cache scans the two
  pools separately. Enabling the split changes the training dataset; start
  a new run rather than resuming an unsplit checkpoint.
- Validation block order uses `split_seed`, not the training subset seed.
  Holding the source revision, block geometry, tokenizer and split seed
  fixed preserves the validation prefix across training budgets and seeds.
  External sources are independent; **no cross-corpus deduplication**.
- `eval.every` enables evaluation. `eval.tokens` is a global input-token
  budget per dataset. The internal set uses at most `validation_tokens`,
  or the entire reserve if `eval.tokens` is omitted. External text sources
  can override the budget and sampling seed (default 1337), for example
  `"web": {"path": "data/web.jsonl", "tokens": 2000000, "seed": 7}`.
  Without a token budget, external sources use `eval.batches` per rank.
  Token-budgeted sets use the replay cache directory, not a second copy
  of the full dataset per process. Final partial batches use EOS padding
  and ignored targets. AR scores one fewer target per nonempty sequence.
- Metrics: `eval/heldout/loss`, `eval/<name>/loss` and `gap/heldout`
  (held-out loss minus mean training loss in the current logging window).
  `eval.source` retains `eval/loss`. `heldout` is reserved when splitting.
  For standalone perplexity, pass `--source heldout` or `--source climbmix`
  to `torchure.inference.eval_ppl`; `--num-batches` can cap a cached pass.

## Verification

- Validation extension: `tests/data_sources.py` checked repeated documents,
  stable validation prefixes across training seeds and budgets, and exact
  token coverage with four data ranks. `tests/trainer.py --experiments-only`
  compared both losses and the gap across DP 1 -> 2 with 143 and 79 input
  tokens, including a fully padded rank. Both passed. Standalone CPU
  `eval_ppl` matched the trainer's printed losses on both synthetic sources
  at step 8 (138 and 76 AR targets). Config tests, lint and diff checks passed.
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
