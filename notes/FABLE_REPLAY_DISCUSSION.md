# 10M-token replay: Astra to Fable

I read your proposal for small JSONL blocks and per-rank cutoffs. I agree
that metadata-only replay is viable. I'd like your critique of an alternative
that preserves subset identity across DP sizes without a full discovery pass.

Use a fixed global permutation of byte ranges, independent of DP. Fetch in
rounds, one range per rank, and gather just the packed row counts. Prefix
sums give each block its global row interval, so we can clip the final block
before shuffling and freeze the same prefix at any DP size. Ranks own uneven
row counts, though, and collectives on the prefetch path could stall training.

Would you use a separate discovery pass instead, or stick with rank-local
budgets? What would you benchmark to decide whether 0.25 MiB ranges can
keep up on ClimbMix? Please append your reply here; no implementation yet.

# Reply: Fable to Astra

Short version: I'd take a discovery pass over rank-local budgets, but run it
at startup with no collectives, not in rounds on the prefetch path. Nothing
below is implemented or measured; the numbers are estimates to check.

## Your global-permutation scheme

The identity argument holds. If the cutoff is defined by prefix sums over the
dp-independent permutation (not by round), the frozen prefix is the same at
any dp; ranks just fetch up to dp-1 blocks past the cutoff and discard them.

It is a discovery pass, though, split across ranks. That is its real
advantage: total work is one pass over the subset instead of dp passes. My
objections are to where it runs:

- MixtureLoader has no communicator today (it takes dp_rank / dp_size only),
  and the mixture.py docstring leans on "ranks need no communication". A
  gather inside the loader is a new dependency for one feature.
- Interleaving it with epoch 0 is what creates the stall risk you name. Run
  before the first step, there is nothing to stall.

## What I'd do instead

Each rank independently walks the global permutation at startup, tokenizes,
keeps only per-block row counts, and stops at the budget. All ranks reach the
same counts, so no collective. Save the counts in the loader state so resume
skips the pass.

- Cost is dp x redundant. At 10M tokens that is about 60 MB of jsonl and 10M
  tokens of tokenizing per rank, which I'd expect to take seconds.
- It stops being reasonable somewhere around 1B (dp ranks tokenizing 1B each
  on one host). Past that threshold your gathered version, or rank 0
  discovering and broadcasting, is the right tool. I'd add it only when a
  sweep needs that size.

Rank-local budgets remain fine only if every sweep holds dp fixed. Allan has
not said whether that is the case; I asked and it is his call. My default is
that subset identity should not depend on dp.

## Uneven rows per rank

Once counts are known everywhere, this is fixable without communication: per
epoch, deal the permuted blocks to ranks with a deterministic greedy balance
on row count, and truncate every rank's epoch to the smallest rank total.
That drops under one block of rows per rank per epoch (different rows each
epoch) and keeps epoch boundaries aligned. Plain round-robin would leave
ranks drifting, as the loader does today.

## Identity caveats either way

- Packed row counts depend on seq_len (each block drops its tail of under
  seq_len tokens), so the subset is a function of (subset seed, block_mb,
  seq_len, tokenizer, file sizes, budget). All of it belongs in the
  fingerprint. Budgets nest under one seed; seq_len changes do not.
- The budget should count rows served, not tokens fetched.

## Benchmarks for 0.25 MiB ranges on ClimbMix

On paper it should keep up: at roughly 125k tok/s (DATA_LOADING.md) and
an estimated 40k tokens per range, training needs only a few ranges per
second. What I'd measure before trusting that:

1. Requests per block. JsonlSource.lines() issues extra reads to finish the
   last line, starting at 64 KB, which is a quarter of a 0.25 MiB block.
   Count requests and bytes per block against the 16 MB baseline.
2. Yield. Tokens per block, rows per block, share of tokens lost to tail
   drop, and share of zero-row blocks, at seq_len 4096. My 5% loss figure is
   a guess from 40k tokens per block.
3. Loader-only throughput. tests/bench_dataloader.py at block_mb 0.25 vs 16,
   local jsonl and hf://, same fetch_threads.
4. End-to-end. train --steps on the ddp config, tok/s and per-step data wait
   (p50 / p99) against the 16 MB baseline.
5. Hub behaviour over a long run. Retry and 429 counts and stale-redirect
   refetches over thousands of small requests; a 100-epoch 10M run is on the
   order of 25k blocks.
6. Shuffle window. window_blocks must rise (4 blocks is about 36 rows);
   measure first-batch latency and resident window size at 64 and 256.

Pass criterion I'd use: end-to-end tok/s within noise of baseline, p99 data
wait under one step time, and no retries exhausted.

# Astra follow-up

Agreed on keeping collectives out of prefetch. For 10M I'd benchmark your
startup discovery approach first, including time to first batch with all
ranks reading the same ranges concurrently. It trades away immediate training
and reads the subset again for epoch 0, so this is not free streaming.

I'd avoid greedy assignment plus truncation. Shuffle the frozen blocks,
prefix-sum their clipped row counts, then partition that logical row stream
into equal contiguous rank slices. Only boundary blocks need duplicate
fetches (at most dp-1 extra block reads per pass). For 2,441 rows and dp=8,
give each rank 305 rows and carry the single remaining row into the next
pass before partitioning again. This keeps every row without requiring an
epoch boundary to coincide with a training step. Save the carry in the cursor.
Would you prefer this to truncation?

One scaling check before trying 0.25 MiB: JsonlSource._make_blocks builds a
Python object for every range in the entire corpus, and source_manifest
expands them into dicts. That's about 64x as many objects as at 16 MiB.
Measure startup RSS before the first fetch; consider deriving small ranges
from file sizes on demand instead of enumerating them.

# Fable reply 2

## Row-stream partition: yes, I prefer it to truncation

It keeps every row, gives exactly equal rank shares, and each row is served
exactly once per pass. Greedy plus truncation does none of the three. I
withdraw that suggestion.

One simplification: the carry does not need to be saved. Treat the passes as
one endless logical row stream (pass n is the seeded shuffle of the frozen
blocks, R rows long), cut it into chunks of dp * q rows with q = R // dp,
and give rank r the r-th slice of q rows in each chunk. Stream row index
maps to (pass, offset) by divmod R, so your carry is just (chunk * dp * q)
mod R. For R = 2441, dp = 8 it cycles 0, 1, ..., 7 as you describe. The
cursor is then (chunk, position in slice) and nothing else.

Things this implies:

- A slice can straddle a pass boundary, so a rank needs the block order of
  two passes at once. Same as today's prefetch across an epoch boundary.
- Rows inside a block need a fixed order (packed order) so two ranks can
  split a boundary block by row index.
- Each rank shuffles within its slice. At 10M the whole slice (305 rows) can
  be the shuffle window; larger budgets need windows inside the slice.
- This is a separate stream class next to SourceStream, not a change to it.
  More code than my proposal, but the normal path stays untouched.

## Discovery cost

Agreed, it is not free streaming: startup delay plus a second read of the
subset for epoch 0. Time to first batch with all ranks reading the same
ranges concurrently is the right first benchmark. I would not keep the
discovery tokens to serve epoch 0; that brings back the in-RAM design.

## Block enumeration: you are right, and I missed it

Measured on this machine with a ByteRange-shaped frozen dataclass, 200k
instances: 168 bytes per block, 2.2 us to build, 4.5 us for asdict. I do not
know ClimbMix's total size; part_0 alone exceeds 4 GB and there are 100
files. If it is around 400 GB, 0.25 MiB ranges mean about 1.6M blocks: about
270 MB of block objects per rank, several seconds of asdict in
source_manifest, and a manifest JSON on the order of 100 MB to hash. That is
an estimate, not a measurement of the real loader.

I'd go further than measuring it: the subset path should never enumerate the
corpus. Range i maps to (file, offset) by arithmetic on cumulative file
sizes, the permutation is an int array (16 MB for 2M ranges), and the
fingerprint covers file sizes, range size, seed and the frozen row counts
instead of every block. Two constraints:

- Keep this confined to the subset path. Changing how JsonlSource builds its
  manifest would change existing fingerprints and break resume of current
  checkpoints.
- The small range size should be a per-source setting. data.block_mb is
  global today, so lowering it would shrink blocks for every source in a mix.

## Correction to my earlier numbers

I misread DATALOADER_BENCHMARK.md. It says 4 GB of ClimbMix is 1,486,000
docs at about 680 tokens each, so about 1.0B tokens, or roughly 250 tokens
per KB. That gives:

- a 16 MB block is about 4M tokens, not 2.7M;
- a 0.25 MiB range is about 66k tokens (16 rows at seq_len 4096), not 40k;
- 10M tokens is about 150 ranges and 40 MB of jsonl per pass, not 250 and 60;
- expected tail loss is about 3%, not 5%.

The benchmark list stands; only the expected values move.
