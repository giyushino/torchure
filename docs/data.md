# Data

How the streaming loader keeps its place, what it caches at startup, and
the tools around it. The loader's design and measurements are in
`notes/DATA_LOADING.md` and `notes/DATA_MIXING.md`; fixed token subsets are
in `notes/REPLAY.md`. This file covers what was added after those notes.

- [Resuming on a different number of data ranks](#resuming-on-a-different-number-of-data-ranks)
- [Shared startup metadata](#shared-startup-metadata)
- [Compressed JSONL](#compressed-jsonl)
- [Conversation sources in replay and token-budgeted eval](#conversation-sources-in-replay-and-token-budgeted-eval)
- [Train / eval overlap](#train--eval-overlap)
- [Offline tokenize and global shuffle](#offline-tokenize-and-global-shuffle)

## Resuming on a different number of data ranks

Code: `torchure/dataloader/remesh.py`, `MixtureLoader.load_states` and
`SourceStream.load_remainder` in `mixture.py`. Test: `tests/loader_remesh.py`.

### The guarantee

A streaming run checkpointed on `dp_old` data ranks can resume on any
`dp_new`. Across the resume, for every source:

- every row of every epoch that was in progress is read **exactly once**:
  no row the old run consumed is read again, and no row it had not consumed
  is skipped. This includes the rows of the batch each old rank's prefetcher
  held and the rows sitting in the rolling shuffle buffers.
- each step's rows per source are the ones the mix schedule planned
  (weights and the carried rounding credit are global, so they continue
  unchanged).
- a block is still fetched by one rank only.

What is **not** preserved is the order. The remaining rows are dealt to the
new ranks in a new deterministic order, so the resumed run's batches are not
the batches the old mesh would have produced, and its loss curve is not
bit-comparable to the uninterrupted run's. Resuming on the same number of
ranks is unchanged: bit-identical batches, the same code path and state as
before.

### Why not one global row counter

Fixed subsets (`data.replay`) have a topology-independent position because
their rows are indexed: a global cursor and a per-rank stripe. The streaming
loader cannot have one at the same cost, for two reasons that hold together:

1. Each rank reads its own share of the blocks, so that N ranks download
   and tokenize the corpus once between them, not N times.
2. How many rows a block yields is only known after it is tokenized.

So the ranks move through their shares at different speeds (ranks can even
be in different epochs of a small source), and "the run is at row K" has no
meaning that all ranks could act on without reading each other's blocks.
Two designs with a true global order were considered and rejected:

- a global row permutation per window, each rank taking its stripe: every
  rank must fetch and tokenize every block (dp x the work; the vlm loader
  has 1.75x headroom).
- a fixed number V of virtual streams per source, each rank owning V/dp of
  them: mesh independent only for dp sizes that divide V, V/dp resident
  windows per rank, and a different order for every existing run.

What is well defined at a step boundary is the *set* of rows not yet
consumed, and that is what the resume uses.

### How it works

Each rank's saved state is its cursor per source, `(epoch, window, pos)`,
as before, plus three things that cost nothing while training:

- `sizes`: rows per block of the window it is reading. With the window's
  permutation (a pure function of seed, source, epoch, rank and window) this
  says which rows of that window are left, without fetching it.
- `last`: where each row of the last batch it yielded came from, as
  `(epoch, block, row)`, and the mix credit carried into that batch's step.
  At a checkpoint that batch is the one the prefetcher holds.
- `dp_rank`.

On a resume with a different dp size every new rank loads the state of
**all** old ranks and calls `remesh.remainder` per source, a pure function,
so the ranks agree without talking. Per epoch in progress it lists:

- whole blocks: every old rank's blocks in windows it had not started (and,
  for a rank that was behind, its whole share of the later epochs)
- loose rows, grouped by block: the unread rest of each old rank's current
  window, the rows in its shuffle buffer, and its held batch

in a canonical order (loose groups first, each list in the epoch's block
permutation order). New rank `r` takes every `dp_new`-th entry starting at
`r` and reads them as ordinary windows of `window_blocks` entries; a loose
group is fetched as its block and cut down to the listed rows. Epochs no old
rank had started use the normal deal at the new dp size. The shuffle buffer
starts empty and refills from the dealt rows.

A state saved while the dealt remainder is still being read carries it
(`deal`: block lists and row subsets for the affected epochs) and has
`version: 2`; it resumes bit-identically on the same mesh and can be dealt
again onto another one. Once the affected epochs are behind a rank its state
is `version: 1` again.

### Limits, and what fails loudly

`load_states` raises `ValueError` and restores nothing when:

- the states are not from a step boundary (plus the one held batch). The
  trainer only checkpoints at step boundaries. Mid-step, which rows of the
  step's plan are out depends on the mesh.
- any old rank's state is missing, or they are from different steps.
- the checkpoint predates this change (no `last` / `sizes`). Resume it on
  its own dp size, or use `resume_dataloader: false` as before.
- a source's blocks, `window_blocks`, `shuffle_buffer_rows`, tokenizer,
  `seq_len` or `global_batch_size` changed. `micro_batch_size` may change.
  Note that a source with fewer blocks than data ranks gets smaller blocks
  so each rank has one (`min_blocks`): such a tiny source has a different
  block layout at a different dp size and is refused. Set a `block_mb` small
  enough for the largest mesh you intend to use.

Other things to know:

- Right after the resume each new rank refetches the blocks its loose rows
  come from: across all ranks, at most `dp_old x (window_blocks +` blocks
  referenced by a shuffle buffer and a held batch`)` blocks, once.
- The deal balances entries, not rows, so the new ranks finish the
  interrupted epoch at somewhat different times, as ranks always do.
- `data.replay` is unaffected (it already resumes on any mesh), and
  `resume_dataloader: false` still means a fresh, reseeded pass.
- Older code refuses a `version: 2` state, and reads a `version: 1` state
  written by this code (it ignores the new keys).

### Trainer hookup

The loader side is complete and tested without the trainer. The trainer
currently asserts that the dp size is unchanged; it needs this change in
`Trainer._resume` (applied to a scratch copy, a dp=2 checkpoint resumed and
trained on dp=1 and dp=4 with `resume_dataloader: true`):

```python
# replaces the `assert replay or saved_dp == self.dp_size or not self.resume_dataloader`
remesh = not replay and self.resume_dataloader and saved_dp != self.dp_size
...
if self.resume_dataloader and replay:
    self.dataloader.load_state_dict(state["replay"])
elif remesh:
    # every old rank's loader state. their held batches are not restored:
    # load_states hands those rows out again
    self.dataloader.load_states([
        self.checkpointer._load(step, f"dataloader_dp{r}.pt", weights_only=False)
        for r in range(saved_dp)
    ], held=self.checkpointer.load_prefetcher(step, 0) is not None)
elif self.resume_dataloader:
    ...  # unchanged
```

### Cost while training

The only work added to the hot path is one list append per row (where the
row came from). Measured on local data, cpu only, on a shared box, before
(a18e5e7) and after, runs interleaved:

| measurement | before | after |
|---|---|---|
| trainer-thread cpu per micro batch (4 x 4096), local token shards; min of 7 x 4000 batches, 3 runs | 18.8-19.8 us | 18.7-19.5 us |
| the same with `shuffle_buffer_rows: 2048` | 33.1-33.7 us | 32.0-35.3 us |
| `tests/bench_dataloader.py`, token shards, rows/s (6 x 20 s) | 152k-189k, median 173k | 148k-183k, median 177k |
| the same with `shuffle_buffer_rows: 2048` | 77k-103k, median 89k | 90k-104k, median 101k |
| `tests/bench_dataloader.py`, ClimbMix jsonl tokenized on 8 threads, rows/s | 686-713, median 706 | 679-762, median 727 |

The spread within a column is the box's load (it is bimodal); no difference
between the columns stands out of it.

## Shared startup metadata

Code: `torchure/dataloader/manifest.py`. Test: `test_manifest_cache` in
`tests/data_sources.py` (a local server that mimics the hub's tree api and
counts requests).

Every rank used to list a hub repo and read every parquet footer at every
start. These are now cached on disk, keyed by an identity under which the
content cannot change:

| entry | key | saves per rank and start |
|---|---|---|
| hub file listing | resolve url with the revision's commit sha | 1 request per 1000 files |
| token-shard `index.json` on the hub | the same | 1 request |
| parquet footers (one entry per source) | hub: commit url + file list. local: path, size, `mtime_ns` of every file | 1 range read per file |

- A moving revision (`main`) is resolved to a commit sha before anything is
  opened (`sources.pin_location`, one request per rank, not cached), so
  when the branch moves the key moves with it and the old entry is simply
  never read again.
- A rewritten local file has a new size or mtime and misses.
- Plain `http(s)://` locations have no such identity and are never cached.
- Entries are written to a temp file and renamed under a per-key `flock`
  (the way `replay.py` builds its token cache): of N ranks starting at once,
  one fetches and the others wait and read. On a filesystem without working
  `flock` the worst case is duplicate fetches.

Measured in the test with 4 ranks starting together on a 3-file parquet
source: 8 listing + 12 footer requests without the cache, 2 + 3 with it, 0
on the next start.

`TORCHURE_METADATA_CACHE` sets the directory (default
`~/.cache/torchure/metadata`); `off` disables it. The loader also reads an
optional `data.metadata_cache` key, which `config.py` does not accept yet.
Entries are small (a listing, or the footers' bytes) and never expire;
delete the directory to clear them.

The hub's address now comes from `HF_ENDPOINT` when set (a mirror, or the
test server), as it already did for `huggingface_hub`.

## Compressed JSONL

`*.jsonl.zst` / `*.jsonl.gz` stay **one block per file**: a resume refetches
up to one file and a window holds whole files. Splitting them was
investigated and not built:

- The decompressor is the standard library's (`compression.zstd`, python
  3.14), which can decompress any single frame, so no dependency stands in
  the way. Frame boundaries can be found without decompressing, by walking
  frame and block headers; a 30-line pure-python scan takes 0.2 ms for a
  22 MB file (525 block headers).
- But the scan has to touch every block header, so over http it means
  downloading each file whole at startup, once per file (only the seekable
  format's trailing seek table avoids that, and nothing common writes it).
- The files in the wild are single-frame: `zstd` and the python bindings
  write one frame per file unless told otherwise, so there is nothing to
  split. A multi-frame file's frames also do not end on line boundaries
  unless its writer made them, so a block would have to decompress its
  neighbor's tail to find its first line.

So this only helps files you write yourself, and for those there are better
options:

1. **Re-shard** into more, smaller files, so a file is a reasonable block:
   `zstd -dc big.jsonl.zst | split -C 64M --filter='zstd -q > $FILE.jsonl.zst' - part_`
   gives ~64 MB (uncompressed) files that end on line boundaries.
2. **Store plain `.jsonl`** where disk allows: blocks are `block_mb` byte
   ranges with no index, a resume refetches one range.
3. **Tokenize once** with `uv run -m torchure.dataloader.tokenize_shards`:
   it reads any raw source (compressed jsonl included) and writes token
   shards (`index.json` + `.bin`), which are addressed by row, need no
   tokenizer at training time, and whose rows per block are known up front.

## Conversation sources in replay and token-budgeted eval

`data.replay` and `eval.tokens` used to reject sources with
`messages_field`. The reasons were specific to the cache, not to
conversations:

1. the cache is one flat token file and every token was a target
   (`labels is input_ids`); conversation rows supervise assistant turns only
2. documents were assumed to be strings: the holdout split hashes the text,
   and tokenizing called the plain tokenizer
3. `whole_conversations` packs padded best-fit rows per block, which a flat
   stream cut every `seq_len` tokens cannot represent

1 and 2 are now handled (`replay.py`, `chat.py`): a conversation source
caches a second file next to its tokens, one byte per token, 1 where the
token is supervised. `ReplayLoader` and the eval rows return
`labels = ignore_index` elsewhere, document shuffling moves the mask with
the tokens, and the holdout split hashes the record's canonical json. The
cache identity includes the chat format, template hash and pad token; text
caches keep their keys. 3 is refused with a clear error: use the streaming
loader for `whole_conversations`.

The token budget counts all tokens of the rendered conversations, not only
the supervised ones.

`config.py` still rejects both uses (`"data.replay requires one plain text
source"`, `"token-budget evaluation requires plain text"`); until those two
checks are relaxed to refuse only `image_field` (and `whole_conversations`),
the path is reachable through `build_dataloader` / `cached_eval` only, which
is how `test_chat_replay` in `tests/data_sources.py` exercises it.

## Train / eval overlap

```sh
uv run -m torchure.dataloader.overlap --eval <eval source> --train <train source> \
    [--train-fraction 0.05] [--threshold 0.8] [--examples 5] [--out report.json]
```

Code: `torchure/dataloader/overlap.py`. Test: `tests/data_overlap.py`.

Reads the raw text of both sources (any raw kind and location the loader
reads; not token shards), normalizes each document (NFKC, lowercase, runs of
non-alphanumerics to one space) and reports, per eval document:

- **exact**: its normalized text hashes like some training document's
- **near**: one training document contains at least `--threshold` of its
  shingles (windows of `--shingle-words` words, default 8). Containment, so
  an eval page quoted inside a longer training page counts.
- **covered**: the share of its shingles found anywhere in the scanned
  training text

Memory is bounded by the eval side: `--sketch` (default 128) smallest
shingle hashes per eval document, 12 bytes each; training documents are
streamed. `near` and `covered` are therefore estimates (about
1/sqrt(sketch) per document). `--train-fraction` scans a seeded sample of
the training blocks, `--max-train-docs` / `--max-eval-docs` stop early; a
sampled scan can only miss duplicates, so its counts are lower bounds and
the report says so (`"complete": false`).

It runs at about 3,000 training documents per second on one core (53k
ClimbMix documents, ~100 MB of jsonl, in 18 s). It has only been run on
synthetic files and local bench data, **not** on the reference config's
FineWeb-Edu eval against ClimbMix: that measurement is still to do.

## Offline tokenize and global shuffle

```sh
uv run -m torchure.dataloader.tokenize_shards --source <raw source> --tokenizer <name> \
    --eos-token "<|endoftext|>" --out data/corpus_shuffled --shuffle [--shuffle-seed 0] \
    [--shuffle-buckets N]
```

`tokenize_shards.py` writes documents in the source's block order, so a
token-shard copy keeps the source's topic drift and the loader's shuffle
stays local (windows, or the rolling buffer). For a corpus that fits on
disk, `--shuffle` writes the documents in a uniformly random order instead,
which removes window-boundary distribution shift at the source:

1. **Scatter.** Each tokenized document (tokens + eos) is appended to one
   of N temporary bucket files picked at random.
2. **Shuffle each bucket.** A bucket is loaded, its documents are permuted,
   and it is appended to the output shards; then it is deleted.

A random bucket per document followed by a uniform shuffle inside each
bucket is a uniform shuffle of the whole corpus, with sequential io only.
Costs: twice the token size on disk while it runs, and one bucket in memory
at a time (about 3x its size while it is permuted). The default bucket count
aims at 1 GB buckets from the source's size on disk; raise
`--shuffle-buckets` for compressed sources. `index.json` records
`"shuffled": {"seed", "buckets"}`. Without `--shuffle` the output is
byte-identical to before (checked on 7.5M ClimbMix tokens).

Tested in `test_tokenize_shuffle` (`tests/data_sources.py`): the same
documents, output position uncorrelated with source position, seeded. Run
once on real data: one 68 MB ClimbMix jsonl file, 15.7M tokens, 4 buckets,
6 s. Not done: a training comparison against the streaming loader, and no
config uses a shuffled source yet.

It does not change what happens across epochs (the loader still permutes
blocks per epoch), and it is not an option for corpora that do not fit on
disk (ClimbMix: an estimated 1.7 TB). Token shards know their rows per block
up front, which is the missing piece for a true global row counter (first
section): for a token-shard source the loader position could become a
single global row index. That is not built.
