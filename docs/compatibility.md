# Checkpoint and loader-state compatibility

What a newer torchure promises to read from an older one, and where the
code that keeps the promise lives. File and line references are to commit
`a18e5e7`; the line numbers move, the function names next to them do not.

Each row below says whether a test covers it. "Not tested" means the code
path exists and nothing in `tests/` exercises it, so treat it as intended
behaviour, not as verified behaviour.

## Summary

| thing on disk | version field | current | older forms that still load |
|---|---|---|---|
| checkpoint step directory | none (recognised by layout) | `<step>/published/` | flat `<step>/` with `.done{r}of{n}` markers or a single `.complete` |
| model / optimizer shard index (`*_shards.json`) | none (recognised by keys) | `counts` / `splits` / `shapes` / `followers` | single-axis `num_shards` / `dims` / `sizes` |
| unsharded model / optimizer | none | `model.pt`, `optimizer.pt` | same files; this is also the original format |
| optimizer state | none | carries `param_names` | without `param_names` (same pipeline stage count only) |
| `trainer.pt` | none | `step`, `config`, `wandb_id`, `attempt`, `replay` | without `wandb_id`, `attempt`, `replay`; with `cpu_rng` / `cuda_rng` inline |
| streaming loader state (`dataloader_dp{r}.pt`) | `version` | 1 | 0 (no `version` key), with a warning |
| per-source stream identity (inside the loader state) | `replay.version` | 1 | absent, only when rolling shuffle is off |
| replay loader state (`trainer.pt["replay"]`) | none (an identity digest) | `identity`, `seed`, `cursor` | none: the digest must match |
| replay token cache (`~/.cache/torchure/replay/<key>.bin`) | `version` inside the cache key | 1 | none: a different key is a different cache file |
| token-shard source (`index.json`) | `version` | 1 | none: anything else is refused |
| run manifest (`manifest.json`) | `version` | 1 | written only, never read back by the trainer |

There is no single "checkpoint format version" number. Most formats are
recognised by what is in them, and only the loader state, the token-shard
index and the run manifest carry an explicit `version`.

## The promise

1. **A checkpoint that an older commit published completely still resumes.**
   That covers every older form in the table. Nothing is rewritten in
   place: an old checkpoint stays in its old form on disk, and new saves
   into the same run directory use the current form.
2. **Model and optimizer state loads onto any layout.** A checkpoint saved
   unsharded, under FSDP / HSDP, tensor parallel, expert parallel or any
   pipeline stage count loads onto any other of those. This is the normal
   load path, not a migration.
3. **Loader state is exact or refused.** A streaming or replay loader
   position either resumes the exact batch sequence or raises with the name
   of what changed. The one exception is a version 0 streaming state, which
   has nothing to check against and loads with a warning.
4. **An incomplete save is never read.** A step directory without all of
   its ranks' markers is invisible to `latest()` and to resume.
5. **A format that is not understood is an error, not a guess.** A loader
   state with `version` above 1, or a token-shard index with a version
   other than 1, is rejected by name.

What is not promised: forward compatibility (an older torchure reading a
newer checkpoint), and bit-identical continuation after changing the number
of data ranks with the streaming loader (see "Loader state" below).

## Checkpoint directory

Current layout, written by `Checkpointer.begin` / `commit`
(`torchure/checkpoint/checkpointer.py:203-285`):

    checkpoints/<run>/<step>/published/
        model.pt | model_shard{k}.pt + model_shards.json
        optimizer.pt | optimizer_shard{k}.pt + optimizer_shards.json
        pp{stage}_model*.pt, pp{stage}_optimizer*.pt     pipeline parallel only
        scheduler.pt, trainer.pt
        rng_dp{r}.pt, dataloader_dp{r}.pt, prefetcher_dp{r}.pt
        .done{rank}of{world}

This layout dates from `24e6934` (2026-12-04). Ranks write into `<step>/.attempt-<uuid>/` and the directory is renamed to
`published` once every rank's `.done` marker is there
(`checkpointer.py:268-285`). Readers look only at `published`, or at a
complete older directory (`_step_dir`, `checkpointer.py:193-201`).

Older forms that still load:

| form | recognised by | code | test |
|---|---|---|---|
| flat `<step>/` with one `.done{r}of{n}` marker per rank | every rank of some world size has a marker | `_legacy_complete`, `checkpointer.py:570-582` | `tests/checkpointer.py:459-467` |
| flat `<step>/` with a single `.complete` marker | the file exists | `checkpointer.py:575-576` | `tests/checkpointer.py:312-315` (seen by `latest()`) |
| a torn flat save next to a later successful attempt | `published` wins; the torn files are ignored | `_step_dir`, `checkpointer.py:193-201` | `tests/checkpointer.py:385-457` |

## Model and optimizer files

Unsharded state is a plain `torch.save`d `state_dict` in `model.pt` /
`optimizer.pt`. This was the first format and is still what a single-GPU or
DDP run writes; `tests/sharded_checkpoint.py` loads it onto sharded layouts
and back (`tests/sharded_checkpoint.py:22-23`).

Sharded state is one file per grid cell plus a JSON index
(`_save_shard`, `checkpointer.py:305-317`). The index has had two forms:

| form | keys | code | test |
|---|---|---|---|
| current (since `0adbf01`, 2026-11-10), any number of shard axes | `counts`, `splits`, `shapes`, `followers` (optimizer only) | written at `checkpointer.py:313-317`, read by `_load_shards`, `checkpointer.py:319-344` | `tests/sharded_checkpoint.py`, `tests/checkpointer.py`, `tests/expert_parallel.py` |
| older (2026-11-09 to 11-10), one shard axis | `num_shards`, `dims`, optional `sizes` | converted on load by `_legacy_meta`, `checkpointer.py:89-109`; without `sizes` the shards are taken as unpadded (`checkpointer.py:103-104`) | **not tested**: no test writes this form |

An index is absent when the state was saved unsharded, and that is read as
"one file, nothing cut" (`checkpointer.py:325-328`).

Optimizer state is keyed by parameter position. Since the pipeline parallel
work it also records each parameter's names (`save_optimizer`,
`checkpointer.py:359-383`), which is what lets it load onto a different
pipeline stage count or a changed registration order:

| saved | loads onto | code |
|---|---|---|
| with `param_names` | any layout, any stage count | `load_optimizer`, `checkpointer.py:503-554` |
| without `param_names` | any shard layout, but only the pipeline stage count it was saved with; a different one fails with a message saying so | `checkpointer.py:516-519`, `535-538` |

All of these files are read with `weights_only=True`
(`checkpointer.py:296-303`). The one exception is the streaming loader
state, which is read with `weights_only=False` (`checkpointer.py:559-563`):
only resume from checkpoint directories you trust.

## Trainer state

`trainer.pt` is a dict written by `Trainer.checkpoint`
(`torchure/train/trainer.py:414-427`). Resume reads older ones as follows
(`Trainer._resume`, `trainer.py:491-560`):

| older checkpoint lacks | what resume does | code |
|---|---|---|
| `wandb_id` | starts a new W&B run | `trainer.py:558-559` |
| `attempt` | records no parent attempt in the new run manifest | `trainer.py:499-501` |
| `rng_dp{r}.pt` files (rng was inline in `trainer.pt` as `cpu_rng` / `cuda_rng`, rank 0's only) | every rank takes rank 0's stream | `trainer.py:549-557` |
| `prefetcher_dp{r}.pt` | resumes one batch ahead (the batch that was prefetched is skipped) | `trainer.py:536-539` |
| `replay` | treated as a streaming-loader checkpoint | `trainer.py:517-519` |

`trainer.pt` holds the full config of the run that saved it. Resume reads
two things from it: the scheduler type, which must match unless
`checkpointing.resume_scheduler` is false (`trainer.py:502-508`), and the
mesh, to count data ranks (`trainer.py:512-524`).

None of the rows above has a test that builds the older file by hand.

## Loader state

### Streaming / mixture loader

One file per data rank, `dataloader_dp{r}.pt`, holding
`MixtureLoader.state_dict()` (`torchure/dataloader/mixture.py:587-600`).

| `version` | written by | loads? | code | test |
|---|---|---|---|---|
| 1 (current) | commits from `5424068` (2026-12-16) on | yes, after checks | `mixture.py:602-640` | `tests/mixture_loader.py` |
| 0 (no `version` key) | earlier commits | yes, with a warning: nothing recorded to check against, so the same data is your responsibility | `mixture.py:603`, `612-617` | `tests/mixture_loader.py:283-293` |
| anything else | - | `ValueError: unsupported loader state version` | `mixture.py:603-604` | not tested |

Checks made on a version 1 state, each a refusal that names what changed:

- global batch, micro batch and sequence length match (`mixture.py:605-608`;
  also applied to version 0);
- the tokenizer's contents hash matches (`mixture.py:609-611`);
- every source carries a `replay` identity (`mixture.py:618-624`), and it
  equals this run's: identity `version` 1, `window_blocks`, the source
  fingerprint and, with rolling shuffle, `shuffle_buffer_rows`
  (`_identity` and `validate_state`, `mixture.py:296-328`). The fingerprint
  covers location, file list and sizes, block boundaries, sequence length
  and formatter settings, plus size and mtime for local files
  (`torchure/dataloader/sources.py:239-281`); it is a metadata fingerprint,
  not a checksum of the data, so touching a local file changes it.

A stream state without `replay` (version 0) is accepted only when rolling
shuffle is off (`mixture.py:313-316`); with rolling shuffle on it is
refused, because the buffer cannot be rebuilt without it.

Changes that are allowed across a resume: the mix weights or schedule (a
note is printed and the new schedule applies from that step,
`mixture.py:625-629`), adding a source (it starts fresh) and removing one
(`mixture.py:634-640`).

The files are per data rank. On a different number of data ranks the
streaming loader redistributes the unconsumed rows (`dataloader/remesh.py`,
`docs/data.md`); checkpoints written before that existed are refused unless
`checkpointing.resume_dataloader` is false, which reseeds the shuffle and
can repeat data. Other axes may change freely.

### Replay loader

Replay state is global, not per rank, and lives in `trainer.pt["replay"]`:
`identity`, `seed`, `cursor` (`torchure/dataloader/replay.py:338-347`). It
has no version number. `identity` is a digest of the token cache manifest
(which includes the tokenizer hash), sequence length, global batch, shuffle
seed and whether documents are shuffled (`replay.py:277-285`), and a
mismatch is refused
(`replay.py:342-344`). Because the position is a global cursor it resumes
exactly on a different number of data ranks.

Switching a run between replay and streaming needs
`checkpointing.resume_dataloader: false` (`trainer.py:517-519`).

The replay token cache is keyed by a digest that includes `"version": 1`
(`replay.py:148-151`, `175`). A future format change would bump it, which
makes old cache files unused, not misread; they can be deleted by hand.

An eval source with no token budget (the older `eval.batches` form: a
fixed number of streamed micro batches per rank) still works: `cached_eval`
returns `None` for it and the trainer falls back to the streamed batches
(`replay.py:230-243`, `trainer.py:273-275`).

## Other versioned files

- **Token-shard sources** (`index.json` written by
  `torchure tokenize`): `"format": "torchure-tokens", "version": 1`. Any
  other version is refused (`torchure/dataloader/shards.py:271-272`).
- **Run manifest** (`manifest.json` in each attempt directory):
  `"version": 1` (`torchure/train/record.py:64-65`). It records the Python,
  torch and package versions the run used, which is where to look when a
  checkpoint does not load.

## Across Python and torch versions

Checkpoint files are `torch.save` archives and loader state is plain Python
containers and numpy bit-generator state. Nothing in them depends on the
Python minor version. Loading them across the torch versions in
`docs/install.md` has not been tested: every test saves and loads with the
same torch.

## Rules for changing a format

- Bump the `version` (or add one) in the same change, and keep the previous
  version loading, or say in `CHANGELOG.md` that it does not.
- Add a test that loads a state in the previous form, the way
  `tests/mixture_loader.py:283-293` does for loader version 0.
- Refuse what you cannot verify, with the name of the config key that
  overrides the refusal.
