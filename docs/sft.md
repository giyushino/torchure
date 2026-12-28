# Pretrained initialization and SFT

Starting a run from existing weights, fine-tuning on conversations, and
exporting the result. Moved here from the README; each statement was checked
against the code at `a18e5e7`.

**Status.** This path has been exercised end to end on CPU (HF
initialization of a tiny model, packed ChatML rows with document masking,
evaluation, checkpoint, export), and the pieces are covered by
`tests/data_sources.py`, `tests/hf_import.py` and `tests/trainer.py`. On GPUs,
Qwen3-0.6B-Base was tuned on Dolci for 400 steps under DDP and FSDP on
2x H100 ([SFT_H100.md](../notes/SFT_H100.md)). Conversations are rendered in
4 worker processes per rank by default (`data.workers`), because rendering on
threads stalls training. No exported model has a benchmark score. See
[gpu-status.md](gpu-status.md).

## `init_from`: weights only

`init_from` loads weights into a **new** experiment: fresh optimizer, fresh
schedule, fresh data stream (`torchure/train/trainer.py:562-611`).

```json
{"init_from": {"hf": "hf://Qwen/Qwen3-0.6B@revision"}}
```

or from a previous torchure run:

```json
{"init_from": {"checkpoint": "/path/to/previous/run", "step": 400}}
```

- Omit `step` to use that run's latest complete checkpoint.
- The path must be a different run directory from the one being written.
- Weights are loaded into the current mesh, whatever layout the source was
  saved with (the same resharding load as resume).
- `checkpoint` and `hf` are mutually exclusive; `step` requires `checkpoint`
  (`torchure/config.py:289-296`).
- **Resume wins.** `init_from` is applied only when there is nothing to
  resume. With `checkpointing.resume: "auto"` and an existing checkpoint in
  the run's own directory, the run resumes and `init_from` is ignored
  (`torchure/train/trainer.py:491-496`).

Hugging Face initialization:

- Supported for `qwen3_dense` only (`torchure/models/hf_import.py:236`,
  `torchure/config.py:297-300`).
- The model config must agree with the imported weights' `config.json`; a
  mismatch on any key both define is an error. For Qwen3-0.6B, set
  `ffn_dim: 3072` (the repo's from-scratch configs use 2816).
- No `transformers` install is needed.

Changing the scheduler class when *resuming* (not initializing) requires
`checkpointing.resume_scheduler: false`
(`torchure/train/trainer.py:504-508`).

## Loading pretrained weights outside training

The importer also runs standalone (`torchure/models/hf_import.py`):

```bash
uv run -m torchure.models.hf_import hf://Qwen/Qwen3-0.6B --load-only
```

- `hf://org/model[@revision]` downloads the safetensors shards into the
  usual Hugging Face cache and memory-maps them. If another tool already
  downloaded that revision, it is reused. Set `HF_HUB_OFFLINE=1` for a fully
  cached model to skip even the metadata requests. `HF_TOKEN` is sent if
  set.
- `--stream` (Python: `from_hf(repo, stream=True)`) reads only the needed
  tensor byte ranges and neither reads nor populates the weight cache. It
  is the fastest first load; use it for a one-off or an ephemeral machine,
  not for repeated loads.
- A local directory loads by memory map.
- An HTTPS prefix on a server that honours `Range` requests (for example
  `https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main`) streams the needed
  ranges without a disk cache. When generating from a URL, also pass the
  tokenizer id (`--tokenizer Qwen/Qwen3-0.6B`).
- Without `--load-only` it generates a continuation of `--prompt`.

## Conversation sources

A source with `"messages_field"` reads conversations from JSONL or Parquet
(`torchure/dataloader/chat.py`):

```json
{"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
```

```json
"data": {"source": {"path": "data/sft/train.jsonl", "messages_field": "messages"}}
```

What the loader does with each conversation
(`torchure/dataloader/chat.py:1-25`):

1. **Adapt** the record to OpenAI-style messages (`format`).
2. **Render** to text: built-in plain ChatML, or a Jinja chat template.
3. **Label**: every assistant turn is supervised from its body through its
   `<|im_end|>`. Headers, other roles' turns, the separating EOS and padding
   get `ignore_index`.
4. **Pack**: conversations, each followed by `data.eos_token`, are
   concatenated and cut into `seq_len` rows. A long conversation continues
   on the next row unless `whole_conversations` is set.

Requirements and limits:

- The tokenizer must contain `<|im_start|>` and `<|im_end|>`, and
  `data.pad_token` must be set (`torchure/dataloader/chat.py:186-190`).
- A conversation whose content contains those markers is invalid.
- A conversation needs at least one assistant message.
- The built-in formatter handles text system / user / assistant messages.
  Tool calls and tool results need a `chat_template`.
- `data.replay` and token-budgeted evaluation (`eval.tokens`) accept
  conversation sources, except with `whole_conversations` (see
  `docs/data.md`). Loader-tested only; no training run has used them.

Source options:

| key | default | effect |
|---|---|---|
| `chat_template` | unset: built-in plain ChatML | `"tokenizer"` renders with the Jinja template shipped in `data.tokenizer`'s repo (`chat_template.jinja`, else `tokenizer_config.json`); a path uses that `.jinja` file. Needs `uv sync --extra sft` (jinja2). A bad template or a missing jinja2 fails at startup. |
| `format` | `"openai"` | message schema of the dataset. `"openai"` is role / content with optional `tool_calls` and a `tool` role. `"dolci"` maps `allenai/Dolci-Instruct-SFT` (`functions`, `function_calls`, `environment`) onto it. |
| `whole_conversations` | `false` | never cut a conversation across rows: a block's conversations are best-fit into rows longest first, the remainder of a row is padding, and a conversation longer than `seq_len` is dropped. |
| `skip_invalid` | `false` | drop conversations that cannot be adapted or rendered, with one warning per reason, instead of raising. |

With a template, the rendered text is what `transformers`'
`apply_chat_template` produces (`tests/data_sources.py` compares the two),
every assistant turn including its tool calls is supervised, and HF export
writes the same template. Qwen3's template adds an empty `<think>` block to
the final assistant turn; it is supervised with the rest of that turn.

Because rows now contain ignored positions, the trainer normalizes the loss
by the true global count of supervised tokens, not by row length
(`torchure/train/trainer.py:654-669`).

## The two example configs

`configs/experiments/qwen3_sft.json` expects your own `data/sft/train.jsonl` and
`data/sft/validation.jsonl`. It initializes from a pinned Qwen3-0.6B
revision, sets `ffn_dim: 3072`, enables `doc_mask` (so packed conversations
do not attend to each other), and uses `resume: "auto"`.

`configs/experiments/qwen3_sft_dolci.json` streams Dolci from the Hub with
`format: "dolci"`, `chat_template: "tokenizer"`, `whole_conversations` and
`skip_invalid`. Its training `files` glob excludes files 00003 and 00013,
which are the evaluation source.

```bash
uv run -m torchure.train.train --config configs/experiments/qwen3_sft.json
```

## Export and downstream evaluation

Export a causal Qwen3 checkpoint as a portable Hugging Face directory:

```bash
uv sync --extra export
uv run --extra export -m torchure.inference.export --config configs/experiments/qwen3_sft.json \
    --step 1000 --format hf --out exported/qwen3_sft
```

- Causal `qwen3_dense` only (`torchure/inference/hf_export.py:19-20`).
- The destination must not exist.
- The output has `model.safetensors`, `config.json`, `tokenizer.json`,
  `tokenizer_config.json` (with the chat template the run trained with, or a
  plain ChatML one) and `generation_config.json`.
- `--format torch` (the default) writes one plain `state_dict` file and
  works for any model.

For downstream tasks, install the optional evaluator and run the adapter on
the exported directory:

```bash
uv sync --extra eval
uv run --extra eval -m torchure.inference.eval_tasks --model exported/qwen3_sft \
    --tasks hellaswag,piqa,arc_easy --out results.json
```

The adapter is a thin wrapper over `lm-eval` and is independent of the
training dependencies (`torchure/inference/eval_tasks.py`). `--out` must be
a new file. Its task suite is not run by CI. `--limit 4 --device cpu
--batch-size 1` runs a small integration check; limited results are not
benchmark scores.

See also [inference.md](inference.md) for the other inference entry points
and [data.md](data.md) for source formats in general.
