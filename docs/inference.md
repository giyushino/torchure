# Inference: generation, HF import and export

What is here is for evaluating a checkpoint, not for serving it: one process,
unsharded weights, no request queue.

| module | what it does |
| --- | --- |
| `torchure/inference/chat.py` | repl and batch generation: text continuation or chat template |
| `torchure/inference/kv_cache.py` | incremental decoding for causal Qwen3 / Llama 3 |
| `torchure/models/hf_import.py` | load a Hugging Face repo into a torchure model (Qwen3, Llama) |
| `torchure/inference/hf_export.py` | write a checkpoint as a `transformers` model directory |
| `torchure/inference/export.py` | the export cli (`--format torch` or `hf`) |

## Generation

```bash
# text continuation, interactive (a base LM has no chat template)
uv run -m torchure.inference.chat --config configs/examples/qwen3_dense_climbmix_ddp.json --step 42000

# an SFT checkpoint: chat mode is picked from the config
uv run --extra sft -m torchure.inference.chat --config configs/experiments/qwen3_sft.json --step 1000 \
    --kv-cache --top-p 0.9 --system "You are terse."

# a file of prompts, in batches, greedy, results as json lines
uv run -m torchure.inference.chat --config configs/experiments/qwen3_sft.json --step 1000 \
    --prompts prompts.jsonl --batch-size 16 --temperature 0 --out replies.jsonl
```

| flag | default | meaning |
| --- | --- | --- |
| `--max-new-tokens` | 100 | budget per prompt |
| `--temperature` | 0.8 | 0 is greedy (argmax) |
| `--top-k` | 50 | keep the k most likely tokens; 0 turns it off |
| `--top-p` | 1.0 | nucleus: the smallest set of most likely tokens whose probability reaches p; 1 turns it off |
| `--stop STRING` | | stop once the completion contains this text; the text and what follows are cut. repeatable |
| `--stop-token TOKEN` | | stop after this token (its string, or an integer id). repeatable |
| `--kv-cache` | off | incremental decoding (causal Qwen3 / Llama 3 only) |
| `--chat` / `--no-chat` | auto | chat mode; on by default when `data.source` is a conversation source |
| `--chat-template` | the source's | a `.jinja` path or `tokenizer`, overriding the source's `chat_template` |
| `--system TEXT` | | chat mode: a system message before every conversation |
| `--prompts FILE` | | no repl: generate for every line of the file |
| `--batch-size` | 8 | prompts per batch with `--prompts` |
| `--out FILE` | | with `--prompts`: `{"prompt", "completion"}` json lines, in input order |
| `--seed` | | sampling seed |

The order is temperature, then top-k, then top-p, as in `transformers`
(tests/inference.py checks the kept sets against its logits warpers).
`data.eos_token` always stops generation.

### Chat mode

An SFT run renders each conversation to text before tokenizing it
(`torchure/dataloader/chat.py`): the built-in ChatML, or the jinja template
named by the source's `chat_template`. Chat mode uses the same renderer and
the same template, adds the header of the assistant turn
(`<|im_start|>assistant\n`), encodes without added special tokens as the
loader does, and stops at `<|im_end|>` (or eos). So the prompt is token for
token a prefix of what the model was trained on; tests/inference.py checks
that against the loader's own rendering for both ChatML and the Qwen3 template.

- The repl keeps the conversation: each line is a user message, each reply is
  appended as an assistant message. `/reset` starts over.
- `--prompts` lines are a json list of messages, `{"messages": [...]}`, or any
  other text as a single user message.
- A config whose data is a `mix` script does not say which template it used:
  pass `--chat` and, if the source set one, `--chat-template`.
- Jinja templates need the `sft` extra. Tool calls are not parsed out of
  replies; a template that needs `tools` can be called through
  `ChatFormat.render(messages, tools)`.
- The reply is the raw text of the turn. The Qwen3 template renders a final
  assistant turn as `<think>\n\n</think>\n\n` followed by the content, so a
  model trained with it produces that block and it is returned as generated.
  In the repl it goes back into the history, where the template drops it from
  earlier turns as it did in training.
- `doc_mask` runs see one conversation per document, which is what inference
  gives them. A run trained without `doc_mask` on packed rows also saw earlier
  conversations to the left; inference starts from an empty context.

From python:

```python
from torchure.inference.chat import ChatFormat, generate, generate_ids, reply
from torchure.inference.common import load_config, load_model_and_tokenizer

config = load_config("configs/experiments/qwen3_sft.json")
model, tokenizer = load_model_and_tokenizer(config, 1000, "cuda")
chat = ChatFormat.from_config(config, tokenizer)
reply(model, chat, [{"role": "user", "content": "hi"}], 200, kv_cache=True)      # one str
reply(model, chat, [conversation_a, conversation_b], 200, temperature=0.7, top_p=0.9)  # a list

generate(model, tokenizer, ["Once upon", "The capital of France is"], 50, 0.0, 0,
         stop_strings=["\n\n"])       # text continuation: prompt + completion per prompt
generate_ids(model, [[1, 2, 3], [4]], 50, stop_ids=[eos_id])   # token ids in, new ids out
```

### Batching

`generate_ids` runs several prompts as one batch. Prompts of different lengths
are padded and masked, and positions count real tokens only
(`models/layers.positions`), so each row computes what it would alone:

- without the cache: right padding through the model's own `attention_mask`
  path, each row's logits read at its last real token; a finished row leaves
  the batch. Works for every language model here that takes `attention_mask`
  (tested: qwen3, llama3, olmo3, looped qwen3).
- with `--kv-cache`: left padding, so every row appends at the same slot;
  the cache masks the pad keys and numbers positions per row. Finished rows
  stay in the batch and their output is ignored.

Greedy batched output is exactly the per-prompt greedy output: the tokens are
identical in fp32 on cpu (tests/inference.py: ragged prompts of length 1 to
12, 20 new tokens, rows stopping at different steps, with and without the
cache). The logits are not bit-identical: padded and unpadded logits differ by
about 1e-6 (measured max 1.4e-6), from the different batch shape in the
matmuls, so an argmax can in principle flip on a near-exact tie. Under bf16
autocast on a gpu the differences are larger (not measured here); for strict
reproducibility there, use `--batch-size 1`.

Sampling draws once per row from one generator, so a sampled batch is
reproducible for a seed but is not the same draw as the prompts run one by one.

There is no context-length check: prompt plus `--max-new-tokens` beyond what
the model was trained on (`data.seq_len`) runs, at whatever quality rope
extrapolation gives.

## Loading Hugging Face weights

`torchure/models/hf_import.py` reads safetensors repos without `transformers`.
The model is picked by `config.json`'s `model_type`:

| `model_type` | torchure model | notes |
| --- | --- | --- |
| `qwen3` | `qwen3_dense` | rope base 1e6, tied head (what `models/qwen3` hardcodes) |
| `llama` | `llama3` | rope base, norm eps, mlp width and the tie are read from the config: Llama 3.2 1B / 3B (tied head), 3 / 3.1 8B (separate `lm_head.weight`); plain RoPE or 3.1's scaled one (`rope_type: llama3`) |

Llama mapping: `rope_theta -> rope_base`, `rope_scaling -> rope_scaling`, `rms_norm_eps -> norm_eps`,
`intermediate_size -> ffn_dim`, `tie_word_embeddings -> tie_embeddings`,
`self_attn -> attn`, `mlp -> ffn`, `input_layernorm -> norm1`,
`post_attention_layernorm -> norm2`. Refused: an activation other than silu,
attention or mlp biases, a `head_dim` that is not `hidden_size / heads`, a
rope type other than `default` and `llama3` (UnsupportedModel, raised from
`config.json` before any weights are read).

```bash
# load and continue a prompt (greedy)
uv run -m torchure.models.hf_import hf://Qwen/Qwen3-0.6B --prompt "The capital of France is"
uv run -m torchure.models.hf_import hf://meta-llama/Llama-3.2-1B --prompt "The capital of France is"
# time the load only; --stream reads byte ranges without filling the hub cache
uv run -m torchure.models.hf_import hf://meta-llama/Llama-3.2-1B --load-only --stream
```

The Llama repos are gated: accept the license on the Hub and set `HF_TOKEN`.
A local directory or an https prefix works in place of `hf://`.

To fine-tune from it, set `init_from.hf` in a config whose `model.name` is
`llama3` (or `qwen3_dense`). The trainer checks the repo's config against
`model.config` (a different `tie_embeddings`, `rope_base`, `norm_eps` or shape
is an error) and loads each rank's shard under fsdp / tp / pp:

```json
{
  "base": "llama3_1b_climbmix.json",
  "init_from": {"hf": "hf://meta-llama/Llama-3.2-1B"},
  "model": {"config": {"vocab_size": 128256}},
  "data": {"tokenizer": "meta-llama/Llama-3.2-1B",
           "eos_token": "<|end_of_text|>", "pad_token": "<|finetune_right_pad_id|>"}
}
```

(`configs/examples/llama3_1b_climbmix.json` has the 3.2 1B shape but the Qwen
tokenizer's vocabulary; the real weights need Llama's 128256.)

### Checking an import

`tests/hf_import.py` compares fp32 logits with `transformers` on the same ids
(with and without padding), every tensor bit for bit, sharded and
pipeline-stage initialization, the export round trip and kv-cached decoding.
CI runs it on locally built random models (`--repo none`). Against real weights:

```bash
uv run --extra hf tests/hf_import.py --repo hf://Qwen/Qwen3-0.6B
HF_TOKEN=... uv run --extra hf tests/hf_import.py --repo hf://meta-llama/Llama-3.2-1B
HF_TOKEN=... uv run --extra hf tests/hf_import.py --repo hf://meta-llama/Llama-3.2-1B --stream
```

## Exporting to Hugging Face

```bash
uv run --extra export -m torchure.inference.export \
    --config configs/examples/llama3_1b_climbmix.json --step 10000 --format hf --out exports/llama3_1b
```

Causal `qwen3_dense` exports as `Qwen3ForCausalLM`, `llama3` as
`LlamaForCausalLM` (tied or untied, with the model's rope base). The
directory has `model.safetensors`, `config.json`, the tokenizer and a chat
template (the source's own when it set one, ChatML otherwise), and loads with
`AutoModelForCausalLM.from_pretrained`. The Llama export writes
`bos_token_id: null` (LlamaConfig's own default, 1, is Llama 2's): set it in
`config.json` if your tokenizer has a bos token.
