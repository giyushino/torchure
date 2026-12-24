# Adding a model

The contract a model has to meet so that the trainer, the parallelism
engines, the objectives and the checkpointer can use it, with Qwen3
(`torchure/models/qwen3/qwen3.py`) and Llama 3
(`torchure/models/llama3/llama3.py`) as the worked examples. References are
`path:line` at `a18e5e7`.

Read [architecture.md](architecture.md) first for what the engines do with
the plans described here.

## The short version

For a dense RoPE decoder (pre- or post-norm, GQA attention, SwiGLU MLP):

1. Write `torchure/models/<name>/<name>.py` with an attention module, a block
   module and a model class that subclasses `DenseDecoder`.
2. Give the block a `tp_layout()` and the model `init_weights()` and
   `cp_plan()`. `DenseDecoder` supplies `forward`, `tp_plan` and `pp_plan`.
3. Register the class in `MODEL_REGISTRY` (`torchure/models/builder.py:12`).
4. Add a config and extend `tests/models.py`.

Llama 3 is 181 lines and does exactly this. Anything that is not a plain
dense decoder subclasses `LanguageModel` directly and writes its own
`forward` and plans (Kimi K3.1, Inkling2).

## The base class: `LanguageModel`

`torchure/models/layers.py:22-81`. It lists what a model must provide and
holds the optional features as class attributes.

**Required attributes**

| attribute | who reads it |
|---|---|
| `blocks` (`nn.ModuleList`) | FSDP's units and per-block `torch.compile` (`torchure/train/parallelize.py:133`, `torchure/train/parallelize.py:258`); pipeline parallel cuts it |
| `norm` | compiled separately (`torchure/train/parallelize.py:263`); replaced by an Identity on non-final pipeline stages |
| `lm_head` (`nn.Linear`) | the fused loss reads `lm_head.weight` directly (`torchure/objectives/autoregressive.py:92`) |
| `emb_dim` | `DenseDecoder.pp_plan`'s `hidden_dim`; `tests/models.py` checks the hidden-state shape against it |

**Methods that raise `NotImplementedError` in the base class**

| method | base behaviour | called when |
|---|---|---|
| `init_weights()` | raises (`torchure/models/layers.py:63`) | always |
| `tp_plan(tp_size, vocab_parallel=True)` | raises "doesn't support tensor parallel" (`torchure/models/layers.py:66`) | `mesh.tp > 1` |
| `cp_plan()` | raises "doesn't support context parallel" (`torchure/models/layers.py:69`) | `mesh.cp > 1` |
| `pp_plan()` | raises "doesn't support pipeline parallel" (`torchure/models/layers.py:72`) | `mesh.pp > 1` |

**Methods with a working default**

| method | default |
|---|---|
| `ep_plan()` | `[]`: no expert banks (`torchure/models/layers.py:75`). The trainer asserts it is non-empty when `mesh.ep > 1`. |
| `balance_step(reduce=None)` | `{}`: called once per optimizer step for MoE router-bias balancing (`torchure/models/layers.py:79`) |
| `sequence_parallel(tp_config)` (classmethod) | `"sp" in parallel_axes and tp_config["sequence_parallel"]` (`torchure/models/layers.py:46`) |

**Class attributes**

| attribute | default | meaning |
|---|---|---|
| `parallel_axes` | `frozenset()` | the mesh axes this model supports, from `{"tp", "sp", "cp", "pp", "ep"}`. `config.validate` checks it before any weights exist (`torchure/config.py:416-419`). `"sp"` is not a mesh axis: it says the model has TP regions for sequence parallel to shard between. |
| `supports_doc_mask` | `False` | required for `"doc_mask": true` |
| `doc_mask_eos` | `None` | the trainer sets it to the EOS id when document masking is on and CP is off |
| `activation_checkpointing` | `False` | the trainer sets it from the config (`torchure/train/trainer.py:90`) |
| `image_size`, `num_image_tokens` | `None` | a VLM's image spec, handed to the loader |
| `logit_softcap` | `None` | passed to the fused loss |

`parallel_axes` and the plan methods must agree. The validator trusts
`parallel_axes`; a subclass that inherits plans it cannot honour has to
override both. `Qwen3VL` sets `parallel_axes = frozenset(("pp",))` and makes
`tp_plan` / `cp_plan` raise; `Qwen3DiT` sets it empty.

## The forward signature

The trainer and objectives call a model three ways:

```python
logits = model(ids)                                   # non-fused loss, inference
hidden = model(ids, return_final_hidden=True)         # fused loss: the final norm's output
hidden = model(ids, return_final_hidden=True,         # pipeline stages after the first
               inputs_embeds=previous_stage_output)
```

plus any extra batch keys as keyword arguments (a VLM's `pixel_values`):
everything in the batch except `input_ids`, `labels` and `source` is passed
through (`torchure/objectives/autoregressive.py:12-14`).

`DenseDecoder.forward` (`torchure/models/dense.py:90-125`) is the reference:

```python
def forward(self, x, attention_mask=None, return_hidden_states=False,
            return_final_hidden=False, inputs_embeds=None):
```

- `x` is token ids `(B, S)`. It always sets the positions, even when
  `inputs_embeds` replaces the embedding lookup.
- `attention_mask` is a padding mask (True = attend). With
  `doc_mask_eos` set and no mask given, the model builds the document mask
  itself.
- The embedding output goes through `to_compute_dtype`
  (`torchure/models/layers.py:84`) so DDP (fp32 weights) and FSDP (bf16
  gathered weights) run the residual stream in the same dtype.
- Each block is called as `block(x, cos, sin, attention_mask)` through
  `run_block`, which applies activation checkpointing and skips it for an
  Identity block.
- `return_final_hidden` returns `self.norm(x)` and never touches `lm_head`.
  On a pipeline stage whose `norm` is an Identity, that is the stage's
  output.

`tests/models.py:79-113` (`check_trainer_contract`) additionally requires
`return_hidden_states=True` to return `(logits, states)` with
`len(states) == len(model.blocks) + 1`, a finite forward under a padding
mask, a gradient for every parameter, and a finite backward with
`activation_checkpointing = True`.

## `init_weights`

Two rules, both from how the sharded build works
(`torchure/train/parallelize.py:266-289`):

1. **It sets all state, buffers included.** On the sharded path the model is
   built on the `meta` device and materialized with *uninitialized* storage;
   `init_weights` is the only thing that gives it values. Qwen3 starts with
   `self.rope.init_buffers()` for that reason
   (`torchure/models/qwen3/qwen3.py:199`).
2. **Every init is elementwise.** Under FSDP, TP and EP the tensors
   `init_weights` sees are this rank's shards, with shard shapes.
   `normal_`, `zeros_`, `ones_` and in-place scaling are fine; anything
   derived from a weight's shape (fan-in scaling, orthogonal init) is not.

Each rank seeds itself per `(pp, dp_shard, tp, ep)` cell before calling it,
and the engines' `finish_init` then copy whatever must be identical across
ranks from one of them.

Under pipeline parallel a stage only has some blocks. Iterate
`self.transformer_blocks()` (`torchure/models/dense.py:70`), not
`self.blocks`, when touching block internals: it skips the Identity
placeholders. Both examples do this for the residual scaling
(`torchure/models/qwen3/qwen3.py:210-213`,
`torchure/models/llama3/llama3.py:162-165`).

`tests/models.py:116-125` (`check_meta_init`) builds on meta, materializes,
runs `init_weights` and asserts every parameter and buffer is finite.

## The three plans

### `tp_plan(tp_size, vocab_parallel=True)`

Returns a dict of module lists with the keys `column`, `row`, `regions`,
`shared`, `embeddings`, `heads`, `vocab`, `seq_local` (meanings in
[architecture.md](architecture.md#tensor-parallel-and-sequence-parallel-parallelismtensor_parallelpy)
and `torchure/parallelism/tensor_parallel.py:196-213`). The dict is passed
as keyword arguments to `TP`, so the keys are fixed.

`DenseDecoder.tp_plan` (`torchure/models/dense.py:25-59`) builds it from each
block's `tp_layout()`, which returns a `BlockLayout`
(`torchure/models/dense.py:12-18`):

```python
BlockLayout(attention, ffn, seq_local=(...), shared=())
```

It expects `attention` to have `q_proj`, `k_proj`, `v_proj`, `o_proj` and
`num_kv_heads`, and `ffn` to have `gate_proj`, `up_proj`, `down_proj`. The
two regions per block are the attention module and the MLP.

The difference between the examples is one argument:

```python
# qwen3: q_norm / k_norm are one weight applied per head -> `shared`
BlockLayout(self.gqa, self.ffn, seq_local=(self.norm1, self.norm2),
            shared=(self.gqa.q_norm, self.gqa.k_norm))      # qwen3.py:149-153

# llama3: no qk-norm -> nothing shared
BlockLayout(self.attn, self.ffn, seq_local=(self.norm1, self.norm2))   # llama3.py:120-123
```

What your attention module must do for TP to work:

- **Read head counts off the tensor, not `self.num_heads`.** Under TP each
  rank holds a slice of the heads. Both examples reshape with
  `width // self.head_dim` (`torchure/models/qwen3/qwen3.py:65-68`).
- **Keep features separate inside a region.** Between the column linears
  and the row linear, nothing may mix features across the split.
- `tp` must divide `num_kv_heads` (asserted in `DenseDecoder.tp_plan`).
- A row-parallel linear cannot have a bias.

A model with no shardable regions can still return a vocab-only plan
(empty `column` / `row` / `regions`), as Kimi does
(`torchure/models/kimi_k31/kimi_k31.py:655-669`). Leave `"sp"` out of
`parallel_axes` in that case.

### `cp_plan()`

Returns `{"attention": [...], "positions": [...], "causal": bool}` and
optionally `"windows": [...]` (one sliding window or None per attention
module). Both examples are a few lines
(`torchure/models/qwen3/qwen3.py:215-221`,
`torchure/models/llama3/llama3.py:167-173`).

What CP needs from the modules it is handed:

- Each attention module has a method
  `scaled_self_attention(Q, K, V, attention_mask)` taking
  `(B, heads, S, head_dim)` tensors with RoPE already applied. CP replaces
  that method with ring attention, so the module's `forward` must call it
  as `self.scaled_self_attention(...)` and do the projections, norms and
  rotary outside it. Both examples split `forward` into `project_qkv`,
  `scaled_self_attention` and `o_proj(combine_heads(...))` for this reason.
- Each positions module is called as `module(position_ids, cacheable=...)`.
  CP's hook asserts `cacheable` is True, i.e. the model handed it plain
  `arange` positions (`torchure/parallelism/context_parallel.py:280-293`).
  `RotaryEmbedding` (`torchure/models/layers.py:110`) already has this
  interface.

OLMo 3 is the example with `windows`
(`torchure/models/olmo3/olmo3.py:277-285`).

### `pp_plan()`

Returns `{"blocks": ModuleList, "first": [attr names], "last": [attr names],
"hidden_dim": int}` and optionally `"costs"`. `DenseDecoder.pp_plan`
(`torchure/models/dense.py:61-68`) returns `token_emb` as `first` and
`norm`, `lm_head` as `last`.

What PP needs from the model:

- `forward` accepts `inputs_embeds` and `return_final_hidden`, and works
  when any block, `norm`, `lm_head` or `token_emb` has been replaced by an
  Identity that returns its first argument.
- The stage boundary carries **one tensor**. Kimi refuses PP because its
  blocks read every earlier block group's output
  (`torchure/models/kimi_k31/kimi_k31.py:678-683`).
- A tied embedding / head is handled by PP (it keeps the weight on both end
  stages); the model does nothing special.
- If blocks are not equally expensive, return `costs`. `LoopedQwen3` does,
  because its core is one entry of `blocks` that runs several times
  (`torchure/models/looped/looped.py:92-101`).

### `decode_plan()`

What the model must remember between tokens to be sampled without rerunning
its prefix: one dict of named specs (`KVSpec`, `ConvSpec`, `RecurrentSpec`) per
layer *visit*, so a looped layer has several. `forward(..., state=None)` hands
each visit's state to its block, whose attention goes through
`state.attend(...)`, and takes positions from `state.position_ids`.
`torchure/models/decode_state.py` is the protocol, and its first docstring the
rules. A `DenseDecoder` only needs `kv_spec()` on its attention and `state`
passed through. Without a plan a model trains normally and raises
`NotImplementedError` when asked to decode.

Test it with `check()` from `tests/decode_state.py`: whatever way the prompt is
cut up, decoding must equal the full forward.

## Expert parallel (MoE models only)

`ep_plan()` returns the model's `ExpertBank` modules
(`torchure/models/moe.py:76`); `balance_step(reduce)` does the router-bias
update. See `KimiK31.ep_plan` and `KimiK31.balance_step`
(`torchure/models/kimi_k31/kimi_k31.py:688-697`).

## State dict names are a compatibility surface

Attribute names inside the shared modules are part of every checkpoint
(`ffn.gate_proj.weight`, ...), so renaming one breaks existing checkpoints
(`torchure/models/layers.py:5-6`). Two related rules:

- Register a module once. `LoopedQwen3` exposes its core through an index
  into `blocks` rather than a second attribute, which would put every core
  weight in the state dict twice
  (`torchure/models/looped/looped.py:73-81`).
- Tie weights by assigning the `Parameter`
  (`self.lm_head.weight = self.token_emb.weight`). FSDP, TP, PP and
  `materialize` all preserve the tie.

## Registry and config

Add the class to `MODEL_REGISTRY` in `torchure/models/builder.py:12-21`. The
key is the config's `model.name`; `model.config` is passed to the
constructor as keyword arguments.

`load_config` checks `model.config` against the constructor's signature
(`torchure/config.py:198-228`): an unknown key is an error naming the
closest option, and a constructor argument without a default must be
present. So the constructor signature is the config schema. Qwen3 has no
defaults for its shape arguments; Llama 3 defaults to the 8B shape.

`validate` reads two optional keys from `model.config` by name: `causal`
(for `doc_mask` and the CP layout) and `num_layers` (pp needs at least that
many), plus `num_experts` for ep (`torchure/config.py:420-467`).

Changing `model.name` in a config that has a `base` replaces the whole
model block instead of merging it (`torchure/config.py:147-154`).

## Tests to extend

`tests/models.py` is the model-contract test and is in CI. For a new model:

1. Add a small config dict and a `test_<name>()` that calls
   `check_trainer_contract` and `check_meta_init`
   (`tests/models.py:178-181` for Llama 3).
2. Assert what makes the model not a copy of another one. Llama 3 asserts no
   qk-norm parameters, the untied head, the plan shapes
   (`plan["shared"] == []`, two regions and five column linears per block),
   and causality: changing tokens after position t must not change outputs
   at or before t (`tests/models.py:183-211`).
3. Add it to `test_registry_and_counts` with a parameter-count check at its
   default shape, built on `meta` (`tests/models.py:554-577`).

The engine suites take a model name per scenario; add scenarios where the
model exercises something new. Llama 3 appears in:

| suite | what it covers for Llama 3 |
|---|---|
| `tests/doc_mask.py` | packed row equals each document alone |
| `tests/context_parallel.py` | ring attention equivalence, alone and under FSDP x CP x TP with doc mask |
| `tests/pipeline_parallel.py` | untied and tied head across stages, with TP |
| `tests/trainer.py` | two layouts through the real trainer |

What the tests do not cover for you: bf16 behaviour and anything on NCCL.
CI is CPU and fp32. See [gpu-status.md](gpu-status.md).

## Optional integrations

These are keyed on model type or name and do not pick up a new model
automatically:

- **KV-cache decoding** accepts exactly `Qwen3` and `Llama3`
  (`torchure/inference/kv_cache.py:16`).
- **Hugging Face import** (`init_from.hf`, `torchure.models.hf_import`)
  needs an entry in `IMPORTERS`; only `qwen3_dense` has one
  (`torchure/models/hf_import.py:236`).
- **Hugging Face export** supports causal `qwen3_dense` only
  (`torchure/inference/hf_export.py:19-20`).

See [models.md](models.md) for the catalogue of existing models and
[inference.md](inference.md) for the inference entry points.
