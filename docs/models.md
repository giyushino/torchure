# Models

What each model in `torchure/models/` is, which parallelism engines it can
run under, what has been trained with it, and its config keys. The engine
columns were read off the code at the commit this file was written against
(`parallel_axes`, `tp_plan` / `cp_plan` / `pp_plan` / `ep_plan`, and
`config.validate`), not off the notes. "Trained" means a run on GPUs that is
on record in `notes/` or the roadmap; everything else is CPU tests.

Contents: [engine support](#engine-support) · [the models](#the-models) ·
[objectives](#objectives) · [VLM caption packing (design)](#vlm-caption-packing-design) ·
[which experimental models stay](#which-experimental-models-stay)

## Engine support

A model declares the mesh axes it accepts in `parallel_axes`
(`config.validate` rejects any other axis before weights are allocated) and
answers each engine with a plan method. DDP and FSDP need no plan: DDP
replicates, FSDP shards every parameter and gathers the modules in
`model.blocks` one at a time.

| model (registry name) | ddp | fsdp | tp | sp | cp | pp | ep | doc_mask |
|---|---|---|---|---|---|---|---|---|
| Qwen3 (`qwen3_dense`) | yes | yes | yes | yes | yes | yes | no | yes (causal only) |
| Llama 3 (`llama3`) | yes | yes | yes | yes | yes | yes | no | yes |
| OLMo 3 (`olmo3`) | yes | yes | yes | yes | yes, windows in the ring | yes | no | yes, per-layer windows |
| Kimi K3.1 (`kimi_k31`) | yes | yes | vocab only | no | **refuses** | **refuses** | yes | no |
| Inkling2 Mini (`inkling2_mini`) | yes | yes | vocab only | no | **refuses** | **refuses** | yes | no |
| looped Qwen3 (`looped_qwen3`) | yes | yes, core = 1 unit | yes | yes | yes | yes, cut by cost | no | yes |
| Qwen3 + SigLIP (`qwen3_vl`) | yes | yes, tower in the root unit (see below) | **refuses** | no | **refuses** | yes, tower on stage 0 | no | not validated |
| Qwen3 DiT (`qwen3_dit`) | yes | untested | **refuses** | no | **refuses** | **refuses** | no | no (bidirectional) |
| masked diffusion (Qwen3 with `causal: false`) | yes | yes | yes | yes | yes, contiguous layout | no (`config.validate`: AR only) | no | through the objective (see below) |

The refusals are nine `NotImplementedError` sites in four model files (the
roadmap counts six; the three in `dit.py` and the split of the vlm's two are
where the difference is):

| site | reason given in the code |
|---|---|
| `kimi_k31.py` `cp_plan` | KDA is a recurrence along the sequence, not attention over a set of keys a ring can visit in any order |
| `kimi_k31.py` `pp_plan` | with `attn_res` a block reads every earlier block group's output; a stage boundary would carry a list of activations |
| `inkling2.py` `cp_plan` | the ring kernel has no relative position bias or sink; the short convs read tokens before a chunk |
| `inkling2.py` `pp_plan` | a layer reads every earlier block's sum; same boundary problem as Kimi |
| `vlm.py` `tp_plan` | TP's embedding hooks shard the sequence before image features are spliced in |
| `vlm.py` `cp_plan` | image features are spliced by placeholder order, which a rank holding part of a row cannot see |
| `dit.py` `tp_plan`, `cp_plan` | the VLM's two reasons |
| `dit.py` `pp_plan` | not implemented (the patch / time modules and the output projection would have to be assigned to stages) |

Kimi and Inkling2 return a real `tp_plan`, but with no regions: only the
embedding and head are sharded by vocab rows, block weights stay replicated,
and sequence parallel is turned off (`parallel_axes` has no `sp`).

`config.validate` also rejects: PP with any objective but AR, PP with EP, CP
with EP, and top-level `doc_mask` with `causal: false`.

## The models

Line counts are the model's own files. "Tests" lists the CI suites that
build the model, beyond `tests/config.py`.

### Qwen3 (`qwen3_dense`)

`models/qwen3/qwen3.py`, 237 lines, on `models/dense.py` (125, the shared
decoder forward and the TP / PP plans) and `models/layers.py` (291).
Pre-norm decoder, RoPE (base 1e6), grouped-query attention with per-head
q/k RMSNorm, SwiGLU, tied embedding and head. The reference architecture:
every engine, every benchmark and the HF import / export target it.

- **Trained:** the dense 10B-token reference (`qwen3_dense_reference_2xh100.json`)
  stopped at step 2860 of 38147 (7.5%); eval at 2800: ClimbMix 3.596,
  FineWeb-Edu 3.625. Throughput measured on 4x H100 NVL (239k tok/s DDP at
  0.6B) and 2x8 H100 SXM. Pretrained `Qwen/Qwen3-0.6B` loads through
  `models/hf_import.py`.
- **Tests:** nearly every suite (`trainer`, `fsdp2`, `tensor_parallel`,
  `context_parallel`, `pipeline_parallel`, `doc_mask`, `hf_import`, ...).
- **Config:** `num_layers`, `num_heads`, `num_kv_heads`, `emb_dim`,
  `head_dim`, `vocab_size` (required); `ffn_dim` (default `8/3 emb_dim`
  rounded up to 256; Qwen3-0.6B uses 3072), `norm_eps` (1e-6), `causal`
  (true; false = bidirectional, for masked diffusion).

### Llama 3 (`llama3`)

`models/llama3/llama3.py`, 181 lines, on `dense.py`. No q/k norm, RoPE base
5e5, optionally untied head (`tie_embeddings`, default false).

- **Trained:** nothing on GPUs on record. `configs/examples/llama3_1b_climbmix.json`
  exists; ROADMAP.md says "cpu-tested only, no pretrained weights" (HF
  import is Qwen3-only).
- **Tests:** `models`, `trainer` (FSDP x TP, PP x CP + doc mask),
  `context_parallel`, `pipeline_parallel`, `doc_mask`.
- **Config** (defaults are the 8B shape): `num_layers` 32, `num_heads` 32,
  `num_kv_heads` 8, `emb_dim` 4096, `vocab_size` 128256, `ffn_dim` 14336,
  `norm_eps` 1e-5, `rope_base` 500000, `tie_embeddings` false.

### OLMo 3 (`olmo3`)

`models/olmo3/olmo3.py`, 300 lines, on `dense.py`. Post-norm blocks, a
sliding attention window on three of every four layers, YaRN-scaled RoPE.
Its CP plan hands the ring each layer's window; its doc mask builds one
block mask per distinct window.

- **Trained:** 30-step throughput runs at 7B (TORCHTITAN_COMPARE.md:
  24.5k tok/s FSDP on 4x H100 NVL, +15% with `doc_mask` at window 1024).
  No training run to a loss.
- **Tests:** `models`, `context_parallel`, `pipeline_parallel`, `doc_mask`.
- **Config** (defaults are the 7B shape): `num_layers` 32, `num_heads` 32,
  `num_kv_heads` 32, `emb_dim` 4096, `head_dim` 128, `vocab_size` 100278,
  `ffn_dim` 11008, `sliding_window` 4096, `norm_eps` 1e-6, `rope_base`
  500000, `rope_factor` 8.0, `rope_original_max` 8192.

### Kimi K3.1 (`kimi_k31`)

`models/kimi_k31/kimi_k31.py`, 767 lines, plus `models/moe.py` (172, shared
with Inkling2). Kimi delta attention (a linear-attention recurrence) and
multi-head latent attention, latent MoE with aux-loss-free router-bias
balancing (`balance_step`, once per optimizer step), attention residuals
across block groups. Not a `DenseDecoder`: it has its own forward.

- **Trained:** 20 logged steps of `kimi_k31_4b_1p25bt_h100`, no checkpoint,
  3.96k tok/s on one GPU (roadmap section 0). November throughput numbers
  for FSDP x EP are in the notes.
- **Tests:** `models`, `expert_parallel`, `trainer` (DDP x EP, TP x EP,
  FSDP x EP, FSDP x TP x EP).
- **Config** (defaults are the 4B shape): `num_layers` 28, `emb_dim` 2048,
  `num_heads` 16, `head_dim` 128, `qk_nope_dim` 128, `qk_rope_dim` 64,
  `v_head_dim` 128, `q_lora_rank` 512, `kv_lora_rank` 256, `vocab_size`
  163840, `latent_dim` 1024, `moe_dim` 512, `num_experts` 56,
  `experts_per_token` 4, `num_shared_experts` 1, `shared_dim` 1024,
  `dense_dim` 8192, `first_dense_layers` 1, `situ_beta` 4.0,
  `situ_linear_beta` 25.0, `norm_eps` 1e-5, `rope_base` 10000, `attn_res`
  true, `attn_res_block_size` 6, `dsa_topk` null, `router_bias_rate` 0.001,
  `checkpoint_kda` false.

### Inkling2 Mini (`inkling2_mini`)

`models/inkling2/inkling2.py`, 747 lines, plus `moe.py`. A looped MoE: blocks
of layers with a middle span run `num_passes` times, depth-mixing gates over
earlier blocks, sliding-window attention with a relative position bias,
short convolutions, a logit softcap that the fused loss also applies.

- **Trained:** 20 logged steps of `inkling2_mini_2b_1p25bt_h100`, no
  checkpoint, 4.58k tok/s on one GPU.
- **Tests:** `models`, `trainer` (FSDP + activation checkpointing, TP x EP,
  FSDP x EP).
- **Config** (defaults): `num_layers` 24, `emb_dim` 2304, `num_heads` 24,
  `num_kv_heads` 8, `head_dim` 128, `vocab_size` 201024, `block_size` 6,
  `loop_start` 6, `loop_end` 18, `num_passes` 3, `gate_rank` 64,
  `sliding_window` 1024, `rel_dim` 16, `rel_extent` 1024, `conv_kernel` 4,
  `num_experts` 128, `experts_per_token` 8, `expert_dim` 1152, `route_scale`
  8.0, `gate_softcap` 4.0, `up_softcap` 25.0, `logit_softcap` 30.0,
  `log_scale_floor` 8192, `log_scale_alpha` 0.1, `norm_eps` 1e-6,
  `router_bias_rate` 0.001.

### Looped Qwen3 (`looped_qwen3`)

`models/looped/looped.py`, 313 lines, a `Qwen3` subclass. A prelude of
ordinary blocks, a core applied `num_loops` times with shared weights, a
coda. The core is one entry of `model.blocks`: one FSDP unit gathered once
per forward, one compile graph, one pipeline block whose cost the PP plan
reports as `core_layers * num_loops`. The residual init uses the unrolled
depth.

Random-depth training, truncated backprop and state injection (Geiping et
al. 2025) are config keys that default to off; with the defaults the
state_dict and the outputs are those of the model before the keys existed
(`tests/looped_depth.py` compares exactly).

| key | default | meaning |
|---|---|---|
| `prelude_layers`, `core_layers`, `num_loops`, `coda_layers` | required | the shape; `num_loops` is also what evaluation runs and what a random depth is centred on |
| `loop_dist` | null | `"uniform"` on `[loop_min, loop_max]`, or `"poisson_lognormal"`: rate ~ lognormal(mean `num_loops`, `loop_sigma`), loops ~ Poisson(rate), clamped |
| `loop_min`, `loop_max` | 1, `2 * num_loops - 1` | clamp of the draw. The defaults keep the uniform mean at `num_loops` |
| `loop_sigma` | 0.5 | the lognormal's sigma |
| `loop_seed` | 0 | the depth of a step is a function of (`loop_seed`, optimizer step) only |
| `grad_loops` | null | backprop through the last k loops; earlier ones run under `no_grad`. Needs `injection` |
| `injection` | `"none"` | `"add"`: a loop's input is state + e; `"linear"`: `W [state, e]` (one new weight, `blocks.<core>.inject.weight`). e is the prelude's output, the state starts at zero |
| `state_init_std` | 0.0 | the state starts from noise of this std instead of zero (training and evaluation) |

plus Qwen3's `num_heads`, `num_kv_heads`, `emb_dim`, `head_dim`,
`vocab_size`, `ffn_dim`, `norm_eps`, `causal`.

How the depth stays the same on every rank: nothing is drawn from a rank's
RNG. The model keeps the number of optimizer steps taken in a buffer
(`loop_step`, present only with `loop_dist`, so it is checkpointed and
resumed with the weights) and hashes (`loop_seed`, step) into the draw. The
step is advanced by `balance_step()`, the per-optimizer-step model hook the
trainer already calls on every rank for MoE balancing; its return value is
logged, so every log line carries `loops=` (and `grad_loops=`). Tokens per
second are not comparable between log windows of different mean depth: the
core's FLOPs per token scale with `loops` for the forward and with
`grad_loops` for the backward.

Things to know before a run:

- **Compile.** A depth that changes would retrace the unrolled loop for
  every new value, and dynamo stops recompiling after 8. With any of the
  options on, the loop runs in Python and one core iteration is the compiled
  graph (two graphs: with and without grad). Checked on CPU with a counting
  backend; not run on a GPU.
- **Evaluation** runs `model.core.num_loops`, whatever training drew. Set it
  higher after training to spend more compute per token; with the options
  on this does not recompile.
- **Pipeline parallel** cuts stages by the configured `num_loops`. Under
  random depth the stage holding the core does more or less work than
  planned on a given step.
- **Memory** scales with the loops that keep a grad: `loop_max` without
  `grad_loops`, `grad_loops` with it.
- **A checkpoint trained at fixed depth** loads into a random-depth config
  (the missing `loop_step` starts at 0), except across a change of pipeline
  stage count, where the checkpointer asserts every key is in some part.
- `configs/experiments/looped_qwen3_random_depth.json` is an example (Poisson-lognormal
  around 6 loops, 1..12, backprop through 4, additive injection). It
  validates; it has not been trained.

- **Trained:** a 400-step pilot of `looped_qwen3_reference_10bt` (ClimbMix
  4.915 / FineWeb-Edu 5.014) and 40-60 step throughput runs (248.9k tok/s
  DDP on 4x H100 NVL, +4.5% over dense at the same depth with 48% of the
  parameters). All at fixed depth. None of the new options has run on a GPU.
- **Tests:** `experimental_archs` (weights reused, activation
  checkpointing, meta build, 2-rank FSDP), `looped_depth` (the options; see
  its docstring), `pipeline_parallel`, `context_parallel`.

### Qwen3 + SigLIP VLM (`qwen3_vl`)

`models/vlm/{vlm,siglip,pretrained}.py`, 140 + 105 + 139 lines; a `Qwen3`
subclass. LLaVA-style: a SigLIP ViT tower, a 2-layer MLP projector with
optional `pixel_shuffle` (r x r patches folded into one token), features
scattered into the `<|image_pad|>` placeholders, then the Qwen3 decoder.
Rows come from the loader's caption source: one image per row, right-padded,
labels on the caption and eos only.

- **FSDP units.** `Qwen3VL.fsdp_units()` lists the tower's layers ahead of
  the decoder blocks, so each is gathered while it computes and freed after
  (2-rank gloo test: grads equal single-process, the root unit holds only
  the patch / position embeddings, the tower's last norm and the projector).
  The trainer does not call it yet: `train/parallelize.py` passes
  `model.blocks`, so in a run today the whole tower still sits in the root
  unit, gathered for the step and uncompiled. The change is small and in
  `parallelize.py` alone (use `model.fsdp_units()` when the model has one,
  for both the FSDP units and the compile loop); with it applied, a 2-rank
  FSDP build through `ParallelContext` with compile on ran with 5 units.
- **Pretrained weights.** `vision_weights` and `text_weights` in the model
  config name a SigLIP and a Qwen3 checkpoint (`hf://org/name`, http(s) or a
  local directory); `init_weights` loads them over the random init, the
  projector stays random. The SigLIP key mapping is a prefix rename
  (`models/vlm/pretrained.py`), tested against `transformers` on small
  random models (features equal at fp32) and, for the text side, against
  the cached `Qwen/Qwen3-0.6B` (logits equal). Unsharded parameters only:
  DDP, with or without PP. Under FSDP a rank holds shards and the load
  refuses; that path belongs to `init_from.hf`, which has no VLM importer.
  The real `google/siglip-base-patch16-224` has not been loaded (no network
  where this was written); `configs/experiments/qwen3_vl_coco_pretrained.json` is
  written, validated, not run.
- **Does it use the image?** `objectives/image_control.py`:
  `image_control(model, objective, batches)` returns the caption loss with
  true images, with images shifted within the batch, and the gap. Inside a
  run, `objective.config.shuffle_images: true` makes every evaluation use
  shifted images, so the same checkpoint evaluated under two configs gives
  the two numbers. On CPU a tiny VLM trained on captions that name the
  image scores 0.18 true vs 2.18 shuffled; trained on captions independent
  of the image, the gap is 0 to 5 decimals. No trained checkpoint has been
  put through it.
- **Trained:** from scratch on COCO captions for 60 steps (loss 8.96 ->
  4.93, 1 GPU) and throughput runs on 4x H100 NVL (216k tok/s at micro 128,
  about 1,690 images/s, counting padding). Nothing that shows caption
  quality.
- **Tests:** `experimental_archs` (image tokens, uint8 pixels, text-only,
  CP refusal, the control, 2-rank FSDP both ways, token-weighted
  accumulation through the trainer), `vlm_pretrained`, `pipeline_parallel`,
  `data_sources` (row layout).
- **Config:** Qwen3's keys, plus `image_token_id` (required), `vision`
  (required: `image_size`, `patch_size`, `emb_dim`, `num_layers`,
  `num_heads`, `ffn_dim`, `norm_eps`; defaults are siglip-base-patch16-224),
  `pixel_shuffle` (1), `vision_weights` (null), `text_weights` (null). No
  `causal` key.

### Qwen3 DiT (`qwen3_dit`)

`models/dit/dit.py`, 135 lines, a bidirectional `Qwen3` subclass, with
`objectives/flow_matching.py` (77) and `inference/image_generate.py` (111).
Text-to-image in pixel space: the VLM's caption rows read the other way,
each noised patch embedded into a placeholder, the hidden state at each
placeholder projected back to a patch; rectified flow, classifier-free
guidance by caption dropout.

- **Trained:** 2000 steps on COCO at 64x64 (loss 1.29 -> 0.170, 9 minutes
  on one H100, 203M parameters). Samples follow the caption in colour and
  layout and nothing more. DDP only; `qwen3_dit_coco_fsdp_h100.json` exists
  but EXPERIMENTAL_ARCHS.md records FSDP as untested.
- **Known gaps** (EXPERIMENTAL_ARCHS.md): no EMA of the weights, no FID or
  other eval, uniform t, pad tokens attended to.
- **Tests:** `experimental_archs` (conditioning, loss, sampler, meta build,
  the three refusals).
- **Config:** Qwen3's keys without `causal`, plus `image_token_id`,
  `image_size`, `patch_size` (required), `time_dim` (256).

### Masked-diffusion LM (Qwen3 with `causal: false`)

Not a model class: `qwen3_dense` with `causal: false` and the
`masked_diffusion` objective (`objectives/masked_diffusion.py`, 305 lines;
`inference/diffusion_generate.py`, 89). MDLM / LLaDA: each row draws
t ~ U(eps, 1), masks each token with probability t, and the loss is the
1/t-weighted NLL of the masked tokens.

- **Trained:** 40-60 step throughput runs (199k tok/s DDP on 4x H100 NVL,
  16% slower than AR at the same shape). No run to a loss.
- **Tests:** `experimental_archs`, `diffusion_lm`, `trainer` (DDP x CP,
  evaluation leaves the training stream alone, per-source losses).

## Objectives

`objective.name` / `objective.config` in the run config.

| objective | keys (default) |
|---|---|
| `AR` | `ignore_index` (-100), `fused_linear_ce` (true), `ce_chunk_size` (4096), `shuffle_images` (false: the VLM control, eval mode only) |
| `masked_diffusion` | `mask_token_id` (required), `ignore_index`, `eps` (1e-3), `fused_linear_ce`, `ce_chunk_size`, `eval_samples` (1), `eval_sampling` (`"count"`), `doc_eos_id` (null) |
| `flow_matching` | `ignore_index`, `cond_drop` (0.1), `null_token_id` (required when `cond_drop` > 0) |

### Masked diffusion: the evaluation estimate

One evaluation pass draws one noise level per row, so the reported number is
a one-sample estimate of an expectation over t and the masks, and 1/t makes
it heavy-tailed. In the tiny trainer test one pass over 3 batches reported
5.03 for a model whose bound is about 4.16 (ln 64).

`eval_samples: K` runs K passes per batch whenever the model is in eval
mode and averages them. `eval_sampling` chooses the draws:

| value | a row's K draws | estimates |
|---|---|---|
| `"count"` (default) | masks exactly l of its n tokens, l uniform on 1..n and stratified over the K passes, weight n / l | the bound itself (the t-integral in closed form: both forms give a mask set of size m the weight (m-1)! (n-m)! / n!) |
| `"stratified"` | t = eps + (1 - eps) (u + k/K mod 1), independent masks | the training loss's expectation (the same integral cut off at t >= eps) |
| `"iid"` | K independent draws of the training loss | the same |

Measured on a tiny model with rows of 5 tokens, where the expectation can be
enumerated exactly (4.8867 with eps = 1e-3, 4.8865 for the bound), over 600
draws each: every estimator's mean is within 4 standard errors of its exact
value, and the variances are

| K | iid | stratified t | count |
|---|---|---|---|
| 1 | 4.13 | 4.13 | 0.141 |
| 4 | 1.25 | 1.93 | 0.030 |
| 16 | 0.33 | 0.39 | 0.0073 |

Stratifying t did not beat independent draws here, at rows of 64 and 256
tokens either: for a near-uniform model the expected loss given t barely
depends on t, and the variance is the number of tokens a row happens to mask
against the 1/t it is weighted by. Fixing the count removes exactly that
(20 to 30 times less variance at the same K), which is why it is the
default. Whether the ranking holds for a trained model has not been
measured. `inference/eval_ppl.py` is still AR-only; it can call
`objective.nll_bound(model, batch, samples)`.

### Masked diffusion: document masking

Packed documents see each other in both directions unless masked. The
model's own doc mask cannot be reused: it is causal, and it finds documents
by eos in the ids it is given, which the objective may have replaced by
`[MASK]`. With `objective.config.doc_eos_id` set to the eos token id, the
objective finds the documents on the clean ids before the noise, builds a
bidirectional block mask (`same document`, no `q >= kv` term) and
per-document positions, and the model uses those for that forward. Tested:
the block mask equals `create_block_mask`'s field by field; a noised packed
row gives each document the logits it gets alone, also with every eos
masked; the loss equals the documents run one by one. On CPU attention runs
the dense-mask fallback; the flex kernel path has not run on a GPU for this
mask.

Not supported with context parallel (the ring's doc masking is causal) or
pipeline parallel (masked diffusion is refused there altogether). The
top-level `doc_mask: true` is still rejected with `causal: false` by the
trainer and `config.validate`; `doc_eos_id` is the way in until those two
checks route to it.

## VLM caption packing (design)

Not implemented: it needs `dataloader/sources.py` and the collator. This is
the design for whoever owns them.

**The waste.** A caption row is
`<|vision_start|> <|image_pad|> x 49 <|vision_end|> caption eos pad...` at
`seq_len` 128. The fixed part is 51 tokens; EXPERIMENTAL_ARCHS.md measures about
45% of each row as padding, which puts the average caption plus eos near 19
tokens and a pair near 70. Padding costs attention and MLP FLOPs for nothing, and it is
counted in the reported tok/s.

**Row format.** Pack several image-caption pairs into one row, as text
documents are packed:

    [<vs> <pad>x49 <ve> caption_1 eos] [<vs> <pad>x49 <ve> caption_2 eos] ... pad

- A pair is never split across rows: an image span cut at a row boundary
  has no features to fill it. The packer closes a row when the next pair
  does not fit and pads the remainder (expected tail: half a pair, about 35
  tokens, which at `seq_len` 512 is 7%; at 128 a row holds one pair, so
  packing needs a longer row, with `micro_batch_size` cut to match).
- `labels` are `ignore_index` on every image span and on the padding, as
  today.
- Each pair is its own document: the eos that ends a caption is the
  document boundary, so `doc_mask: true` keeps a caption from attending to
  the previous image and caption, and positions restart per pair (which
  also keeps RoPE positions in the range a one-pair-per-row model saw).
  Without `doc_mask`, later captions see earlier images; that is a
  different task (multi-image context) and should be a deliberate choice.

**Image-token accounting.** The loader already gets `num_image_tokens` and
`image_size` from the model. Per batch it must keep
`pixel_values.shape[0] == (input_ids == image_token_id).sum() / num_image_tokens`.
Two workable layouts for `pixel_values`:

1. *Ragged, flat*: `(num_images_in_batch, 3, H, W)` in row-major order of
   the placeholders. This is what `Qwen3VL.forward` already consumes
   (`masked_scatter` fills placeholders in order), so the model needs no
   change. The batch's leading dimension differs from `input_ids`' and
   varies between batches, which the prefetcher, `move_batch`, gradient
   accumulation slicing and the loader's resume state must tolerate, and
   which breaks CUDA-graph-style static shapes and adds compile guards on
   the tower's batch size.
2. *Fixed slots*: `(batch, max_images_per_row, 3, H, W)` with a count per
   row (`num_images`, `(batch,)`), unused slots zero. Static shapes. The
   model flattens the used slots before the tower:
   `pixels = pixel_values[slot_index < num_images[:, None]]`, which is the
   flat layout again. Unused slots cost host memory and transfer, not
   tower FLOPs.

The second is the one to build: every other batch key has a leading batch
dimension, and the trainer's token-weighted accumulation and the loader's
per-row bookkeeping keep working.

**How the projector splices several images.** Nothing changes in the
projector: it maps `(N, grid^2, D)` to `(N, num_image_tokens, emb_dim)` per
image. The splice is `embeds.masked_scatter(input_ids == image_token_id,
features)`, which fills placeholders in row-major order; with images
ordered by (row, position in row) that is the right pairing for any number
of images per row. The model-side change for layout 2 is the flatten above
and an assert that the placeholder count equals `N * num_image_tokens`.
The DiT reads `hidden[slots].view(batch, num_image_tokens, -1)` and assumes
one image per row; it would need the same per-image view.

**What else moves.**

- `objectives/image_control.py` shifts images between rows; with several
  images per row it should shift within the flat image list instead.
- `target_count` is unchanged (labels are still per token), so the
  trainer's token-weighted loss already handles rows with different
  numbers of caption tokens.
- Under PP the tower stays on stage 0 and later stages receive embeddings,
  as today. CP and TP remain refused for the same reasons.
- Throughput should be reported as images/s and caption tokens/s, not row
  tokens/s, or packing will look like a slowdown per token.

**Expected gain.** At `seq_len` 512 a row holds about 7 pairs (70 tokens
each) with about 7% tail padding instead of 45%, so roughly 1.7x the
captions per decoder token (an estimate from the 45% figure, not a
measurement). The tower's cost per image is unchanged, so the
end-to-end gain depends on the tower / decoder split, which has not been
profiled.

## Which experimental models stay

The owner's decision; this table is the input to it. "Lines" are the
model's own files plus the objective and sampler that exist only for it.
"Engine surface" is what must keep working (or keep refusing) as the
engines change. "Evidence" is what a GPU has shown.

| model | lines | engine surface | CI tests | evidence on GPUs | open before it could give a result | planned experiment in the roadmap |
|---|---|---|---|---|---|---|
| looped Qwen3 | 313 | all of Qwen3's plans; 2 overrides (`tp_plan` adds the injection weight, `pp_plan` costs); the core as one FSDP unit run n times; the `balance_step` hook | `looped_depth` (8 tests incl. FSDP / TP / PP resume through the trainer), 4 in `experimental_archs`, scenarios in `pipeline_parallel`, `context_parallel` | 400-step pilot at fixed depth; throughput +4.5% over dense at equal depth | nothing structural: the fixed-depth comparison only needs GPU-hours; the new options need one GPU run each | yes: A4, looped vs dense at 10B tokens |
| masked diffusion | 305 objective + 89 sampler; 0 model lines (`causal` flag in Qwen3) | the fused loss's per-token weights (single-device and vocab-parallel paths); CP contiguous layout; the PP rejection | `diffusion_lm` (6), 4 in `experimental_archs`, 2 trainer scenarios | throughput only (-16% vs AR) | `eval_ppl.py` is AR-only; the flex path of the bidirectional doc mask is untested on GPU; the trainer still rejects top-level `doc_mask` | none |
| Qwen3 + SigLIP VLM | 384 | PP plan (tower on stage 0); TP and CP refusals; caption rows in the loader, `image_field`, the model's image spec handed to the loader; `fsdp_units` (not yet wired) | 5 in `experimental_archs` + 2 FSDP cases, `vlm_pretrained`, `pipeline_parallel`, loader tests | 60-step smoke from scratch; throughput | a run from pretrained weights and the shuffled-image control on its checkpoint; caption packing (45% padding); `parallelize.py` wiring for the units | none |
| Qwen3 DiT | 135 + 77 objective + 111 sampler | three refusals; reuses the VLM's loader path; FSDP untested | 5 in `experimental_archs` | 2000 steps, loss 1.29 -> 0.17, samples follow colour and layout | EMA (needs a trainer hook), any image-quality eval | none |
| Kimi K3.1 | 767 + 172 shared `moe.py` | vocab-only TP; EP (the only reason EP exists, with Inkling2); CP and PP refusals; `balance_step`; missing-grad handling in DDP / FSDP | `models`, `expert_parallel`, 4 trainer scenarios | 20 steps at 3.96k tok/s; November FSDP x EP throughput | B3: about 4k tok/s makes the 1.25B-token run 76-88 hours | yes: A5, after B3 |
| Inkling2 Mini | 747 + `moe.py` | as Kimi; plus the logit softcap in the fused loss | `models`, 3 trainer scenarios | 20 steps at 4.58k tok/s | B3, as Kimi | yes: A5, after B3 |

Things the table does not show:

- **Shared cost.** Removing Kimi and Inkling2 together would orphan the EP
  engine, `moe.py`, `balance_step` and the missing-grad paths; removing one
  of them removes little. Removing the VLM and the DiT together would
  orphan the caption source, `image_field` and the `vision` extra;
  removing only the DiT removes 323 lines and nothing shared. Masked
  diffusion and looped cost almost nothing outside their own files: a
  `causal` flag, per-token loss weights, and two hooks in Qwen3.
- **Looped now leans on `balance_step`** for its step count, so it shares
  that hook with the MoE models.
- **What each one would need to count as a result:** looped, A4 as
  planned; diffusion, a finished run and an NLL bound next to AR's
  perplexity on the same data (the estimator now exists); VLM, pretrained
  init plus the control; DiT, an eval the repo does not have; Kimi and
  Inkling2, B3 first.
