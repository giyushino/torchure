# Kimi K3.1 4B and Inkling2 mini 2B on one H100: where 4k tok/s went (2026-12-18)

Roadmap B3. Branch `swarm/gpu-moe`, base `a18e5e7`. One H100 NVL (GPU 3),
seq 4096, bf16 autocast, torch 2.14.1+cu132. The two launched configs
(`kimi_k31_4b_1p25bt_h100.json`, `inkling2_mini_2b_1p25bt_h100.json`, only in
the main tree, untracked) logged 3,960 and 4,581 tok/s.

|Model|Launched|Now (v2 config)|Ratio|Peak GiB|1.25B tokens|
|---|---:|---:|---:|---:|---:|
|Kimi K3.1 4B|3,960|9,087|2.30x|70.8|38.2 h|
|Inkling2 mini 2B|4,581|8,511 (m4) / 8,773 (m8)|1.86x / 1.91x|43.3 (m4) / 57.1 (m8)|40.8 h (m4)|

Neither model was near its ceiling. Three bugs, none of them in the
architecture:

1. **Kimi: the routed experts ran a Python loop over the experts** on one
   GPU and under DDP (anything with fp32 weights): 60 ms per layer instead
   of 5. 41% of the step.
2. **Kimi: `compile: true` silently left 11 of 28 blocks eager.** Dynamo keeps
   8 graphs per code object; Kimi has 15 kinds of block.
3. **Inkling: `compile: true` left the looped core eager**, 36 of the 48
   layer visits, because each core layer runs under its own checkpoint.
   Plus two smaller things in its attention (chunk gradients, masked scores).

What is left after that is the architecture: section "what these cost now".

## Method

Every training number is `python -m torchure.train.train --config X --steps N
--warmup-steps M`, the steady-state tok/s it prints, under
`flock /tmp/torchure-gpu3.lock` with `CUDA_VISIBLE_DEVICES=3`.

Bench configs are the launched configs with only these overrides: local
data (`/home/allanz/torchure/data/smoke_climbmix`), `eval.every: null`,
wandb off, checkpoints to `/tmp/torchure-swarm-gpu-moe/ckpt`, `log_every: 2`
and **global batch 8 instead of 64** (2 accumulation steps of micro 4, not
16; an optimizer step at 64 is ~60 s). The micro batch, and so the per-token
cost and the activation memory, is the launched one. The optimizer step and
the gradient clip are 8x more frequent per token than in the real run, so
these numbers are slightly pessimistic (launched log: 3,960; bench: 3,960
and 3,881).

"base" is `git archive a18e5e7 torchure` run with `PYTHONPATH` on the
archive and `PYTHONSAFEPATH=1`; "new" is the worktree. GPUs 0 and 1 were
busy with other users throughout (80-95 GiB, 90%+); GPU 2 was shared with
two other agents and its state at launch is noted where it matters. The
isolated profiles moved by up to 30% with GPU 2 busy (kda module 52.6 ms vs
73.6 ms in two runs minutes apart), so component times are for ranking, and
every adopted change has a training-loop A/B.

Scripts are in `/tmp/torchure-swarm-gpu-moe/` (not committed; the ones that
matter are reproduced at the end): `mk.py` writes a bench config, `batch`
runs several under one lock hold, `prof.py` is the component profile,
`gpucheck.py` the base-vs-new numerics check, `dyn.py` the CPU dynamo check.

## 1. Reproduction

|Config|Run|tok/s|Peak GiB|
|---|---|---:|---:|
|Kimi launched (compile off, ckpt on, micro 4)|real run, 12/17 log|3,960|-|
| |bench, base|3,960, 3,881|72.98|
|Inkling launched (compile on by default, ckpt on, micro 4)|real run, 12/17 log|4,581|-|
| |bench, base|4,595, 4,611|50.40|

Spread between identical runs is ~2% for Kimi and <1% for Inkling. The
losses of two identical runs differ by up to 0.002 (Kimi) and, once the
Inkling loss spikes at step 8 (below), by 0.1.

Most of the 73 GiB is not activations: 3.97B fp32 params + grads + two Adam
moments are 63.6 GiB before the first token (Inkling: 2B, ~32 GiB). That is
what limits everything in section 4.

## 2. Why `compile` was false, and what `compile: true` did

Kimi's tracked config set `compile: false` in November, when the KDA chunk
loop was the launch-bound part and block compile gained 4% (KIMI_MOE_H100).
The 1p25bt config copied it. It is not a compile failure: `compile: true`
runs. But it logs, once, at step 1:

```
torch._dynamo hit config.recompile_limit (8)
   function: 'forward' (torchure/models/kimi_k31/kimi_k31.py:514)
   last reason: 0/7: ___check_type_id(self._modules['attn'], ...)
```

The trainer compiles `block.forward` per block; all blocks share one code
object; dynamo keeps 8 graphs per code object and runs anything past that
eager, for good. A Kimi block's graph depends on (kda or mla, dense or moe
ffn, block boundary or not, number of finished block sums it mixes): 15
kinds in the 28-layer model. In layer order the first 8 kinds cover layers
0-14 and 16-17; layers 15 and 18-27 (11 blocks) ran eager.
`tests/models.py` now asserts the count and the limit.

Fix: `moe.allow_compiled_graphs(kinds)` raises `recompile_limit` to
`2 * kinds + 2` when the model is built (twice: graphs are guarded on the
grad mode, so eval traces its own set). CPU check that all 28 blocks trace
(`dyn.py kimi ckpt`): 15 cache entries for the block frame, no limit warning,
graph breaks only at the two `torch.compiler.disable`d functions (`_kda_scan`,
`LatentMoE.forward`), as intended.

Inkling inherits `compile: true`. No warning, no failure, and almost no
effect: on the new code, eager is 4,517 and compiled 5,149-5,173 tok/s.
`InklingCore` is one entry of `model.blocks`, so the trainer compiles
`core.forward`. Inside, every layer visit is `checkpoint(layer, ...)`, and
dynamo does not trace into the function a checkpoint calls. The 12 layers
outside the core are compiled (they are blocks themselves); the 12 core
layers x 3 passes are not. CPU check (`dyn.py ink ckpt`, bytecode log): 4
graphs for `InklingLayer.forward`, exactly the 4 non-core layers of the test
config; without checkpointing, 8 and the limit warning.

Fix: `InklingCore.adopt_compile()`, called by `Inkling2.run_block`. If the
core's `forward` has been replaced by a dynamo wrapper it puts the Python
loop back and compiles each layer's forward instead. Same
`allow_compiled_graphs` for the layer kinds (place in block x sources x
messages or not). It uses the default compile mode: the trainer's
`compile_mode` cannot be read back from its wrapper. The clean fix is in
`train/parallelize.py` (see "for other owners").

|Inkling, micro 4, ckpt on (new attention code)|tok/s|Peak GiB|GPU 2 at launch|
|---|---:|---:|---|
|`compile: false`|4,517|44.08|idle|
|`compile: true`, core eager (before)|5,149, 5,173|44.08|idle|
|`compile: true`, core layers compiled, trainer monkeypatched|8,506|43.31|idle|
|`compile: true`, core layers compiled by `adopt_compile`|8,511|43.31|idle|

Cold compile is ~4 minutes for Inkling (18 layer graphs, each with the
chunked attention unrolled) and ~80 s for Kimi (15 graphs). Warm inductor
cache: seconds.

`models/looped/looped.py` has the same structure (`checkpoint(layer, ...)`
inside a core that is one block). Not measured, not my file.

## 3. Per-component profile

`prof.py`: each sublayer taken out of the built model, random bf16 input of
the launched shape (4 x 4096), `out.float().square().mean().backward()`,
median of 5 after 2 warmups, eager. "x n" is how many times a microbatch
runs it. Block rows are a whole block, with and without the checkpoint
(forward under the checkpoint, then recompute + backward).

### Kimi, micro 4 (ms, forward + backward)

|Component|Before|After|x n|After, per microbatch|
|---|---:|---:|---:|---:|
|kda attention (module)|52.6|56.7|21|1,190|
|  of which `_kda_scan`|43.1|44.2|21|929|
|  `_kda_scan` forward only|11.9|11.8|21|247|
|mla attention|9.0|9.0|7|63|
|latent moe|**67.1**|**8.8**|27|238|
|  routed bank alone (3 grouped gemms)|4.7|4.8|27|128|
|  shared expert|2.6|2.6|27|71|
|dense ffn (layer 0)|14.7|14.6|1|15|
|attn_res_mix, 4 sources (2 per block)|6.3|6.4|56|356|
|kda block, no checkpoint|130.1|73.4|21|1,542|
|kda block, block checkpoint|159.5|100.4|21|2,109|
|kda block, scan-only checkpoint|138.6|89.5|21|1,879|
|mla block, no checkpoint|85.5|30.9|7|217|
|mla block, block checkpoint|102.4|41.3|7|289|
|full model fwd+bwd, block checkpoint|4,247|2,487|1| |
|full model forward only, no grad|764|636|1| |

("Before" and "after" are separate runs, GPU 2 busy in both; the kda rows
did not change in code.)

Against November (KIMI_MOE_H100.md, micro 8, FSDP so bf16 weights): kda
269 ms, mla 57, latent moe 18.5, dense ffn 28.5. Halved for micro 4 that is
~135 / 28 / 9 / 14. Today: 57 / 9 / 8.8 / 14.6. So KDA is 2.4x faster than
in November (the parallel `_kda_intra` and the unbind fix landed after that
table), MLA 3x, the dense FFN the same, and **the latent MoE is the one
regression: 67 ms where November implies 9**. It is not a code regression
but a path November never ran: see 5.1.

Block checkpointing costs 27 ms per kda block and 10 per mla block, 25% of
the eager step, which is the forward (636 ms of 2,487).

### Inkling, micro 4 (ms, forward + backward)

|Component|Before|After|x n|After, per microbatch|
|---|---:|---:|---:|---:|
|sliding attention (module)|32.2|26.4|40|1,057|
|full attention (module)|61.1|42.6|8|341|
|moe (the routed bank is all of it)|8.7|8.6|48|412|
|short conv, static (2 per layer)|2.2|2.3|96|222|
|depth_mix, 1 query, 4 sources|1.7|1.7|88|147|
|depth_mix, 3 queries (full layers)|3.7|3.7|8|30|
|message gate (4 per looped visit)|1.9|1.9|96|178|
|message depth_mix, 4 queries|2.4|2.4|24|57|
|sliding layer, no checkpoint|48.4|42.5| | |
|sliding layer, checkpoint|66.6|59.2| | |
|sliding layer + messages, checkpoint|76.1|68.3| | |
|full layer, no checkpoint|79.8|61.2| | |
|full layer, checkpoint|114.5|86.8| | |
|full layer + messages, checkpoint|123.0|96.5| | |
|full model fwd+bwd, layer checkpoint|4,099|3,555|1| |
|full model forward only, no grad|1,147|1,026|1| |

48 layer visits per token (24 layers, the middle 12 three times), 40
sliding and 8 full. Attention is 39% of the eager step, layer checkpointing
~28%. There is no November table for Inkling.

### Compiled, as the v2 configs run (ms)

`prof3.out` / `prof3b.out`, micro 4, `compile: true`, new code:

|Component|Compiled ms|x n|Per microbatch|Peak GiB|
|---|---:|---:|---:|---:|
|Kimi kda block, no ckpt|58.6|21|1,230|22.3|
|Kimi kda block, block ckpt|79.4|21|1,667|22.1|
|Kimi kda block, scan-only ckpt|73.6|21|1,545|21.7|
|Kimi mla block, no ckpt|18.8|7|132|18.2|
|Kimi mla block, block ckpt|25.2|7|176|17.9|
|Kimi full model fwd+bwd, block ckpt|1,950|1|1,950|34.8|
|Kimi full model forward only (no grad)|463|1|463|18.1|
|Inkling sliding layer, ckpt|30.6|—|—|11.3|
|Inkling sliding layer + messages, ckpt|35.5|—|—|12.3|
|Inkling full layer, ckpt|42.8|—|—|12.8|
|Inkling full layer + messages, ckpt|49.0|—|—|13.7|
|Inkling full model fwd+bwd, layer ckpt|1,849|1|1,849|26.5|
|Inkling full model forward only (no grad)|453|1|453|8.5|

## 4. The options that existed and were unmeasured

All on the new code, one GPU, global batch 8 unless noted.

|Kimi|tok/s|Peak GiB|
|---|---:|---:|
|micro 4, ckpt on, eager|6,330|72.48|
|micro 8, ckpt on, eager|6,744|76.54|
|micro 4, ckpt on, compiled (8 of 15 kinds, before the limit fix)|7,531|71.48|
|micro 4, ckpt on, compiled|8,193|68.29|
|**micro 8, ckpt on, compiled**|**9,083**|70.77|
|micro 16, ckpt on, compiled (global batch 16)|9,291|84.65|
|`checkpoint_kda`, block ckpt off, micro 4, eager|OOM|>93|
|`checkpoint_kda`, block ckpt off, micro 2, compiled|OOM (in the loss)|>93|
|`checkpoint_kda`, block ckpt off, micro 1, compiled|3,499|88.84|

**`checkpoint_kda` memory, the number listed as unknown: on one GPU it fits
micro 1 only, at 88.8 GiB, and is slower than block checkpointing at micro 8
by 2.6x.** Scan-only recomputation keeps every non-scan activation of all
28 blocks (~25 GiB per row of 4096 tokens), and one GPU has 29 GiB to spare
after the 63.6 GiB of weights and optimizer state. The November "+26.8%"
was under EP2 at micro 1 x 2048. It is an FSDP option (weights and Adam
sharded), not a single-GPU or DDP one. In the isolated profile it saves 11
ms of a 100 ms kda block.

Micro 16 is +2.3% over micro 8 for 14 GiB, leaving 8 GiB under the card's
limit with eval and checkpoint saves still to come. Not recommended.

|Inkling|tok/s|Peak GiB|
|---|---:|---:|
|micro 4, ckpt on, compiled|8,511|43.31|
|**micro 8, ckpt on, compiled**|**8,773**|57.05|
|micro 8, ckpt on, core eager (before `adopt_compile`)|5,293|58.59|
|micro 4, ckpt off, compiled|OOM|>93|

Inkling's only knob is `activation_checkpointing` (per layer visit). Without
it micro 4 does not fit: 48 visits each keep fp32 score-sized tensors.
Micro 8 is +3% (one run each).

## 5. Changes

### 5.1 Kimi: bf16 rows into the expert bank (`kimi_k31.py`, `moe.py`)

`LatentMoE.forward` computes `z = latent_norm(down_proj(x))`. With fp32
weights the RMSNorm gain is fp32, so `z` is fp32. `grouped_linear` uses
`F.grouped_mm` only for bf16 CUDA rows; otherwise it runs
`for group, count in enumerate(counts.tolist())`: 56 experts x 3 projections
of small matmuls, each cast by autocast, plus a host sync. Under FSDP the
gathered weights are bf16, `z` is bf16 and the fast path was always taken,
which is why November never saw this. Inkling already casts
(`to_compute_dtype`).

Fix: `to_compute_dtype` on `z`. Also in `grouped_linear`: under CUDA
autocast, cast the rows to the autocast dtype first, so no model can fall
into the loop this way again (the loop's matmuls were autocast to that
dtype anyway).

`moe_diag.py`, one layer, 4 x 4096: bank forward+backward 60.2 ms with fp32
rows, 5.0 ms with bf16; whole layer 65.0 -> 8.8 ms.

Numerics (`gpucheck.py`, same weights and input, bf16 autocast, new vs
base): identical routing; expert and router gradients bit-identical
(relative difference 0); output and input gradient differ by 1.1e-3 and
1.3e-3 relative, because the weighted expert outputs are now summed per
token in bf16 instead of fp32. That is what FSDP runs have always done.
`tests/models.py` checks the bank's input dtype under CPU bf16 autocast.

### 5.2 Kimi: all 15 block kinds compiled (`moe.allow_compiled_graphs`)

Section 2. 7,531 -> 8,193 tok/s at micro 4.

### 5.3 Inkling: core layers compiled (`InklingCore.adopt_compile`)

Section 2. 5,149 -> 8,511 tok/s at micro 4.

### 5.4 Inkling attention: split once, score 512 queries at a time (`sink_attention`)

Two things, both exact.

- The chunk loop sliced `q`, `rel_logits` and `sink` per chunk. Each slice's
  backward allocates a full-size zero gradient and scatters into it;
  `rel_logits` is (B, H, S, 1024), 800 MiB in fp32 at 4 x 4096. Now split
  once (`Tensor.split`), and the fp32 cast is per chunk. This is the Kimi
  unbind fix of 9747dfa again.
- A chunk of n queries is scored against every key any of them can see:
  n + window - 1 for a sliding layer, everything before its end for a full
  layer. The default chunk was the window (1024) for sliding layers and the
  whole sequence for full ones, so half of every score matrix was masked.
  Now `ATTN_CHUNK = 512`.

`ink_attn.py`, `sink_attention` alone, forward+backward, 4 x 4096, 12 heads
(ms / peak GiB):

|chunk|sliding, before|sliding, split|full, before|full, split|
|---|---:|---:|---:|---:|
|all (old default for full)| | |54.2 / 12.6|53.9 / 12.6|
|1024 (old default for sliding)|25.2 / 4.2|21.8 / 3.7|40.6 / 5.9|35.0 / 5.5|
|512 (new default)|26.5 / 3.5|**19.3 / 2.8**|42.3 / 5.1|**34.7 / 4.5**|
|256|35.0 / 3.6|20.3 / 2.7|53.2 / 4.9|37.1 / 4.2|
|128|54.1 / 3.9|25.8 / 2.9|79.6 / 5.6|48.3 / 4.9|
|64|93.8 / 4.6|51.0 / 3.5|129.8 / 7.2|68.2 / 6.4|

Below 512 the per-chunk kernel launches cost more than the masked scores
save. Training loop, same config, base vs new: 4,611 -> 5,149 tok/s (+12%),
peak 50.4 -> 44.1 GiB.

Numerics (`gpucheck.py`, bf16): sliding output bit-identical, full output
2.4e-5 relative; gradients for q / bias / sink within 3e-5, for k and v
3.9e-3 (their per-chunk contributions are summed in bf16 and the chunks
changed). `tests/models.py` compares chunked against the dense reference
for values (already there) and now for gradients, with overlapping key
windows.

### Tried, not adopted

- **`_kda_scan` outside autocast** (true fp32 state loop, tf32 matmuls,
  none of the ~740 per-scan casts): 35.0 ms vs 33.4 ms and 7.7 vs 5.6 GiB.
  Slower. Left alone.
- **KDA chunk size**: 32 -> 62.7 ms, 64 (default) -> 32.9, 128 -> 31.6. Flat
  past 64; left at 64.
- **Kimi `attn_res_mix` by hand** (scores without stacking the sources):
  not written. Eager it is 356 ms of 2,487; under block compile it is fused
  with the rest of the block, and compile is now the recommended setting.
- **Inkling bias in fewer passes** (pre-flipped `rel_bank`): estimated 1 of
  ~9 fp32 passes over the score-sized tensors, ~2% of a step, for a change
  to `sink_attention`'s contract. Not written.
- **SDPA with a float mask for Inkling** would run the softmax in bf16; the
  file deliberately keeps it in fp32. Not tried: it is a numerics change
  that 20 steps cannot clear.

## 6. Final A/B: launched config on base vs v2 config on new

Two interleaved 20-step pairs (warmup 8, global batch 8, GPU 3) completed for Kimi (`batch_kab1b` and `batch_kab2`):

|Pair|Order|base (`kimi_base`, m4, eager)|new (`kimi_compile_m8`, m8, compiled)|Ratio|Step-20 loss (base / new)|
|---|---|---:|---:|---:|---|
|kab1b|base -> new|3,924 tok/s (72.98 GiB)|9,073 tok/s (70.77 GiB)|2.31x|6.5242 / 6.5284|
|kab2|new -> base|3,954 tok/s (72.98 GiB)|9,100 tok/s (70.77 GiB)|2.30x|6.5255 / 6.5266|

For Inkling2, the 20-step `iab1` base run measured 4,591 tok/s (50.40 GiB, step-20 loss 7.0419), while its new half and the reversed `iab2` pair were interrupted before finishing. Prior 10-step runs on the same code measured 8,511 tok/s at micro 4 (43.31 GiB) and 8,773 tok/s at micro 8 (57.05 GiB) versus 4,595–4,611 tok/s on base (50.40 GiB).

## 7. What these cost now

With the three bugs fixed, remaining time is in the architectures themselves: for Kimi, compiled block fwd+bwd is 1,950 ms per 4×4096 microbatch (~85% in the 21 KDA blocks); for Inkling2, 48 checkpointed layer visits take 1,849 ms per 4×4096 microbatch.

## 8. Recommended launches

`configs/experiments/kimi_k31_4b_1p25bt_h100_v2.json` and
`configs/experiments/inkling2_mini_2b_1p25bt_h100_v2.json`. Same model, optimizer,
schedule, data, global batch 64 and one GPU as the launched ones.

|Config|Micro|Compile|Measured tok/s|Peak GiB|Est. 1.25B tokens|
|---|---:|---|---:|---:|---:|
|`configs/experiments/kimi_k31_4b_1p25bt_h100_v2.json`|8|true|9,087|70.8|~38.2 h|
|`configs/experiments/inkling2_mini_2b_1p25bt_h100_v2.json`|4|true|8,511|43.3|~40.8 h|

### One GPU each, or both GPUs on one run?

Not measured: this agent was limited to GPU 3. Reasoned:

- **Two runs side by side, one GPU each, is the plan.** Both finish in
  ~38 h and ~41 h, no communication, no new code path.
- **DDP dp=2 on one model** gives ~2x per-run speed at best (one all-reduce
  of 16 GiB of fp32 grads per optimizer step of ~29 s; the dense 0.6B DDP
  pair scales 1.9-2.0x here), so it finishes one run in half the time and
  the pair in the same total. It only wins if one result is wanted first.
  Per-GPU memory is unchanged (63.6 GiB of state per rank for Kimi).
- **FSDP dp_shard=2 on Kimi** halves the static memory (to ~32 GiB), which
  is the only way `checkpoint_kda` or micro 16 becomes usable. But block
  checkpointing gathers every block twice per microbatch, and November's
  best FSDP number was 4.8k tok/s per GPU at micro 8 with the fast MoE path
  already on; today's single GPU does 9.1k. Even granting FSDP the same
  compile gains (8,193 / 6,330 = 1.29x: 6.2k per GPU) and the full +27% the
  scan-only option showed under EP2 (7.9k per GPU), it stays below 9.1k per
  GPU. Not worth it for a model that fits on one card.

So: launch both v2 configs, Kimi on one GPU and Inkling on the other.

## For other owners

- `train/parallelize.py::compile`: a block that checkpoints its own layers
  (`InklingCore`, `looped.py`'s core) gets nothing from a compiled
  `forward`. A hook like `for unit in getattr(block, "compile_units",
  lambda: [block])()` would replace `InklingCore.adopt_compile` (which
  cannot see `compile_mode`) and fix the looped model, which has the same
  shape and was not measured here.
- `configs/kimi_k31_4b_climbmix*.json` still say `compile: false`. With the
  limit raised there is no reason to; not edited (not owned).
- `core/collective.py::all_to_all` (async uneven form, uncommitted in the
  main tree): unrelated to these runs. Neither config has an `ep` axis, and
  on one GPU dispatch is 0.3 ms of an 8.8 ms layer (`topk` 0.08 ms, stable
  argsort 0.10, bincount 0.05; the three grouped gemms are 4.8). B6 (EP host
  syncs) is not where the time was; nothing here duplicates the async work.
  One interaction: with fp32 weights Kimi used to send fp32 rows through
  the all-to-all (Inkling always sent bf16); after 5.1 they are bf16, half
  the bytes per dispatch, for whoever measures the async version on Kimi.
- Both configs warm up for 0.002 x 4769 = 10 steps. KIMI_MOE_H100.md found
  10 steps lets the routers collapse and 30 does not; here Kimi shows 32-35
  dead experts at steps 6-8 and Inkling's loss jumps 10.1 -> 11.5 at step 8
  (grad norm 3 -> 13-24). The v2 configs keep the launched schedule;
  `warmup_ratio: 0.0063` is the owner's call.

## Commands

```sh
CUDA_VISIBLE_DEVICES=2 uv run --no-sync -m torchure.train.train --config configs/experiments/kimi_k31_4b_1p25bt_h100_v2.json
CUDA_VISIBLE_DEVICES=3 uv run --no-sync -m torchure.train.train --config configs/experiments/inkling2_mini_2b_1p25bt_h100_v2.json
```
