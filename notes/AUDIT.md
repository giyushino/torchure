# Training stack audit

Base `5c4d486`, branch `audit/training-correctness`. Ranges refer to the
pre-fix files. Tests use the existing uv environment (torch 2.14.1+cu132).

|Severity|Status|Issue|
|---|---|---|
|High|Fixed|1. Reordered parameters silently receive another weight's Adam moments.|
|High|Fixed|2. A wrong HTTP block of the correct length passed validation.|
|High|Fixed|3. WSD with no decay crashed before the final save.|
|High|Fixed|4. A mix edit could run stale weights but checkpoint the new script.|
|High|Proposal|A. Changing block geometry silently changes an exact resume.|
|Medium|Fixed|8. Perplexity treated image velocity MSE as a token NLL bound.|
|Medium|Fixed|6. Invalid batch, step and retention counts escaped validation.|
|Medium|Fixed|5. TP rejected valid batch splits and disabled sequence parallelism.|
|Medium|Fixed|7. Diffusion sampling could rewrite the prompt and leave masks in output.|
|Medium|Fixed|9. Optimizer typos survived config loading until after model setup.|
|Medium|Unverified|B. GPU profiler uses implicit backend, unlike the repaired training entrypoint.|
|Medium|Decision|C. Changing scheduler class on resume can mix two schedules.|
|Medium|Deferred|D. Vocab-only TP still inherits requested SP shape constraints.|
|Unknown|Unmeasured|E. Expert dispatch, CP attention and shard-open costs need hardware data.|
|Low|Fixed|10. README omitted Inkling2, misstated GPU coverage and pointed to absent scripts.|

## 1. Optimizer identity on resume (checkpoint correctness, f04ceed)

`torchure/checkpoint/checkpointer.py:624-670`, `load_optimizer`. Comparing
the stage-change and ordinary paths showed only the former consulted names.
The latter used `idx: self._read_param_state(shards, meta, idx, params[idx], layout)`.
PyTorch restores by group position, so two equal-shaped layers exchanging
registration order pass shape checks while inheriting each other's history.
This is a latent compatibility bug, not evidence of drift on current configs.

Reuse the cross-stage name lookup on a mismatch, keeping positional restore
for matching order, old saves and callers without model/name information.
No new checkpoint fields or duplicate mapping implementation. Assumes the
same optimizer group semantics, as before.

`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/checkpointer.py` failed on
`('b.weight', 'exp_avg')` before; passed after. The regression steps AdamW
with distinct gradients, reverses two linear layers, and checks both moments
by name. Checkpoints are temporary.

## 2. Remote block identity (data correctness, 34ec66f)

`torchure/dataloader/shards.py:152-205`, `Reader._http_read`. Tracing
TokenSource.fetch and hf_import's safetensor spans to the shared reader
showed a 206 passed if `length is not None and len(body) != length` was
false. A cache returning bytes 0-15 for 16-31 thus supplied valid-looking
but unrelated training tokens or weights. A 200 was also read in full before
being rejected, potentially buffering an entire shard.

Check the returned Content-Range interval against offset and actual bytes,
and close ignored 200s before reading. Fail on contradictory metadata rather
than silently slicing; retain transient and short-body retries.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/mixture_loader.py` failed
before ("accepted a different block of the same length") using a local
server, passed after including 503 retries. `CUDA_VISIBLE_DEVICES=
OMP_NUM_THREADS=1 uv run --no-sync tests/data_sources.py` passed including
expired redirects. No live Hub test or memory/throughput claim.

## 3. Last scheduler step (training correctness, b576504)

`torchure/optimizer/scheduler.py:20-35`, WarmupStableDecayScheduler.get_lr.
Tracing Trainer.train_step showed `scheduler.step()` runs after the last
optimizer update but before the final checkpoint. With zero decay,
`elif step >= decay_phase_start:` first became true there and
`(step - decay_phase_start) / num_decay_steps` was 0/0. This can lose all
work since the previous save. Skip the decay branch for no decay rather
than inventing a one-step decay or disallowing a constant schedule.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/checkpointer.py` reproduced
ZeroDivisionError on step four before, passed after with rates
0.05/0.1/0.1/0.1 and next LR 0.1. Positive decay path unchanged.

## 4. Mix provenance (resume correctness, 2ec901c)

`torchure/dataloader/mixture.py:72-84,292-296`, load_mix and MixtureLoader.
`spec.loader.exec_module(module)` used the timestamp/size bytecode cache;
`self.mix_text = f.read()` separately recorded current source. On same-size
edits within a second, a fresh launch could plan the old mix yet record the
new schedule for exact resume. Reading twice also allowed changes in between.
Compile the one recorded string in the existing module namespace instead
of invalidating global caches. Mix scripts remain trusted Python.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/mixture_loader.py` failed
before on the second same-mtime edit (web weight 1 -> 3 with code weight 1);
passed after, including expected normalized shares 0.5 then 0.75 and the
uninterrupted-vs-resumed comparison.

## 5. TP shape checks (config correctness, 647442a)

`torchure/config.py:314-317,334-340`, validate. Compared against
Trainer._wire_shape and TP._seq_dim. `if config["tp"]["sequence_parallel"]
and cp == 1:` demanded an even sequence on TP=2 even when splitting the
batch, while `if config["tp"]["sp_dim"] == "batch":` demanded an even
batch when nothing was split. Check just the configured axis when enabled,
using the local length after CP rather than two separate sequence checks.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/config.py` rejected length 15
with two rows before; now accepts, still rejects one row, and accepts that
row with SP off. Added this standalone script to CI.

## 6. Integer counts (config correctness, f8580c8)

`torchure/config.py:242-280`, _check_values. `global_batch_size %
micro_batch_size` ran before checking the divisor. `keep_last_n >= 1`
accepted 1.5 until slicing during pruning, and `isinstance(..., int)`
accepted booleans as mesh sizes or resume steps. Zero log/save intervals
would fail in _run_steps after the first update. Check these integer domains
centrally before use rather than clamp, retaining null sentinels and step 0.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/config.py` raised
ZeroDivisionError before; now all ten invalid examples raise ConfigError
with the key. All 26 tracked configs also passed:

```sh
CUDA_VISIBLE_DEVICES= uv run --no-sync python -c 'import math,sys; from torchure.config import load_config, validate; configs=[load_config(p) for p in sys.argv[1:]]; [validate(c,math.prod(c["mesh"].values())) for c in configs]; print(len(configs))' $(git ls-files 'configs/*.json')
```

## 7. Fixed prompt (inference correctness, 8e8cae6)

`torchure/inference/diffusion_generate.py:29-57`, diffusion_generate.
The test claimed prompt preservation but counted masks only.
`masked = x == mask_id; left = int(masked[0].sum())` included all prompt
tokens and assumed identical prompt mask counts. A confident prediction on
a literal mask in row two stole a reveal from the suffix. Exclude the prefix
and count down from gen_len, since every step reveals exactly k suffix tokens.
This preserves the shape of random draws rather than resampling only the
suffix. Reject zero steps rather than return an unfilled sequence.
`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --no-sync python -c 'import runpy; runpy.run_path("tests/experimental_archs.py")["test_diffusion_generate"]()'`
failed on the second forward's prompt equality before, passed after including
uneven 5/2 reveal and ordinary stochastic sampling (CPU RMSNorm warning).

## 8. Meaning of perplexity (evaluation correctness, 7944455)

`torchure/inference/eval_ppl.py:37-54,79-81`, main. `bound =
config["objective"]["name"] != "AR"` would exponentiate even
FlowMatchingObjective's `F.mse_loss(pred.float(), velocity)` as an upper
bound. The image objective has no such interpretation. Allow only AR and
masked diffusion, reject empty requests (previously exp(0)=1), and do so
before loading weights. Keep image evaluation in Trainer.evaluate as MSE
rather than invent an alternative score.
`CUDA_VISIBLE_DEVICES= uv run --no-sync python -c 'import runpy; runpy.run_path("tests/experimental_archs.py")["test_flow_has_no_perplexity"]()'`
failed before by reaching the mocked model loader for the DiT config;
passed after with a specific error and no load. The bogus formula is from
code inspection, not a real checkpoint run.

## 9. Optimizer options (startup validation, 3c87627)

`torchure/config.py:203-239`, load_config. Registry checks went from
objective straight to `scheduler = config["optimizer"]["scheduler"]`.
Trainer builds the model before `OPTIMIZER_REGISTRY[optim_name](param_groups,
**cfg)`, so misspellings paid for setup then failed with KeyError or
TypeError. Use the existing signature validator with a placeholder for the
trainer's positional params, rejecting a duplicate `params`; no second
hand-maintained list of AdamW and SGD keywords.
`CUDA_VISIBLE_DEVICES= uv run --no-sync tests/config.py` accepted `adamww`
before; now rejects it, `weigth_decay` and user-supplied params. Repeated
the exact tracked-config command in issue 6; all 26 still load and validate.

## 10. Reproducibility pointers (documentation, 984452e)

README.md:23-26,112-146,181-212. `pipeline parallel are tested on CPU only`
contradicted notes/CHANGES.md:462-510; `Run with scripts/modal_launch.py`
and `readme_old.md` led nowhere (`git ls-files 'scripts/*'` empty).
Compared MODEL_REGISTRY with Inkling2.tp_plan/cp_plan/pp_plan/ep_plan at
638-676. Documented vocab-only TP, added the tracked config, distinguished
tiny GPU correctness from full-config performance, and pointed to the
actual archive rather than recreating an unverified launcher.
`test -f notes/OLD_README.md && test -f configs/inkling2_mini_2b_climbmix.json && ! rg 'scripts/|readme_old|tested on CPU only' README.md && git diff --check`
passed. GPU results are historical, not rerun here.

## Findings not fixed

**A. Exact data replay.** `torchure/dataloader/mixture.py:158-230,457-494`.
`_shape()` checks `dp_size, global_batch_size, micro_batch_size, seq_len`,
but `(epoch, window, pos)` only identifies a row for the original block
partition and window size. Changing just window_blocks from 2 to 3 loaded
without an error and returned first tokens `[100004949,100005013]` instead
of `[100000816,100000864]`. This can repeat or skip training examples.
Reproduction (synthetic local shards):

```sh
CUDA_VISIBLE_DEVICES= uv run --no-sync python - <<'PY'
import runpy,tempfile,torch
f=runpy.run_path('tests/mixture_loader.py')
with tempfile.TemporaryDirectory() as tmp:
    src=f['make_sources'](tmp)
    cfg=f['data_cfg'](None, source=src['web'])
    a=f['MixtureLoader'](cfg,0,1,20)
    b=f['MixtureLoader'](cfg|{'window_blocks':3},0,1,20)
    next(a); b.load_state_dict(a.state_dict()); print('first tokens',next(a)['input_ids'][:,0],next(b)['input_ids'][:,0]); a.close(); b.close()
PY
```

Keep geometry and source contents fixed for exact resume today. Propose
recording effective per-source window size and a block-manifest fingerprint,
checking retained sources only, with a legacy fallback. Comparing just the
trainer configs misses source overrides, standalone loaders and changed
manifests. Needs a format decision, including how to handle edited mixes.

**B. Profiling.** `torchure/profiling/overlap.py:143-156` still uses
`dist.init_process_group(timeout=...)` without an explicit backend.
`torchure/train/train.py:71-78` now names NCCL. The December 8 CHANGES
entry traces the implicit backend to CPU p2p fallback for CP/PP on this
torch version. Likely affects capture too; not reproduced under CUDA, so
left alone. Verify on two idle GPUs with a temporary output and checkpoint
root before aligning capture with the training backend.

**C. Schedule migration.** `torchure/train/trainer.py:774-801` uses
`self.checkpointer.load_scheduler(self.scheduler, step)` when resume_scheduler
is true. Loading state updates fields, not the object's Python class. A WSD
save into a cosine config can combine saved LR/step with cosine get_lr.
This is a code-path inference, not a measured run. Use `resume_scheduler:
false` for deliberate switches. Decide whether to reject class changes
otherwise or rebuild the old class. Either changes existing resume behavior.

**D. Vocab-only TP.** `torchure/train/trainer.py:448-456` disables SP for
plans without regions (Kimi and Inkling2), after config.validate checks
the requested split. Thus odd lengths can still be rejected with default
SP for such a plan. Set `tp.sequence_parallel: false` for those models.
Deferred rather than duplicating a model-name list in config or moving
validation past model construction; a model capability flag would solve it.

**E. Performance leads, not findings of speedup.**

- `torchure/parallelism/expert_parallel.py:143-155` converts send and receive
  counts separately with `.tolist()` and calls repeat_interleave without
  output_size. Try a single host transfer and `sum(recv)` as output_size;
  extra stacking or a larger transfer could offset any saved sync.
- `torchure/parallelism/context_parallel.py:132-151,275-319` expands GQA
  K/V and makes fp32 per-hop score blocks. A fused alternative must still
  return the per-block log normalizer, handle fully masked queries, and
  preserve the ring's overlap. Do not substitute ordinary SDPA blindly.
- `torchure/checkpoint/checkpointer.py:449-465` mmaps all saved shards on
  each reader even for small intersections. This isn't equivalent to reading
  all payload bytes. Measure metadata latency on the target shared filesystem
  first; a lazy index adds complexity to legacy and cross-stage loads.

## Decisions

- Prioritized silent state/data errors over refactoring. No runtime dependency,
  checkpoint schema, training default or loss-kernel change. Retained legacy
  positional optimizer loading where names are unavailable. Issue 1 doesn't
  reconstruct already-corrupted optimizer histories.
- `nvidia-smi` initially showed jobs on all four H100 NVLs. A later query
  briefly showed 0 and 1 empty, but the immediate preflight showed SGLang
  at ~78.6 GB on each and vLLM on 2 and 3. No GPU work launched, including
  non-CI fused CE. No performance-only patches or claims of speedup, peak
  memory improvement or GPU numerical equivalence. No live Hub, wandb or
  multi-node jobs. Used existing uv environment with `--no-sync` as in CI
  to preserve installed extras. Kept temporary outputs outside the project.
- Logged fix hashes in one separate documentation commit so each fix has
  its own stable hash. The four pre-existing untracked configs and original
  prompt are not part of the branch.

## Investigated and retained

- Trainer._resume restores both the loader cursor and CUDAPrefetcher's held
  batch. The old DEV_LOG warning about skipping a batch predates that fix.
  The credit saved mid-step is intentionally the pre-plan value.
- Checkpoint publication uses attempt-local markers and atomic rename; the
  legacy flat path is fallback only. `_read` intersects boxes and zero-pads
  empty ranks. CPU sharded tests passed including padded FSDP3 to/from TP.
- DDP flushes outstanding buckets in fixed order, substituting zero for
  rank-local missing grads. FSDP drains before publishing gradients and
  prepares kept units for pipelined backward. Missing-grad and composition
  tests passed. EP's division follows the exchange's sum, not an extra DP
  average. PP shared weights count once in norm computation.
- Eval calls the no-grad loss path, not the training grad stash. Training
  eval restores RNG; Kimi and Inkling2 gate load updates on grad mode.
  Text label aliasing avoids an extra copy. Kept image process workers,
  per-block compile, and in-place fused backward for the measured reasons
  in DEEP_DIVE sections 5/8, CHANGES and DEV_LOG. Historical notes are
  evidence of past experiments, not current benchmarks.

## Final verification

All 22 CI scripts passed on the final code at `984452e` (only this log
added afterward). Local CPU/gloo, not a hosted Actions run. Commands below
shown serially for replay; ran independent jobs in parallel with distinct
MASTER_PORT values for fixed-port suites. Per-script logs in temporary
`/tmp/torchure-audit.rWrLj8/` during the audit.

```sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync tests/config.py
uv run --no-sync tests/placement.py
uv run --no-sync tests/collective.py --world-size 4
uv run --no-sync tests/dtensor.py --world-size 4
uv run --no-sync tests/mixture_loader.py
uv run --no-sync tests/data_sources.py
uv run --no-sync tests/doc_mask.py
uv run --no-sync tests/checkpointer.py
uv run --no-sync tests/sharded_checkpoint.py
uv run --no-sync tests/data_parallel.py --world-size 4
uv run --no-sync tests/grad_helper.py --world-size 2
uv run --no-sync tests/fsdp2.py --world-size 4
uv run --no-sync tests/tensor_parallel.py
uv run --no-sync tests/missing_grads.py --world-size 4
uv run --no-sync tests/expert_parallel.py
uv run --no-sync tests/models.py
uv run --no-sync tests/experimental_archs.py
uv run --no-sync tests/hf_import.py --repo none
uv run --no-sync tests/context_parallel.py
uv run --no-sync tests/pipeline_parallel.py
uv run --no-sync tests/sigterm.py
uv run --no-sync tests/trainer.py
uvx ruff@0.14.0 check .
for f in tests/*.py; do rg -qF "$f" .github/workflows/ci.yml || exit 1; done
```

Ruff and CI file coverage passed. All 32 trainer layout comparisons
reported max train and validation loss differences of 0.0000 after DDP
resume, including 16 ranks with PP x FSDP x CP x TP and document masking.
This is four-decimal log parity, not bitwise equality. SIGTERM on rank 1
saved step 6 on both ranks and resumed with 0.0000 maximum logged loss
difference. The local HF test matched 35 tensors and zero max logit
difference for both one and four files. These tests do not establish
anything about GPU throughput.
