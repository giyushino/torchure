# Training hot path, two H100 NVLs

Branch `perf/h100-training`, base `012b261`. Training only. No changes to
evaluation, defaults, checkpoint formats or dependencies. Keep a reference
path where a faster implementation would obscure the math. Require repeated
end-to-end measurements and compare loss and grad norm, not just kernel time.

|Training workload|Median aggregate tok/s|Decision|
|---|---:|---|
|Qwen3 0.6B CP2, 16k|2308 -> 19240|Keep `--flex-cp` opt-in|
|Qwen3 0.6B CP2, 4k|7839 -> 23213|Same flag|
|Kimi 4B EP2, 2k|2991 -> 3287|Keep simpler scan backward|
|Kimi 4B EP2, 2k, scan-only recomputation|3287 -> 4167|Existing option; costs 20.6 GiB extra|
|Expert dispatch metadata, Kimi and Inkling|Within noise|Reverted|
|Qwen3 0.6B DDP2, 4k|122619 vs 122491|Keep default SDPA selection|

## Setup

`nvidia-smi` before launch: 2 and 3 idle (4 MiB each), NV12 between them;
0 and 1 hosting vLLM, excluded. Temporary configs, logs and checkpoint root:
`d=/tmp/torchure-h100.iDoGzE`. Read the existing local ClimbMix token shards
without changing them. HF offline, seed and tokenizer from the base configs.
No evaluation, saves or wandb. First run: 16 steps, 6 warmup, log every 2.

|Run|Base config stem|Mesh|Micro x sequence|Global rows|Activation checkpointing|
|---|---|---|---|---|---|
|cp|qwen3_dense_climbmix|cp=2|1 x 4096|1|yes|
|ep|kimi_k31_4b_climbmix|ep=2|1 x 2048|2|yes|
|dense|qwen3_dense_climbmix|dp=2|4 x 4096|8|no|

All override `data.source` to the absolute `data/smoke_climbmix` path,
`optimizer.scheduler` to total_steps 42000 and warmup_ratio 0.01,
`checkpointing.dir` to `$d`, resume null and `wandb.enabled` false.
`--flex-cp` is a launch flag, not part of the saved config. Repeat it on
resume for the same kernel. Across all rows, hold other overrides fixed
within the comparison. The command measures training (forward, backward,
collectives, optimizer and input), not startup or a single kernel.

```sh
export CUDA_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export d=$(mktemp -d /tmp/torchure-h100.XXXXXX)
python - <<'PY'
import json, os
from pathlib import Path
d = Path(os.environ["d"])
for tag, model, mesh, micro, seq, ac in [
    ("cp", "qwen3_dense", {"cp":2}, 1, 4096, True),
    ("long", "qwen3_dense", {"cp":2}, 1, 16384, True),
    ("dense", "qwen3_dense", {"dp":2}, 4, 4096, False),
    ("ep", "kimi_k31_4b", {"ep":2}, 1, 2048, True),
    ("scan", "kimi_k31_4b", {"ep":2}, 1, 2048, False),
    ("ink", "inkling2_mini_2b", {"ep":2}, 1, 2048, True),
]:
    cfg = dict(base=str(Path(f"configs/{model}_climbmix.json").resolve()),
               mesh=mesh, activation_checkpointing=ac, log_every=2,
               data=dict(source=str(Path("data/smoke_climbmix").resolve()),
                         global_batch_size=micro*mesh.get("dp",mesh.get("ep",1)),
                         micro_batch_size=micro, seq_len=seq),
               checkpointing=dict(dir=str(d),resume=None),wandb=dict(enabled=False),
               optimizer=dict(scheduler=dict(total_steps=42000,warmup_ratio=0.01)))
    if tag == "ink": cfg["compile"] = False
    if tag == "scan": cfg["model"] = {"config":{"checkpoint_kda":True}}
    (d / f"{tag}.json").write_text(json.dumps(cfg))
PY
uv run --no-sync torchrun --standalone --nproc-per-node 2 -m torchure.train.train \
    --config "$d/cp.json" --steps 16 --warmup-steps 6
```

## CP: fused ring blocks (9dba47f)

`context_parallel.py:_block_attention` repeated KV heads and materialized
FP32 per-head scores and probabilities for every hop. Flash SDPA alone
does not expose gradients for the block log denominator. Compiled
FlexAttention with `AuxRequest(lse=True)` does. Only replace that function;
keep communication, mask semantics, autograd and merge explicit. Still
allocates boolean masks. Zero-visibility block rows have LSE -inf; the
query's own block always has at least one visible key.

Three fresh launches each, A then B. Same command above; B adds `--flex-cp`.
Steady tok/s (steps 7-16), peak allocated GiB on rank 0:

|Path|Rates|Median|Peak|
|---|---|---:|---:|
|reference|7879, 7839, 7780|7839|10.73|
|Flex|22573, 23213, 23353|23213|10.23|

2.96x here, not a comparison against non-CP training. Max printed loss
delta 0.0002, grad norm delta 0.054 over eight windows. Final loss 10.8049
both. Keep **opt-in**: different BF16 rounding and a compile cost. Not a
long-run convergence test. `uv run --no-sync torchrun --standalone
--nproc-per-node 2 tests/flex_cp.py` passed against full-sequence FP32
math SDPA for both ranks (relative L2 below 2% on output, dQ, dK, dV).
Covers GQA, contiguous, zigzag, sliding + document masking and noncausal.

**Long-context confirmation.** Changed only the sequence length to
16384 (`long.json`), ran `--steps 10 --warmup-steps 4` in BA AB order.
Reference 2310, 2306 tok/s, 39.61 GiB. Flex 19286, 19194 tok/s,
11.94 GiB. Median **2308 -> 19240 tok/s (8.34x)**, peak allocation
down 69.9%. Max logged loss and norm differences 0.0001 and 0.019;
last window 11.0872 both. These are short runs with CP=2 and one
sequence per step, not the four-rank FSDP+CP config. The boolean mask
is still quadratic; don't extrapolate to arbitrarily long contexts.

## Kimi: recurrence backward (9747dfa)

While tracing EP costs, found a larger issue in `_kda_scan` in
`models/kimi_k31/kimi_k31.py`. Indexing four tensors with `[:, :, c]`
inside the recurrent loop creates separate slice backwards, each scattering
into a full sequence-sized gradient. Unbind along the chunk axis once per
tensor. Autograd can assemble the gradients together. The last chunk needs
its incoming state, but no consumer reads its outgoing state; omit that
update. No custom backward or kernel, and no change to the recurrence.

Same launch as above with `ep.json`, same 16/6 steps and 3 fresh processes
per variant. Kimi 3.97B model, 32 chunks per layer, EP2, checkpointing.
Baseline `epA`: 2991, 2991, 2960 tok/s. Unbind `epK`: 3287, 3258, 3293.
**Median +9.9%**, 40.85 GiB both. Across the three baselines the largest
printed loss spread was 0.0006; vs a baseline run the new losses differed
by <=0.0005. MoE routes are not bitwise repeatable even on the old code.

`CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 uv run --no-sync tests/models.py`
passed the timestep oracle and gradient tests. Also compared pre/post scan
outputs and all five input gradients with `torch.testing.assert_close`
(rtol=atol=0): exact on CPU for lengths 1,64,65,150,2048 and on H100 under
BF16 autocast for 1 x 2048 x 16 x 128. Reproduction of the GPU comparison:

```sh
git archive 9dba47f torchure | tar -x -C "$d"
uv run --no-sync python - <<'PY'
import torch,importlib.util,os
from torchure.models.kimi_k31.kimi_k31 import _kda_scan
s=importlib.util.spec_from_file_location('orig',os.environ['d']+'/torchure/models/kimi_k31/kimi_k31.py')
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
torch.manual_seed(42)
q,k,v,g=[torch.randn(1,2048,16,128,device='cuda') for _ in range(4)]
b=torch.rand(1,2048,16,device='cuda')
args=[t.requires_grad_() for t in (q,torch.nn.functional.normalize(k,dim=-1),v,-g.abs(),b)]
def run(fn):
    with torch.autocast('cuda',dtype=torch.bfloat16): y=fn(*args)
    return y,torch.autograd.grad(y.sum(),args)
torch.testing.assert_close(run(old._kda_scan),run(_kda_scan),atol=0,rtol=0)
PY
```

## Kimi: existing scan-only checkpoint option

On `9747dfa`, compared `scan.json` to `ep.json`: set
`activation_checkpointing: false` and `model.config.checkpoint_kda: true`.
Backward now recomputes KDA but not the whole block, including MoE and its
all-to-alls. Rates 4155, 4167, 4182 tok/s, **+26.8%** vs the optimized
whole-block run, but peak increased from 40.85 to **61.45 GiB**. Max
loss/norm delta vs first optimized whole-block run 0.0005/0.004.
This is an existing configuration trade, not an additional code speedup.
Do not assume it fits at larger microbatches. No default change.

## EP: fewer host synchronizations (reverted)

Tested three related changes together: use sorted expert boundaries
(`searchsorted(..., arange(num_experts+1)).diff()`) instead of `bincount`,
stack the send/recv splits before the host transfer, and supply the known
arrival count to `repeat_interleave`. `tests/expert_parallel.py` passed.
No change to dispatch ordering or the grouped matrix operations.

|Model|Baseline tok/s|Candidate tok/s|Peak GiB|
|---|---|---|---:|
|Kimi with optimized scan|3287, 3258, 3293|3208, 3296, 3335|40.85|
|Inkling2 mini 2B|4173, 4323, 4441|4436, 4259, 4467|16.96|

Same 16/6 command. Kimi: `ep.json`. Inkling: `ink.json` substitutes
`inkling2_mini_2b_climbmix.json` as base and disables block compilation,
otherwise same overrides as EP. First Inkling launch failed before training
on a mistyped base filename; corrected it and ran AB BA AB. A selected
the archived source via `PYTHONSAFEPATH=1 PYTHONPATH="$d"` (the Kimi-only
change is immaterial here). Final Inkling loss ranges 10.6535-10.6566
vs 10.6535-10.6558. Median gains 0.3% and 2.6% respectively, both inside
run scatter. Do not claim a win or complicate the reference dispatch.

## Dense DDP: profile

```sh
uv run --no-sync torchrun --standalone --nproc-per-node 2 \
    -m torchure.profiling.overlap --config "$d/dense.json" \
    --warmup 6 --steps 3 --out "$d/profile.json"
```

261.1 ms/step on rank zero. Compute union 252.2 ms. NCCL 29.4 ms, of
which 25.4 ms hidden (86.5%). Only 4 ms exposed, 3.5 ms in the tail
bucket. No evidence to justify more complicated bucket scheduling. Profiler
initializes the process group without an explicit backend unlike train.py;
use it for attribution only, not timing comparisons. cuDNN attention
backward's main kernel alone was 55.4 ms, forward 19.5 ms. The trace
already has fused residual/norm, rotary and SiLU kernels. AdamW 4.8 ms.

Retested the attention backend choice from TORCHTITAN_COMPARE.md on
this PyTorch build. Default dense rates 122196, 122931, 122619 vs
122356, 122491, 122692 tok/s with cuDNN SDPA disabled. Both 32.59 GiB.
Max loss delta 0.0001, max grad norm delta 0.004 against the first
baseline. Within noise, keep defaults. Same launch, swapping the module
invocation for:

```sh
uv run --no-sync torchrun --standalone --nproc-per-node 2 \
    --no-python "$PWD/.venv/bin/python" -c \
    'import torch; torch.backends.cuda.enable_cudnn_sdp(False); from torchure.train.train import main; main()' \
    --config "$d/dense.json" --steps 16 --warmup-steps 6
```

## Final checks

- `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and all 22
  `uv run --no-sync tests/...` commands with their workflow arguments:
  passed. 32 distributed trainer resume comparisons reported 0.0000
  train/validation loss differences. No CUDA kernels ran in those tests.
- Two-device NCCL parity script passed separately, as did actual training
  launches with activation checkpointing and block compilation on Qwen3.
  No GPU FSDP+CP or PP+CP combination or long convergence run tested here.
- `uvx ruff@0.14.0 check .`, test-name coverage in the workflow, and
  `git diff --check 012b261` passed. GPUs 2/3 released (4 MiB each).
