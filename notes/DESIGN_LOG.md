# Design and performance work log

Follow-up to AUDIT.md, from `81a047d` on `audit/design-and-performance`.
Keep checkpoints, default training semantics and runtime dependencies intact.
Use the original scripts as reference implementations. Unless otherwise noted,
commands run from the repository root with `CUDA_VISIBLE_DEVICES=` and
`uv run --no-sync` in the existing environment.

|Priority|Area|Result|
|---|---|---|
|High|Resume and checkpoint costs|Layout extraction + selective mmap; 9.38x on one synthetic local shard load, not a job restart|
|High|Model/mesh contract|Effective SP resolved consistently; incompatible model axes fail early|
|High|Trainer responsibilities|Parallel setup, sync and clipping extracted; no callback framework|
|High|Dense models|One shared decoder, explicit per-block layouts; CPU forward and gradients match base|
|High|Replay geometry|Format proposal only; same-geometry replay tested across epochs|
|Medium|Input pipeline|Single-source planner bypass measured; separate packing experiment reverted|
|Medium|Inference|Opt-in KV cache, 5.86-6.30x on tiny CPU greedy decoding fixtures|
|Medium|Benchmarking|Paired manifest and CP/PP smoke tool, exercised with gloo|
|Medium|CP, EP and FSDP|CPU probes and code review; CUDA performance work deferred|
|Medium|Fusion, graphs, staging and startup|Candidate costs identified, no unverified hot-path rewrite|

## Initial inventory

- `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`
  showed 89,080 / 89,120 / 51,327 / 45,345 MiB in use. No GPU is dedicated
  to this audit. Do not infer GPU performance from CPU results.
- `tests/bench_compare.py` compares loaders, not training runs. The trainer
  reports warmup-filtered throughput but has no run manifest. `tests/trainer.py`
  already builds a network-free corpus and tokenizer but forces CPU/gloo.
- Model plans, Trainer setup/sync, checkpoint layout math, replay, input
  staging, communication, attention, compilation, startup and decoding are
  separate review targets. Prefer boundaries around actual duplication over
  a new framework. Record changes and deferrals below as work proceeds.

## 1. Benchmark manifest and smoke launcher (4942f53)

`tests/bench_train.py` drives the production `--steps` path rather than
implementing another timer. Previously only `steady tps (steps ...): ...`
and console log windows survived. Save actual configs (fresh temporary run),
git and hardware context, rank-zero peak, window losses, rates, sample SD
and median paired ratio. Reject inconsistent windows. Reuse the trainer
fixture for a four-step, two-rank CP layout and PP schedule parity check.
Smoke compares within pairs, not across different initializations. The
0.02 loss tolerance is a smoke threshold, not a precision guarantee.

Ran with `OMP_NUM_THREADS=1`, `d=/tmp/torchure-design.rKBcdr`:

```sh
uv run --no-sync tests/bench_train.py --smoke --out "$d/smoke2.json"
uv run --no-sync python -c 'import json,runpy,sys; d=sys.argv[1]; cfg=runpy.run_path("tests/trainer.py")["write_inputs"](d); json.dump(dict(cfg,mesh={"dp":1}),open(d+"/tiny.json","w"))' "$d"
uv run --no-sync tests/bench_train.py --config "$d/tiny.json" --compare "$d/tiny.json" --steps 4 --warmup 1 --repeats 2 --out "$d/ab.json"
```

CPU smoke deltas 0.0000 for both pairs. Identical A/A inputs: median
17,978.5 vs 18,024 tok/s, SD 47.4 vs 22.6, ratio 1.0025, delta 0.0000.
This exercises the harness under concurrent load, not a performance claim.
Run `CUDA_VISIBLE_DEVICES=0,1` only when both are idle for NCCL coverage.

## 2. Model capabilities (49fc32e)

`config.validate:302-365` used `if tp > 1 and config["tp"]["sequence_parallel"]`
even though `Trainer._tensor_parallelize` later disabled SP for empty regions.
The new tests failed before with `15 divisible by tp 2`. Declare supported
axes on the model classes (including explicit overrides on the Qwen vision
subclasses). A single model method resolves requested vs effective SP;
no duplicate config flags or name switch. Retain the plan methods for
runtime details. This closes item D of AUDIT.md.

`uv run --no-sync tests/config.py` passed after, including negative checks
for dense EP, VLM TP, Inkling CP and DiT PP. All 26 tracked configs passed
`load_config` and `validate` at the product of their mesh sizes (command in
AUDIT.md issue 6).

## 3. Trainer and gradient composition (35b353a)

`train/trainer.py:92-109,272-508,802-812,913-931` mixed model setup with
the lifecycle and repeated strategy knowledge at the update boundary.
Moved setup and layout-aware gradient operations to `train/parallelize.py`.
`self.parallel.sync(); ... self.pp.sync(); ... self.tp.sync(); ... self.ep.sync()`
is now one explicit `finish_backward` in that same order. Clipping still
follows token correction. The loop owns loss normalization, optimizer,
evaluation and checkpoints. No extra dispatch inside transformer blocks.
Internal users now access the DP engine as `trainer.parallel.dp` and peers
as `trainer.parallel.tp` etc. Updated the synthetic caption trainer fixture.
`OMP_NUM_THREADS=1 uv run --no-sync tests/experimental_archs.py` passed
including caption gradient accumulation and `uvx ruff@0.14.0 check .`
passed. Full trainer matrix reserved for the combined final state.

## 4. Dense execution and layout (1690859)

Qwen3:212-316, Llama3:164-250 and OLMo3:276-372 repeated the projection
lists (`plan["column"] += [ ... ]`), pipeline cuts and block execution.
`models/dense.py` now holds the common forward, TP and PP plans. A block
declares its attention, FFN and two kinds of norm ownership in `BlockLayout`;
no new parameter or wrapper module. This keeps state keys and module order
intact. LoopedQwen3 still overrides execution and OLMo3 still builds its own
window masks. Did not unify pre/post-norm math or introduce model flags.

`OMP_NUM_THREADS=1 uv run --no-sync tests/models.py` and `tests/doc_mask.py`
passed (packed-vs-separate max differences <= 1.10e-6). Repeated the smoke
command with `--out "$d/dense.json"`; both layout deltas still 0.0000.

## 5. Checkpoint layout (37ee5e2)

Moved `checkpointer.py:70-218` including `_read` to `checkpoint/layout.py`
as `read_tensor`, taking a sequence rather than requiring an eager list.
Keep `ShardLayout` and `UNSHARDED` importable from checkpointer. Publication,
legacy adapters and serialization stay together; there is no alternate
storage backend to justify another abstraction. Added 200 seeded trials in
`tests/checkpointer.py` with random cuts, replicas, ragged dimensions and
entirely padded cells; oracle uses actual cat/chunk, not `_box`. Existing
distributed tests cover concrete multi-axis model and optimizer layouts.
`uv run --no-sync tests/checkpointer.py` passed.

## 6. Selective shard loading (93c0a9a)

`Checkpointer._load_shards:298-314` used `shards = [self._load(...) for k
in range(count)]`. mmap avoids copying all payload bytes but torch.load still
decodes every file's metadata. On modern sharded-to-sharded loads, open
shard zero for keys and cache subsequent files on first box intersection.
Check the directory listing for missing names first. This isn't validation
of unrelated payloads. Legacy shape discovery and full exports remain eager.
`uv run --no-sync tests/checkpointer.py` failed before on the eight-file
open-count check; passed after with only files 0 and 7 opened for rank 7.

Local temporary files, warm page cache, 32 shards, 12 weights per shard,
one reader, two warmups and 15 alternating pairs. First prototype: local
26.62 -> 2.83 ms, but export 29.87 -> 31.14 ms (paired ratio IQR
0.951-0.971). Rejected lazy export. Final **local 26.96 -> 2.88 ms**
(9.38x, paired ratio IQR 9.19-9.54), **export 29.58 -> 29.59 ms**
(1.00x, IQR 0.992-1.006). Bitwise-equal weights. Not an end-to-end
resume, optimizer timing, cold disk, multi-node or throughput claim.

```sh
d=/tmp/torchure-design.rKBcdr
git show 37ee5e2:torchure/checkpoint/checkpointer.py > "$d/eager.py"
PYTHONPATH="$d:tests" OMP_NUM_THREADS=1 taskset -c 25 uv run --no-sync python - <<'PY'
import tempfile,torch,eager
from bench_eval_input import measure
from torchure.checkpoint.checkpointer import Checkpointer,ShardLayout
with tempfile.TemporaryDirectory() as root:
    new,old=Checkpointer(root),eager.Checkpointer(root)
    m=torch.nn.Sequential(*[torch.nn.Linear(64,64,bias=False) for _ in range(12)])
    for i in range(32):
        for p in m.parameters(): p.data.fill_(i)
        layout=ShardLayout((32,),(i,),{id(p):((0,0),) for p in m.parameters()},{id(p):(2048,64) for p in m.parameters()})
        new.save_model(m,1,layout)
    new.commit(1)
    for name,target,l in [('local',m,layout),('export',torch.nn.Sequential(*[torch.nn.Linear(64,2048,bias=False) for _ in range(12)]),ShardLayout())]:
        def load(c): c.load_model(target,1,l)
        load(old); expected=[p.clone() for p in target.parameters()]; load(new)
        assert all(torch.equal(p,q) for p,q in zip(expected,target.parameters(),strict=True))
        measure(name,lambda:load(old),lambda:load(new),False,15)
PY
```

## 7. Opt-in KV cache (5fca280)

`inference/chat.py:29-35` called `model(input_ids)` on the entire growing
prefix, projecting every position to vocab. `--kv-cache` selects a fresh
`CachedDecoder` for each prompt. It reuses the models' QKV projection math,
stores already-rotated keys and values by KV head and projects only the
last position. The one-query decode attends to the whole filled prefix,
not SDPA's upper-left causal triangle. No persistent model state or new
training argument. The cache reserves capacity up front; unsupported
architectures (including looped), document masking, padding and multiple
new tokens after prefill are outside this path. Default chat stays unchanged.

`OMP_NUM_THREADS=1 uv run --no-sync tests/models.py` passed cached vs full
logits (atol/rtol 1e-5), greedy ids, two rows, prefix lengths 1 and 7 and
capacity checks. Local CPU float32, batch 1, prompt 128, 32 generated,
4 layers, 9 alternating pairs after two warmups, prefill included:

|Model|Before -> cached median ms|Paired speedup IQR|
|---|---|---|
|Qwen3 full|202.72 -> 34.58|5.79-5.91x|
|Qwen3 baseline projecting last token only|147.21 -> 34.50|4.25-4.28x|
|Llama3 full|195.47 -> 31.02|6.29-6.43x|
|Llama3 baseline projecting last token only|140.16 -> 30.41|4.59-4.61x|

All greedy continuations identical for these fixtures. Not GPU timings,
not training throughput; BF16 rounding can affect sampled continuations.

```sh
PYTHONPATH=tests OMP_NUM_THREADS=1 taskset -c 25 uv run --no-sync python - <<'PY'
import torch
from bench_eval_input import measure
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.models.llama3.llama3 import Llama3
from torchure.inference.kv_cache import CachedDecoder
@torch.no_grad()
def run(mode):
    ids=prompt; cache=CachedDecoder(m,160) if mode=='cache' else None
    for i in range(32):
        if cache: logits=cache(ids[:,cache.length:])
        elif mode=='last': logits=m.lm_head(m(ids,return_final_hidden=True)[:,-1])
        else: logits=m(ids)[:,-1]
        ids=torch.cat([ids,logits.argmax(-1,keepdim=True)],1)
    return ids
for cls in [Qwen3,Llama3]:
    torch.manual_seed(42)
    m=cls(4,4,2,128,vocab_size=4096,ffn_dim=384,**({'head_dim':32} if cls is Qwen3 else {})).eval();m.init_weights()
    prompt=torch.randint(0,4096,(1,128))
    assert torch.equal(run('full'),run('cache')) and torch.equal(run('last'),run('cache'))
    for mode in ['full','last']: measure(cls.__name__+mode,lambda:run(mode),lambda:run('cache'),False,9)
PY
```

## 8. Single-source scheduling (33c7030)

`MixtureLoader.__next__:416-421` always ran `labels = self._plan(step)`,
including normalization, rounding, a fresh RNG and permutation of identical
zeros for a plain dataset. Directly take rows from that stream. Retain the
planner for **every** Python mix, including dynamic one-source scripts. No
shared buffers or changed row ordering. `tests/data_sources.py` and
`tests/mixture_loader.py` passed, including two ranks, five resume points
each, 120 batches per rank against a full planner with the same stream key.

Local synthetic uint32 file, 15 alternating pairs of 200 `next()` calls
after warmup, CPU only. Median microseconds and paired ratio IQR:

|Micro x length|Global|Old -> direct|IQR|
|---|---:|---:|---:|
|4 x 4096|4|76.1 -> 18.5|4.05-4.42x|
|4 x 4096|64|22.5 -> 18.0|1.15-1.39x|
|64 x 128|64|174.9 -> 118.5|1.43-1.51x|

The cost is per *global step*, hence the smaller benefit with accumulation.
Matched 200 batches bitwise per shape and final checkpoint states. This
does not predict GPU throughput or performance for network-bound sources.

```sh
git show 5fca280:torchure/dataloader/mixture.py > "$d/stacked.py"
PYTHONPATH="$d:tests" OMP_NUM_THREADS=1 taskset -c 25-27 uv run --no-sync python - <<'PY'
import tempfile,numpy as np,torch,stacked
from bench_eval_input import measure
from mixture_loader import make_source,data_cfg,MixtureLoader
with tempfile.TemporaryDirectory() as root:
    src=root+'/tokens';make_source(src,1,[2**23])
    for b,s,g in [(4,4096,4),(4,4096,64),(64,128,64)]:
        cfg=data_cfg(None,source=src,seq_len=s,block_mb=2,global_batch_size=g,micro_batch_size=b)
        a,z=[cls(cfg,0,1,10000) for cls in (stacked.MixtureLoader,MixtureLoader)]
        for i in range(200): assert torch.equal(next(a)['input_ids'],next(z)['input_ids'])
        assert a.state_dict()==z.state_dict()
        measure(f'{b}x{s} global {g}',lambda:next(a),lambda:next(z),False,15,200)
        assert a.state_dict()==z.state_dict();a.close();z.close()
PY
```

## Experiments and decisions not shipped

**Packing / prefetch.** `mixture.py:424-439` already stacks directly into
the destination tensor. An isolated direct row loop beat `np.stack` but
needs a shape guard to avoid silent singleton broadcasting. Tested the
guarded loop (`dest = out.numpy(); for i, row in enumerate(rows): assert
row[key].shape == first.shape; dest[i] = row[key]`) with section 8's exact
script substituting `33c7030` for `5fca280` and `planned` for `stacked`.
In table order: 17.6 -> 16.1 us (IQR 1.028-1.207x), 17.8 -> 16.4 us
(0.987-1.173x), 116.2 -> 109.0 us (1.023-1.089x). Reverted: noise overlaps
parity for accumulation and there is no clear win for the additional
shape logic. A pool of reusable pinned buffers would also need a lifetime
contract for async copies and held batches. Keep the existing prefetcher.

**Loader replay.** See AUDIT.md A for a concrete counterexample.
`(epoch, window, pos)` is not a dataset identity. A config-only comparison
cannot see a changed file listing or a source override. Proposed next step:
version the saved stream entries with actual block/window geometry and
a manifest fingerprint. Match retained sources by name and distinguish a
changed schedule from changed data. Old saves must remain readable. Not
implemented under the no-format-change constraint. Keep block size, windows,
and source contents fixed today. Also stress-tested allocation with seed 42,
3 source counts (8,16,64), totals (1,4,64), 10,000 Dirichlet(0.15) vectors
each: no negative counts or incorrect totals.

**CP.** `context_parallel.py:132-154,292-321` needs the block output *and*
the differentiable log denominator. A 16-head, batch-one, 8192-square fp32
score block alone is 4 GiB by shape, not measured peak. Tried PyTorch
FlexAttention on CPU with `AuxRequest(lse=True)` and GQA: valid-row LSE
max error 2.39e-7, output max error 3.58e-7. Fully masked rows give
`-inf` instead of the reference's finite sentinel. Adding `requires_grad=True`
to the random inputs failed with `NotImplementedError: FlexAttention does
not support backward on CPU`. This is an unfused forward probe, not proof
of a usable ring kernel. Retain reference; next verify LSE gradients,
masked blocks and overlap on GPU.

```sh
OMP_NUM_THREADS=1 uv run --no-sync python - <<'PY'
import torch
from torch.nn.attention.flex_attention import flex_attention,AuxRequest
from torchure.parallelism.context_parallel import _block_attention
torch.manual_seed(42)
q,k,v=[torch.randn(1,h,32,16) for h in (4,2,2)]
for off in [0,8,32]:
    def causal(score,b,h,i,j): return torch.where(i>=j+off,score,-float('inf'))
    ref,lse=_block_attention(q,k,v,torch.ones(32,32,dtype=torch.bool).tril(-off))
    out,aux=flex_attention(q,k,v,score_mod=causal,enable_gqa=True,return_aux=AuxRequest(lse=True))
    print(off,'masked',aux.lse.isneginf().sum().item(),'out diff',(ref-out).abs().max().item(),'lse diff',(lse-aux.lse).abs().masked_fill(aux.lse.isneginf(),0).max().item())
PY
```

**EP and synchronization.** `expert_parallel.py:143-155` has two `.tolist()`
sites plus a dynamic repeat. Stacking the splits and providing the known
output size produced identical integer schedules in 126 CPU cases including
empty destinations. That says nothing about the cost of stack vs a CUDA
sync. Don't cache dynamic counts or remove stable sorting on this evidence.
Trainer metric `.item()` calls are at log boundaries. The separate SIGTERM
vote is intentional, not a disposable synchronization.

```sh
OMP_NUM_THREADS=1 uv run --no-sync python - <<'PY'
import torch
torch.manual_seed(42)
n=0
for size in (2,4,8):
    for per in (1,8,32):
        for high in (1,2,256):
            table=torch.randint(high,(size,size*per))
            for me in range(size):
                mine=table[:,me*per:(me+1)*per]
                send=table[me].view(size,per).sum(1); recv=mine.sum(1)
                a,b=torch.stack((send,recv)).tolist()
                assert (a,b)==(send.tolist(),recv.tolist())
                exp=torch.arange(per).repeat(size); counts=mine.flatten()
                assert torch.equal(exp.repeat_interleave(counts),exp.repeat_interleave(counts,output_size=sum(b)))
                n+=1
print(n,'split/dispatch parity cases')
PY
```

**FSDP and startup.** `fsdp2.py:365-385,530-550` does issue per-parameter
collectives. A flat gather receives rank-major chunks, not parameter-major
weights; unpacking, padding, mixed reductions and tied weights matter.
Measure exposed waits first: notes/FSDP2_H100.md already shows benefits
from prefetching. For mesh startup, counted `new_group` calls vs distinct
ordered member tuples with rank 0 mocked in `build_mesh`: DP8 10 vs 9,
DP8 x TP2 28 vs 26, replicate2 x shard4 7 vs 7, DP2 x EP2 13 vs 9,
DP2 x CP2 x TP2 x PP2 68 vs 52. Identical members do not imply equivalent
ordering or concurrency on one communicator. No change without NCCL timing.

**Compile, fusion and CUDA graphs.** Kept per-block compile and separate
eager hooks. Compared against the pre-pass classes with full-graph Dynamo
capture for each block. Exact fp32 CPU state, logits and parameter gradients
for all three. This checks graph breaks, not generated Inductor kernels.
Inspect generated GPU kernels before adding residual/RMSNorm or SwiGLU
fusion. CUDA graph capture needs stable input storage, not just a fixed
shape; the prefetcher returns new tensors, FSDP resizes gathered storage,
and MoE split sizes are host-visible. Try dense DDP first on idle hardware.

```sh
for m in qwen3 llama3 olmo3; do git show 81a047d:torchure/models/$m/$m.py > "$d/old_$m.py"; done
PYTHONPATH="$d" OMP_NUM_THREADS=1 taskset -c 29 uv run --no-sync python - <<'PY'
import torch,old_llama3,old_olmo3,old_qwen3
from torchure.models.llama3.llama3 import Llama3
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.models.olmo3.olmo3 import Olmo3
for a,b,extra in [(old_qwen3.Qwen3,Qwen3,dict(head_dim=16)),(old_llama3.Llama3,Llama3,{}),(old_olmo3.Olmo3,Olmo3,dict(head_dim=16,sliding_window=4))]:
    cfg=dict(num_layers=4,emb_dim=64,num_heads=4,num_kv_heads=2,ffn_dim=128,vocab_size=128,**extra)
    torch.manual_seed(256); ids=torch.randint(0,128,(2,23)); results=[]
    for cls in [a,b]:
        torch.manual_seed(9); m=cls(**cfg);m.init_weights()
        for block in m.blocks: block.forward=torch.compile(block.forward,fullgraph=True,backend='eager')
        y=m(ids); y.square().mean().backward(); results.append((m.state_dict(),y,{k:p.grad for k,p in m.named_parameters()}))
    torch.testing.assert_close(*results,rtol=0,atol=0); print(b.__name__,'exact state/logits/grads, fullgraph eager')
PY
```

## Final verification

At `33c7030` (only documentation after this), ran the full 22-script
CI list with `CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.
Exact individual `uv run --no-sync` commands and arguments are unchanged
from [AUDIT.md](AUDIT.md#final-verification). Extracted from the workflow
with `run: (uv run --no-sync tests/[^\n]+)`; ran trainer separately and
up to six other suites at once with distinct ports. **22/22 passed.**
`uvx ruff@0.14.0 check .`, workflow test-name coverage and
`git diff --check 81a047d` passed. SIGTERM checkpoint and resume succeeded.

`cmp /tmp/torchure-audit.rWrLj8/trainer.log /tmp/torchure-design.rKBcdr/trainer.log`
exited 0. The trainer's whole printed report matched the preceding audit;
all 32 distributed resume scenarios logged train and validation deltas
0.0000, including 16 ranks. That is parity to logged precision, not bitwise
training equivalence. The more stringent exact model checks are above.

Repeated GPU checks still showed workloads on all four devices at the
end. No CUDA, NCCL, multi-node, real-corpus or end-to-end accelerator
performance claim. No loss changes, new runtime dependencies, schema or
checkpoint-format changes. The main open decision is whether to version
the replay metadata. Until then, don't change source geometry on exact
resume. For future performance work start with the two-device smoke check,
then measure EP split synchronization and CP kernel parity on idle hardware.
