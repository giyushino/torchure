# GPU evidence for the distributed engines, 2x H100 NVL (2026-12-18)

Lab notebook for ROADMAP_2027 track C (section 4) and B4 / B5. Every run
below is on GPUs 2 and 3 of the 4x H100 NVL box (NV12 between them), torch
2.14.1+cu132, NCCL 2.30.7, bf16 autocast, per-block compile, local
ClimbMix token shards (`data/smoke_climbmix`) or local COCO parquet
(`data/bench/coco_parquet`). Branch `swarm/gpu-dist`, base a18e5e7; the
commit each run used is in its row.

**What two GPUs cannot show.** Anything with 4 or more ranks on NCCL: FSDP
x CP, PP x DDP, PP x CP, FSDP x TP. Those were run here as 4 ranks on 2
GPUs over **gloo** (2 ranks per device): real CUDA kernels, bf16 and
compile, but not NCCL ordering and not throughput. The ready-to-run 4-GPU
commands are in "Left for a 4-GPU box".

**Sharing.** GPUs 0 and 1 were busy with other users' jobs for the whole
session (33-88 GiB, 56-100% utilization), so the box was never thermally
idle. GPUs 2 and 3 were taken through the swarm's flock for every command,
both locks for every 2-GPU run, so the *other* device of the pair was never
running someone else's job during a measurement. Throughput comparisons are
interleaved A/B with fresh launches (`tests/bench_engines.py --configs`,
which is `bench_train.py --compare` for more than two configs: order
reversed every repeat, median of the per-repeat ratios).

## How the runs were launched

```sh
cd /home/allanz/torchure-swarm/gpu-dist
export CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=$PWD:$PWD/tests
T=/tmp/torchure-swarm-gpu-dist      # configs in $T/cfg, logs and JSON in $T
# every command below ran as
#   flock /tmp/torchure-gpu2.lock flock /tmp/torchure-gpu3.lock <cmd>
# after checking nvidia-smi showed < 500 MiB on 2 and 3
```

The temporary configs are the repo's configs with four overrides: local
`data.source`, `checkpointing.dir` under `$T`, `wandb.enabled: false` and
`log_every`. `cfg/<name>.json` below means:

| name | base config | what differs |
|---|---|---|
| `pp_1f1b`, `pp_gpipe` | `qwen3_dense_climbmix_pp2_h100.json` (new) | `pp.schedule` |
| `pp_*_m8` | same | micro batch 2 (8 microbatches per step) |
| `one_gpu_4k` | `qwen3_dense_climbmix.json` | global 16, micro 4, the pp config's schedule |
| `cp_ref`, `cp_flex`, `cp_flex_contig` | `qwen3_dense_climbmix_cp2_h100.json` (new) | global 1 (one 16k row per step), `cp.flex`, `cp.layout` |
| `one_gpu_16k` | same | mesh `dp: 1`, global 1 |
| `fsdp_<06b,4b>_m<N>_<reshard,keep>` | `qwen3_dense_climbmix.json` | fsdp `dp_shard: 2`, bf16 params, micro N, global max(8, 2N), `fsdp.reshard_after_forward`; 4b = the 36-layer 2560-wide shape of `qwen3_4b_dense_climbmix_ddp.json` |
| `x_<arch>_<fsdp,tp>` | the arch's base config | `dp_shard: 2` + fsdp, or `tp: 2` |
| `g4_*` | the 4-rank configs | global 2 or 16; launched over gloo |

New configs in the repo: `configs/qwen3_dense_climbmix_cp2_h100.json`
(cp=2 alone, 0.6B, seq 16384, activation checkpointing, `cp.flex: true`) and
`configs/qwen3_dense_climbmix_pp2_h100.json` (pp=2 alone, 0.6B, global 16,
micro 4). The two existing `_cp_h100` / `_pp_h100` configs each need 4 ranks
(`dp_shard: 2, cp: 2` and `pp: 2, dp: 2`).

## 1. The two GPU-only checks that are not in CI

| run | command | commit | result |
|---|---|---|---|
| `tests/flex_cp.py` | `python -m torch.distributed.run --standalone --nproc-per-node 2 tests/flex_cp.py` | a18e5e7 | PASS on both ranks, all four cases (zigzag; contiguous; zigzag + window 73 + documents; contiguous non-causal). 14 s |
| `tests/bench_train.py --smoke` | `python tests/bench_train.py --smoke --out $T/smoke.json` | a18e5e7 | PASS. zigzag vs contiguous max logged loss delta 0.0008, 1f1b vs gpipe 0.0000 (limit 0.02). 59 s |

Both print the known `Attempting to run cuBLAS, but there was no current
CUDA context` warning on the first backward (autograd's worker thread).
The smoke's tok/s (4.4k cp, 11-13k pp) are a 3-layer 32-wide model over 4
steps and mean nothing.

## 2. PP at 0.6B: pp=2 on two GPUs

`configs/qwen3_dense_climbmix_pp2_h100.json`: 28 layers cut 14 / 14, global
16 x 4096 tokens per step in 4 microbatches of 4 rows, no activation
checkpointing.

### GPipe vs 1F1B throughput

```sh
python tests/bench_engines.py --configs 1f1b=$T/cfg/pp_1f1b.json gpipe=$T/cfg/pp_gpipe.json \
    --steps 25 --warmup 10 --repeats 3 --out $T/pp_ab.json
```

Commit df39154 (the tree it was committed from). Order 1f1b, gpipe / gpipe,
1f1b / 1f1b, gpipe. Steady tok/s over steps 11-25:

| schedule | tok/s per repeat | median | rank 0 peak GiB | loss step 5 -> 25 |
|---|---|---:|---:|---|
| 1f1b | 99,259 / 98,855 / 98,810 | 98,855 | 27.05 | 11.9143 -> 10.2402 |
| gpipe | 98,536 / 98,451 / 98,316 | 98,451 | 46.95 | 11.9143 -> 10.2402 |

Median paired ratio gpipe / 1f1b = 0.995; max logged loss difference
0.0001. **The two schedules cost the same time, as the diagram in
pipeline_parallel.py says they should; 1F1B's whole benefit is memory**
(per stage below: 27.1 / 19.5 GiB against 47.0 / 51.8).

For scale, on the same pair of GPUs: DDP dp=2 at the same global batch was
122.6k tok/s (H100_TRAINING_LOG, 12/16) and FSDP dp_shard=2 125k (section
4). pp=2 is 0.80x of data parallel here, which is the bubble.

### The measured bubble

`time.perf_counter()` around a stage's forward and backward measures kernel
*launch* on CUDA, and the stage's own compute then lands in the next
blocking call (a wait). `PP.sync_stats = True` (new, off by default)
synchronizes the device around every timed section. `tests/bench_engines.py
--bubble` turns it on after warmup:

```sh
python -m torch.distributed.run --standalone --nproc-per-node 2 \
    tests/bench_engines.py --bubble $T/cfg/pp_1f1b.json --warmup 8 --steps 10
```

Commit df39154. ms per step over 10 steps, idle = 1 - compute / wall:

| schedule, m | stage (blocks) | wall | compute | wait | idle | theory (p-1)/(m+p-1) | peak GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1f1b, 4 | 0 (0-13) | 674.2 | 396.7 | 266.5 | **0.412** | 0.200 | 27.05 |
| 1f1b, 4 | 1 (14-27) | 674.2 | 559.8 | 34.3 | 0.170 | 0.200 | 19.51 |
| gpipe, 4 | 0 | 675.6 | 405.3 | 259.7 | 0.400 | 0.200 | 46.95 |
| gpipe, 4 | 1 | 675.6 | 557.3 | 34.7 | 0.175 | 0.200 | 51.81 |
| 1f1b, 8 | 0 | 665.3 | 416.1 | 238.6 | 0.375 | 0.111 | 16.67 |
| 1f1b, 8 | 1 | 665.3 | 598.5 | 19.6 | 0.101 | 0.111 | 14.30 |
| gpipe, 8 | 0 | 666.4 | 434.2 | 221.3 | 0.349 | 0.111 | 48.37 |
| gpipe, 8 | 1 | 666.4 | 594.8 | 21.3 | 0.107 | 0.111 | 55.64 |

The synchronized step (674 ms = 97.2k tok/s) is within 2% of the
unsynchronized benchmark (98.9k), so the table describes the real run.

**Finding: the last stage matches the theory, stage 0 idles twice as long
as it should, because the stages are not balanced.** Both hold 14 blocks,
but stage 1 also runs the final norm, the 151,936-row head and the fused
loss: 560 ms of compute against 397. 397 / 14 = 28 ms per block, so the
head and loss cost about 5.8 blocks. The pipeline runs at the slow stage's
pace and stage 0 waits. More microbatches (m = 8) shrink the schedule's
bubble and leave this one untouched: 0.375 against a theory of 0.111.

`stage_blocks` already cuts by cost when the model's `pp_plan` gives
`costs` (the looped model does). `--last-cost N` adds N blocks' worth to the
last block's cost for the experiment, without touching the model:

| cut (stage 0 / 1 blocks) | wall ms | stage 0 idle | stage 1 idle | vs 14 / 14 |
|---|---:|---:|---:|---:|
| 14 / 14 (shipped) | 674.2 | 0.412 | 0.170 | |
| 16 / 12 (`--last-cost 4`) | 628.5 | 0.271 | 0.205 | -6.8% step time |
| 17 / 11 (`--last-cost 6`) | 613.1 | 0.199 | 0.237 | **-9.1% step time (+10% tok/s)** |

At 17 / 11 both stages sit at the schedule's 0.20. Stage 0 then peaks at
32.3 GiB instead of 27.1 and stage 1 at 16.6 instead of 19.5. One
synchronized run per cut, back to back in one lock; a 9% effect with both
stages' idle fractions moving to the predicted value is not drift, but it
is not the 3-repeat protocol either.

Not adopted here: the plan lives in `torchure/models/dense.py`
(`DenseDecoder.pp_plan`), which this track does not own. The change is one
line there, `"costs": [1.0] * (n - 1) + [1.0 + head]` with `head` about
0.6 x (vocab x emb) / (params per block) (5.9 for this shape: 155.6M head
params, 15.7M per block; measured 5.8). It changes which stage holds which
layers, so pp checkpoints must still load across cuts (they reshard by
param name; tests/trainer.py's "same pp" and "pp -> ddp" cover it) and it
should get the 3-repeat A/B before it becomes the default.

### 0.6B resumed from a single-GPU checkpoint

The 12/08 method at real size: one GPU trains 10 steps and saves; the same
config on one GPU, and pp=2 under each schedule, resume that checkpoint
(weights, AdamW state, dataloader position) and train steps 11-40 with
`log_every: 1`.

```sh
bash $T/job_resume.sh res4k one_gpu_4k pp_1f1b pp_gpipe
# = train.py --config <cfg> --stop-after 10 on 1 gpu, then for each layout
#   train.py --config <cfg + resume: 10> --stop-after 30 on a copy of the run dir
```

Commit df39154. Reference loss 10.5452 (step 11) -> 9.3164 (step 40).

| layout | max abs loss diff vs 1 GPU, steps 11-40 | max grad norm diff (relative) | last loss | peak GiB |
|---|---:|---:|---:|---:|
| 1 GPU | | | 9.3164 | 33.17 |
| pp=2, 1f1b | 0.0001 | 0.013 (0.45%) | 9.3164 | 27.05 |
| pp=2, gpipe | 0.0001 | 0.019 (0.65%) | 9.3165 | 46.95 |

The losses agree to the 4 logged decimals over 30 optimizer steps in bf16.


## 3. CP at 0.6B, seq 16384: cp=2 on two GPUs (B5)

`configs/experiments/qwen3_dense_climbmix_cp2_h100.json`: one 16,384-token row split
over two ranks, zigzag, activation checkpointing. The benchmark configs use
global batch 1 (one row per step), as H100_TRAINING_LOG's `long.json` did.

### Resumed from a single-GPU checkpoint, 30 steps: loss agreement

One GPU trains the same 16k rows for 10 steps (SDPA, no ring) and saves.
One GPU, and cp=2 with each kernel and layout, resume it for steps 11-40,
`log_every: 1`:

```sh
bash $T/job_resume.sh res16k one_gpu_16k cp_ref cp_flex cp_flex_contig
```

Commit 5297220. Single-GPU loss 10.4414 (step 11) -> 8.2917 (step 40).

| run | max abs loss diff vs 1 GPU, steps 11-40 | max grad norm diff (relative) | loss at 11 / 20 / 30 / 40 | peak GiB | logged tok/s (mean of 30 one-step windows) |
|---|---:|---:|---|---:|---:|
| 1 GPU (SDPA) | | | 10.4414 / 10.0432 / 9.2813 / 8.2917 | 10.72 | 29,088 |
| cp=2 reference kernel, zigzag | 0.0013 | 0.026 (0.55%) | 10.4413 / 10.0434 / 9.2814 / 8.2917 | 39.61 | 2,270 |
| cp=2 `cp.flex`, zigzag | 0.0012 | 0.088 (1.9%) | 10.4413 / 10.0435 / 9.2820 / 8.2922 | 11.94 | 19,090 |
| cp=2 `cp.flex`, contiguous | 0.0016 | 0.049 (1.0%) | | 11.94 | 19,077 |

Flex against the reference kernel directly, same steps: max loss
difference 0.0011 (mean 0.0004; 0.0004 over the first ten steps, 0.0011
over the last ten), max grad norm difference 0.114.

So at 0.6B and 16k the agreement is 1e-3, not the 1e-4 the tiny model gave
on 12/08, for the reference kernel as much as for flex: the runs start
from identical weights and drift apart by bf16 rounding (three different
attention kernels) through 30 AdamW steps of warmup. All four curves fall
together from 10.44 to 8.29. This is the "30+ steps at seq 16384" loss
agreement B5 asked for; it is not a long-run convergence comparison.

Two things the table says that the roadmap should know:

- **cp=2 over two GPUs is slower than one GPU at this size**: 19.1k tok/s
  for the pair with the fused kernel against 29.1k for a single GPU running
  the same rows (and 2.3k with the reference kernel). Each rank does half
  the tokens but all of the attention pairs' bookkeeping (masks, two block
  passes, the merge), in a kernel that is not flash attention.
- **16k at 0.6B does not need CP for memory**: 10.7 GiB on one device with
  activation checkpointing. CHANGES round 4 owes "a seq >= 16k cp run that
  OOMs without cp"; this config is not that run. CP's case is a sequence
  one device cannot hold at all.

### Reference kernel vs `cp.flex`, zigzag vs contiguous: throughput

```sh
python tests/bench_engines.py --configs ref=$T/cfg/cp_ref.json flex=$T/cfg/cp_flex.json \
    flex_contig=$T/cfg/cp_flex_contig.json --steps 15 --warmup 5 --repeats 2 --out $T/cp_ab.json
```

Commit 5297220. Order ref, flex, contiguous / contiguous, flex, ref. Steady
tok/s over steps 6-15:

| kernel, layout | repeat 1 | repeat 2 | rank 0 peak GiB |
|---|---:|---:|---:|
| reference, zigzag | 2,304 | killed | 39.61 |
| flex, zigzag | 19,376 | 19,219 | 11.94 |
| flex, contiguous | 19,263 | 19,322 | 11.94 |

The second reference run was SIGKILLed from outside the job (rank 1, at
exactly 6:00 into the lock; not this job's 15-minute timeout, not host
memory; cause not found), which also lost the JSON: the numbers are from
the log. The reference kernel therefore has one benchmark run here, plus
its 30 logged one-step windows in the resume run above (mean 2,270 tok/s)
and the 12/16 pair (2,310 and 2,306). They agree to 2%.

- **flex / reference = 8.4x** (19,376 / 2,304 in the same repeat; 8.34x on
  12/16), with 30% of the memory (11.94 against 39.61 GiB). Reproduced.
- **zigzag vs contiguous under flex: no difference** (paired ratios 0.994
  and 1.005). Zigzag exists to balance causal work between ranks; with the
  fused kernel a block's cost no longer depends on how much of its mask is
  visible, so the layout stops mattering for speed at cp=2. Losses differ
  by rounding only (resume table).

Not measured: zigzag vs contiguous under the reference kernel (7 s per step
makes it a 10-minute lock for one pair, and nobody should run that kernel
at 16k), and any cp size above 2.

## 4. FSDP `reshard_after_forward`: 0.6B on two GPUs (B4)

Interleaved A/B (`tests/bench_engines.py --configs`, 3 repeats, steps 25,
warmup 10), `dp_shard: 2`, bf16 params, Qwen3 0.6B, seq 4096:

| micro batch | `reshard_after_forward` | median tok/s (repeats) | paired ratio | rank 0 peak GiB | max abs loss delta |
|---:|---|---:|---:|---:|---:|
| 8 | `true` (`fsdp_f1.json`) | 124,747 (125,097 / 124,594 / 124,747) | 1.000 | 47.61 | |
| 8 | `false` (`fsdp_f1.json`) | 125,934 (125,934 / 126,229 / 125,744) | 1.008 | 48.39 | 0.0000 |
| 4 | `true` (`fsdp_f2.json`) | 119,737 (119,897 / 119,737 / 119,689) | 1.000 | 27.04 | |
| 4 | `false` (`fsdp_f2.json`) | 121,796 (121,771 / 121,796 / 122,234) | 1.017 | 27.82 | 0.0001 |
| 1 | `true` (`fsdp_f2.json`) | 69,625 (70,482 / 67,314 / 69,625) | 0.582 vs m4 | 13.54 | 0.0001 |
| 1 | `false` (`fsdp_f2.json`) | 85,955 (86,804 / 83,767 / 85,955) | **1.235 vs m1 true** | 14.32 | 0.0001 |

Keeping units gathered (`reshard_after_forward: false`) costs +0.78 GiB on
0.6B, is small at micro 4-8 (+0.8% to +1.7%), and gives **+23.5%** at micro
1 where per-parameter re-gathers dominate. The 4B comparison (`fsdp_4b_1`)
was queued behind the GPU lock when the swarm run was stopped.

## 5. The TP `collective_matmul` hang (TP_H100.md, 11/12)

Recorded: 4B, FSDP dp_shard=2 x TP 2, `sp_dim: seq`, `overlap:
collective_matmul`, micro 8, 4 GPUs: no output, killed at 15 minutes,
twice. The notes' guess: the tp ring's p2p ops and FSDP's prefetch
all_gathers are enqueued in different orders on different ranks.

**Short version.** That guess does not survive the code or a test: every
rank enqueues the same collectives in the same order. What does reproduce
on two GPUs, three times out of three, is a *silent hang after one rank
runs out of memory*: the failing rank blocks inside
`dist.destroy_process_group()` in `train.py`'s `finally` before Python has
printed the traceback, and its peer blocks behind an NCCL kernel that will
never complete. The 4B case sat within ~5 GiB of the device with the three
neighbouring configs in the same table reporting OOM. The recorded hang is
most likely an unreported OOM, and the fix is in the entrypoint's teardown,
not in the engines and not in the validator.

### What could be covered here, and what could not

| | covered |
|---|---|
| the ordering hypothesis, by reading `tp_overlap.py` and `fsdp2.py` | yes |
| the ordering hypothesis, by test: all ranks' collective sequences compared, FSDP dp=2 x TP 2, seq, collective_matmul (CPU, gloo, 4 ranks) | yes: `tests/tensor_parallel.py`, new check |
| the recorded flags on a tiny model for many steps (CPU, gloo, 4 ranks) | yes: 3000 steps each, no hang |
| TP 2 + collective_matmul + seq on NCCL, 2 GPUs, 0.6B, including at the memory limit | yes (DDP on the dp axis: dp=1) |
| FSDP's async gathers with a rank failing mid-step on NCCL, 2 GPUs | yes (dp_shard=2, no TP) |
| FSDP 2 x TP 2 on NCCL: the tp ring and FSDP's gathers in flight together | **no**: needs 4 GPUs |
| the 4B model at the recorded batch | **no**: 4 ranks, ~91 GiB each |

### The ordering hypothesis

Reading. `tp_overlap._gather_matmul` and `_matmul_scatter` do, on every
rank, `send_recv` (async) -> matmul on the chunk held -> `wait`, for the
same number of ring steps; the only rank-dependent thing is *which* chunk
index a step touches. FSDP's `_start_gather` / `_wait_gather` / `_drain`
are driven by module hooks and by `unit.pending` counts, which are the same
on every rank (a missing grad is reduced as zeros precisely so that "every
rank still issues the same collectives in the same order"). Nothing in
either file branches on the rank, on timing, or on data. The tp group and
the dp_shard group are separate communicators with separate streams, so
their kernels do not queue behind each other either.

Test. `tests/tensor_parallel.py:check_collective_order` wraps the five
`torch.distributed` entry points `core/collective.py` uses, records (op,
mesh axis, shapes) for every call during 3 optimizer steps of 2 accumulated
microbatches with clipping, gathers the logs and requires every rank's
sequence to equal rank 0's. It runs on all 19 scenarios, including the new
`fsdp dp=2 x tp=2 + vocab + sp + overlap=collective_matmul` (the recorded
layout) and the dp=3 padded variant, and asserts the log contains tp ring
p2p when the mode is collective_matmul. All pass. The order is a property
of the program, not the backend, so gloo is a fair place to check it; the
check would fail on a rank-dependent branch.

Many steps, CPU: the trainer on gloo, 4 ranks, a 6-layer 32-wide qwen3,
FSDP dp_shard=2 x TP 2, micro 8, global 16:

```sh
CUDA_VISIBLE_DEVICES= python -m torch.distributed.run --standalone --nproc-per-node 4 \
    -m torchure.train.train --config $T/cpu/<name>.json --steps 3000 --warmup-steps 100
```

| flags | steps | result |
|---|---:|---|
| seq, collective_matmul, prefetch 1 | 3000 | completed, loss 4.11 (step 100) -> 0.93 |
| seq, collective_matmul, prefetch 2 | 3000 | completed |
| batch, collective_matmul | 3000 | completed |
| seq, backward | 3000 | completed |

### What does hang: one rank failing while collectives are in flight

`tests/repro_tp_hang.py` (new) launches the recorded config through
`torchure.train.train` and adds, per rank: Python stacks every N seconds,
CUDA memory every 5 s, torch's NCCL flight recorder
(`TORCH_NCCL_TRACE_BUFFER_SIZE`, dump on timeout), and the exception that
ended the rank written *before* the process group is torn down. `--size
0.6b --mesh tp=2 --parallelism ddp` is the 2-GPU version; `--leave-gib N`
holds all but N GiB of a device as ballast so a 0.6B model can sit as close
to the limit as the 4B one did.

```sh
python -m torch.distributed.run --standalone --nproc-per-node 2 tests/repro_tp_hang.py \
    --out $T/<tag> --source /home/allanz/torchure/data/smoke_climbmix --size 0.6b \
    --mesh tp=2 --parallelism ddp --micro 8 --global-batch 8 --steps 30 \
    [--leave-gib N --ballast-rank <1 | -1>] [--fail-fast]
```

TP 2 (dp 1), 0.6B, seq, collective_matmul, micro 8. Clean run: 30 steps,
loss 12.13 -> 8.99, 85k tok/s, peak 30.71 GiB allocated (32.32 reserved).

## 6. PP x TP / CP / FSDP at the engine level (CPU)

CHANGES round 4 lists "a pp x tp / cp / fsdp engine-level test" under "Not
done". That line is stale: `tests/pipeline_parallel.py` at a18e5e7 already
runs 22 composed scenarios (pp x tp, x cp, x fsdp, and the 16-rank pp x fsdp
x cp x tp), and `check_one_step` compares **every held param's grad**
against a single-process fp32 reference (this rank's tp slice and fsdp shard
of it) at rtol 1e-4, atol 1e-5, with and without activation checkpointing,
before the 3-step training check. So the compositions were already covered
grad by grad, not only by the trainer's 4-decimal loss.

What was not covered, and is now (7 scenarios, same checks, fp32):

| scenario | what it adds |
|---|---|
| `1f1b pp=2 x tp=2 + vocab + sp + batch sp` | sequence parallel along the batch: the wire between stages is sharded along dim 0 |
| `gpipe pp=2 x tp=2 + sp + batch sp + overlap=backward` | the fused overlap ops inside a stage |
| `1f1b pp=2 x tp=2 + vocab + sp + overlap=collective_matmul` | tp ring p2p between the pipeline's own p2p |
| `1f1b pp=2 x fsdp dp=2 x tp=2 + vocab + sp + overlap=collective_matmul` | the hang's flags (section 5) under pp, 8 ranks |
| `1f1b pp=2 x fsdp dp=2 x tp=2 + sp + batch sp + keep gathered` | `reshard_after_forward: false` with tp |
| `1f1b pp=2 x cp=2 + contiguous cp` | the non-default cp layout |
| `1f1b pp=3 x fsdp dp=2 x cp=2 + keep gathered` | kept-gathered units, a middle stage with an empty root unit, cp |

All 47 scenarios pass (`CUDA_VISIBLE_DEVICES= uv run tests/pipeline_parallel.py`).

One thing found on the way, a property of the test data and not a bug: with
`dp=2, m=2` the third training step of this suite's synthetic batches has a
pre-clip grad norm of 16.8 (the others are 1-3), and at that step rounding
alone moves the norm by 3.6e-4 relative under plain pp x ddp and 1.2e-3
under pp x ddp x cp, over the suite's 1e-3. Steps 1 and 2 agree to 1e-6 and
the one-step grads to 1e-5 in the same scenario. The new pp=3 scenario uses
m=3 for that reason (commented in the file).

`tests/tensor_parallel.py` gained the exact layout of the recorded hang
(`fsdp dp=2 x tp=2 + vocab + sp + overlap=collective_matmul`; dp=3 was
there) and a new check on all 19 scenarios, described in section 5.

## 7. Mesh startup: should identical groups be deduplicated? (no)

`build_mesh` calls `dist.new_group` once per group of every axis, the
derived axes included. Counts (`$T/mesh_time.py`, which wraps `new_group`;
gloo, CPU):

| mesh | ranks | `new_group` calls | distinct member tuples | of those with > 1 member |
|---|---:|---:|---:|---:|
| `dp_shard: 2` | 2 | 4 | 3 | 1 |
| `cp: 2` | 2 | 9 | 3 | 1 |
| `dp_shard: 2, tp: 2` | 4 | 10 | 8 | 4 |
| `dp_shard: 2, cp: 2` | 4 | 13 | 9 | 5 |
| `dp_shard: 2, cp: 2, tp: 2` | 8 | 30 | 22 | 14 |
| `pp: 2, dp_shard: 2, cp: 2, tp: 2` | 16 | 68 | 52 | 36 |

The last row is DESIGN_LOG's 68 vs 52. Where the repeats come from, with
`dp_replicate: 1` (every shipped config):

- `dp` (dp_replicate x dp_shard) has the members of `dp_shard`: 8 of the 16.
- `dp_replicate_cp` (dp_replicate x cp) has the members of `cp`: the other 8.
  With `dp_shard: 1` as well, `dp_cp` is a third copy of `cp`.
- With ep the same two pairs appear as `dp_expert` = `dp_shard` and
  `dp_replicate_ep` = `ep`.
- The 16 one-member groups of the size-1 `dp_replicate` axis are distinct
  tuples, so they are not part of the 68 - 52.

### What it costs (measured)

```sh
python -m torch.distributed.run --standalone --nproc-per-node 2 $T/mesh_time.py   # nccl, GPUs 2,3
```

| backend | mesh | `build_mesh` | per `new_group` | first all_reduce on an axis | second |
|---|---|---:|---:|---:|---:|
| nccl, 2 GPUs | `dp_shard: 2` | 0.5 ms | 0.14 ms | 1514 ms (`dp_shard`, the first NCCL use in the process), 157 ms (`dp`) | 0.3 ms |
| nccl, 2 GPUs | `cp: 2` | 1.5 ms | 0.16 ms | 168 / 153 / 156 ms (`cp`, `dp_cp`, `dp_replicate_cp`) | 0.2-0.3 ms |
| nccl, 2 GPUs | `tp: 2`, `pp: 2` | 0.9, 1.0 ms | 0.13-0.15 ms | 150, 174 ms | 0.3 ms |
| gloo, 16 ranks | the 4-axis mesh | 63.8 ms | 0.94 ms | 0.4-14 ms | 0.5-1.0 ms |

On NCCL `new_group` is lazy: 0.15 ms to make the object, and the
communicator is created at the group's first collective, about **155 ms
per group a rank actually uses** (the same two devices each time: `dp` after
`dp_shard` still costs 157 ms). So a duplicate costs each rank one extra
communicator init, in parallel across ranks: `dp` under FSDP and
`dp_replicate_cp` under FSDP x CP, about 0.3 s together; three copies of
`cp` on the `cp: 2` mesh, 0.3 s. Against the 80 s from launch to step 0
(ROADMAP B8) that is under half a percent. Only measured for 2-rank groups;
larger groups and multi-node init cost more per communicator, but the
number of duplicates a rank is in does not grow with the mesh.

### Why sharing one communicator between two axes is not safe to do blindly

A torch NCCL ProcessGroup is one communicator and one CUDA stream per
device. Collectives on it run one at a time, in the order they were
enqueued. Two axes with separate groups get separate streams: an op on one
can be in flight while an op on the other is issued and completes. Sharing
the group removes that. Checked against what each engine does with the
axes that would merge:

- **`cp` and `dp_replicate_cp` (FSDP x CP, the shipped `_cp_h100`
  config).** FSDP averages every reduce-scattered grad over
  `dp_replicate_cp` with an *async* all_reduce, launched from `_drain` when
  the next unit's backward begins and waited one unit later
  (`fsdp2.py:_drain`, `_finish_all_reduces`): the whole point is that it
  runs behind the next unit's backward. That backward's ring attention
  turns the ring on `cp` with a *blocking* `ring_send_recv(grad, shift=-1)`
  per hop (`context_parallel.py:_RingShift.backward`). With separate
  communicators the hop runs beside the all-reduces. On one communicator
  each hop queues behind about 11 grad all-reduces of the previous unit, so
  the reduction FSDP hid behind compute becomes exposed latency in every
  attention backward. No hang (every rank still enqueues in the same
  order), a silent slowdown in exactly the config that has the duplicate.
- **`cp` and `dp_cp` (DDP x CP with `dp_shard: 1`, the new `_cp2_h100`
  config).** The same collision: DDP's bucket all-reduces run async over
  `dp_cp` while the backward is still doing ring hops on `cp`.
- **`dp` and `dp_shard` (FSDP).** FSDP's gathers and reduce-scatters are
  async on `dp_shard` through the whole forward and backward. Everything
  the trainer does on `dp` is blocking and happens after `finish_backward`
  has drained FSDP: the token-count all_reduce, the loss average at log
  points, the stop flag, moe balancing, per-source loss stats. Today
  nothing overlaps, so sharing would be safe *now*. It would also turn "no
  `dp` collective while a unit is being gathered" into an invariant nobody
  wrote down: the objective's vocab-parallel statistics, an eval forward, or
  a future per-step metric on `dp` inside the forward would queue behind a
  prefetch gather instead of running beside it.
- **`dp_expert` / `dp_replicate_ep`**: the same two shapes as above with
  ep in place of cp (EP's all_to_all on `ep` against FSDP's dense all-reduce
  on `dp_replicate_ep`).

So two of the three duplicate pairs lose real concurrency, the third is
safe only by an unwritten rule, and the saving is 0.15 s per duplicate per
launch. **Not implemented.** If startup at larger scale needs it, the safe
version is narrower than "dedupe identical tuples": reuse a group only for
axes that are never used asynchronously (`dp` under FSDP), behind a test
like `tests/tensor_parallel.py`'s collective-order check extended to assert
that no op is issued on the shared group while another is in flight.

## 8. Experimental archs under FSDP and TP on GPUs

EXPERIMENTAL_ARCHS.md: "only ddp was run on gpus. fsdp and tp for the new
models were only tested on gloo/cpu." One 20-step run each, NCCL, 2 GPUs:

```sh
python -m torch.distributed.run --standalone --nproc-per-node 2 -m torchure.train.train \
    --config $T/cfg/x_<arch>_<fsdp|tp>.json --steps 20 --warmup-steps 10
```

Commit 5297220. FSDP is `dp_shard: 2`, bf16 params, prefetch 1. TP is
`tp: 2` with the defaults (vocab parallel, sequence parallel along seq, no
overlap). Text archs: global 16, micro 4, seq 4096. Loss is logged every 2
steps; tok/s is steps 11-20; peak is rank 0.

| arch | layout | result | loss at step 2 -> 20 | tok/s | peak GiB |
|---|---|---|---|---:|---:|
| masked diffusion (0.6B, non-causal) | FSDP 2 | pass | 12.018 -> 10.430 | 99,568 | 28.69 |
| masked diffusion | TP 2 | pass | 12.044 -> 10.396 | 75,394 | 18.15 |
| looped (275M, depth 28) | FSDP 2 | pass | 12.111 -> 10.436 | 128,595 | 26.46 |
| looped | TP 2 | pass | 12.105 -> 10.456 | 85,377 | 15.92 |

## Left unfinished when the swarm stopped

Queued behind the GPU 2/3 flock when the session ended and not completed:
4B `reshard_after_forward` (`fsdp_4b_1`), 4-rank gloo-over-CUDA composition
runs (`gloo4_a`), and VLM / DiT FSDP runs (`arch2`).
