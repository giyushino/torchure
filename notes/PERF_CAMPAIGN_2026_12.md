# 2026-12-18/19 GPU Performance Campaign (2x H100 NVL, GPUs 2 & 3)

## Environment and methodology

- **Hardware**: NVIDIA H100 NVL (93.1 GiB HBM each), GPUs 2 and 3 over NVLink. GPUs 0 and 1 were occupied by other users' workloads (~90–100% util) throughout the session; GPUs 2 and 3 were exclusively idle (`0 MiB`) before every launch.
- **Software**: Python 3.14, `torch==2.14.1+cu132`, `uv run --no-sync`, `HF_HUB_OFFLINE=1`, `data/smoke_climbmix`.
- **Protocol**: Every adopted optimization was validated with **3-repeat interleaved A/B** (alternating `A/B` and `B/A` per repeat) reporting the steady-state window after warmup, peak CUDA memory, and early-step loss / exact gradient parity, plus CPU and CUDA test suites and `uvx ruff@0.14.0 check .`. Negative and neutral experiments were dropped and are recorded below.
- **Base commit**: `13e84f8` (`origin/main`).

---

## Adopted wins (14 commits, `8bc65ce..94d4c96`)

| # | Commit | Area | Summary | Measured steady-state impact (3-rep interleaved A/B) | Memory | Parity |
|---|--------|------|---------|-----------------------------------------------------|--------|--------|
| 1 | `8bc65ce` | Context Parallel | Cached `BlockMask` for `cp.flex` + skip empty ring hops (`0 * kv.sum()` keeps backward in lockstep) | 0.6B `cp=2` 16k: `19,709 -> 37,426 tok/s` (**1.90x** zigzag); contig `30,064` (**1.53x**) | `14.08 -> 13.89 GiB` | max loss diff `0.0001`, step-16 `10.2558 == 10.2558`; `tests/flex_cp.py` (4/4 NCCL), `tests/context_parallel.py` |
| 2 | `be0ddd8` | Pipeline Parallel | Weight last dense block in `DenseDecoder.pp_plan` by `0.6 * head_params / block_params` (`17/11` vs `14/14` on 0.6B) | 0.6B `pp=2`: `99,188 -> 109,174 tok/s` (**+9.88% / 1.099x**) | `27.05 -> 32.26 GiB` | 1-GPU → `pp=2` resume steps 6–15 max diff `0.00010`; `tests/pipeline_parallel.py` (47/47) |
| 3 | `1e1d483` | Compile / Looped | General `compile_units(checkpointing)` hook in `ParallelContext.compile` for `LoopedCore` & `InklingCore` | `looped_qwen3` `m8` ckpt on: `56,440 -> 55,657 tok/s` (`0.983x`, unrolled ckpt-off stays `69,284`) | **`30.09 -> 9.43 GiB` (3.2x lower)** | `tests/models.py`, `tests/looped_depth.py` |
| 4 | `17eda1f` | Inkling2 | `FlexAttention` with exact `sigmoid(lse - sink)` scaling and cached `BlockMask` | Inkling2 2B: `8,458 -> 9,596` (`m4`, **+13.1%**), `9,988` (`m8`, **+18.1%**) | `m4`: `43.31 -> 40.89 GiB`; `m8`: `52.21 GiB` | microbench bf16 rel err `3e-3–1e-2`, early loss diff `0.0058` |
| 5 | `7323792` | MoE / Compile | Remove `@torch.compiler.disable` from `InklingMoE.forward` & `LatentMoE.forward` (`F.grouped_mm` + `sort_by_expert` compile end-to-end in torch 2.14); compile Inkling2 `depth_mix` on CUDA | Inkling2 `m8`: `10,005 -> 11,822 tok/s` (**+18.2%**, **1.40x** cumulative over `8,458`); Kimi 4B `m8`: `9,107 -> 9,566 tok/s` (**+4.94%**) | Inkling2 `52.21 -> 51.77 GiB`; Kimi `70.77 -> 72.85 GiB` | early loss diff `0.0066` (Inkling2), `0.0014` (Kimi); `tests/models.py`, `tests/expert_parallel.py` (15/15) |
| 6 | `fd0f23b` | Kimi K3.1 | Triton KDA scan kernels (`kda_triton.py`: spill-free 2D-loop diagonal `IntraAB`, 64x64 Neumann `_UnitTrilSolve64`, column-parallel `_KDAStateLoop`) + window-product short conv | Kimi 4B `m8`: `9,581 -> 14,000 tok/s` (**1.461x / +46.1%**, **1.537x** cumulative over `9,107`) | `72.85 -> 70.31 GiB` (`-2.54 GiB`) | `< 7.6e-4` rel err vs `_kda_reference` across `D=32/64/128` & unaligned `S`; early loss diff `0.0015` |
| 7 | `0f104a6` | Fused Linear CE | In-place 2-pass online-LSE Triton CE kernel + 1-pass eval kernel (reuses one `(chunk, V)` buffer, skips zero-weight rows) | Qwen3 0.6B `m8`: `68,554 -> 69,350` (`cs=4096`, **+1.15%**), `67,421 -> 68,056` (`cs=1024`, **+0.78%**); eval AR **1.15x**, eval softcap **1.25x**, MD 50%-ignored **1.14x** | `53.74 -> 52.57 GiB` (`-1.17 GiB`) | `loss_diff=0.00e+00`, `tests/fused_linear_ce.py`, `tests/diffusion_lm.py` |
| 8 | `b5969a5` | FSDP2 | Contiguous flat per-unit buffers for `all_gather`, `reduce_scatter`, and HSDP `all_reduce` (`_foreach_copy_` / `_foreach_add_` on contiguous per-rank 1D slices) | 2-GPU `dp_shard=2` (15/15 runs won): `0.6B m1` `67,853 -> 100,995` (**1.488x / +48.8%**), `0.6B m4` `121,053 -> 124,000` (**+2.43%**), `0.6B m8` `125,603 -> 126,608` (**+0.83%**), `4B m1` `21,493 -> 21,841` (**+1.50%**), `4B m2` `23,767 -> 23,875` (**+0.45%**) | Identical to 2 decimals across all 5 configs | `tests/fsdp2.py` (4-rank CPU + 2-rank NCCL), `missing_grads`, `sharded_checkpoint` (19/19), `expert_parallel` (15/15), `tensor_parallel` (19/19), `pipeline_parallel` (47/47) |
| 9 | `30d9350` | OLMo3 | Shared cached `layers.causal_block_mask` used by `Olmo3Attention` (replaces dense `O(S^2)` bool mask on CUDA) and `Inkling2` | OLMo3 1B 8k (`window=2048`): `18,440 -> 26,795 tok/s` (**1.454x / +45.4%**); attention microbench `3.01x` at 8k, `5.04x` (`-2.0 GiB`) at 16k | `33.93 == 33.93 GiB` (8k ckpt); `-2.0 GiB` attn at 16k | attn rel err `< 5.2e-3`, `tests/models.py` |
| 10 | `591782c` | Masked Diffusion | Filter unmasked (`ignore_index`) rows before `fused_linear_cross_entropy` (~50% fewer rows through vocab GEMMs + CE) | Qwen3 0.6B MDLM `m8`: `56,460 -> 59,355 tok/s` (**+5.09% / 1.051x**); CE microbench `1.60x` on top of Triton CE | `52.57 -> 52.62 GiB` | `loss_diff=0.00e+00`, `max_early_loss_diff=0.0002`, `tests/diffusion_lm.py` |
| 11 | `935c874` | Expert Parallel | Coalesce `send`/`recv` into one `.tolist()` host sync, pass `output_size=sum(recv)` to `repeat_interleave`, compile pure `bank.act` (`dynamic=True`) under EP | 2-GPU `ep=2`: Inkling2 `16,992 -> 18,094 tok/s` (**+6.6% / 1.066x**); Kimi 4B `23,909 -> 24,535 tok/s` (**+2.62% / 1.026x**) | Inkling2 `50.77 -> 49.07 GiB` (`-1.70 GiB`); Kimi `53.46 -> 52.89 GiB` | `tests/expert_parallel.py` (15/15), Kimi early loss diff `0.0022` |
| 12 | `f93cdec` | Muon Optimizer | Use `torch._fused_adamw_` for CUDA non-Muon groups (preserving legacy `int` `state["step"]` in `state_dict` and resetting cached CUDA step tensors in `load_state_dict`) + vectorized `_apply` | 0.6B `_adamw`: `6.24 -> 1.51 ms` (**4.13x**); full `Muon.step()`: `46.82 -> 42.89 ms` (`1.09x`) | Unchanged | 5-step max abs param diff `3.58e-7`; CUDA checkpoint-resume parity `0.000e+00`; `tests/muon.py` |
| 13 | `d9248d4` | Trainer Ops | Skip blocking `dist.destroy_process_group()` on unhandled exceptions so single-rank OOM/errors exit immediately and let `torchrun` tear down peers | Eliminates 10-minute NCCL teardown hangs on multi-rank OOM | N/A | Verified on 6 intentional 4B TP OOMs (fail-fast in seconds) |
| 14 | `94d4c96` | Tensor Parallel & VP-CE | Cast local `1/tp` slice to compute dtype (`bf16`) before SP collectives in `_enter_region`, `_embedding_post`, `head_input`; add online-LSE in-place bf16 Triton kernels for `_VocabParallelFusedLinearCE` | 2-GPU `tp=2` (12/12 runs won): `0.6B m8 seq` `92,082 -> 99,237` (**+7.74%**), `0.6B m8 batch` `99,393 -> 107,882` (**+8.54%**), `4B m2 seq` `20,444 -> 21,319` (**+4.46%**), `4B m2 batch` `21,608 -> 22,684` (**+4.98%**) | `-1.24` to `-1.30 GiB` across all 4 configs | 2-GPU NCCL VP-CE `loss_diff=0.00e+00`, `gw_rel=1.22e-07` (`cap=None` & `30.0`); `tests/tensor_parallel.py` (19/19) |

---

## Profiling insights & negative / neutral results (not adopted)

1. **Dense Qwen3 0.6B (`m8`) & 4B (`m4 ckpt`) are already 99.0–99.4% GPU-busy**:
   - 0.6B `m8` (`1950.7 ms/step`): GEMMs 48.7%, cuDNN FlashAttention 34.5%, Triton elementwise 15.4%, optimizer 0.3%, clip 0.2%, idle gaps 1.0%.
   - 4B `m4 ckpt` (`3030.5 ms/step`, `10,813 tok/s`): GEMMs 69.5%, cuDNN FlashAttention 18.6%, Triton elementwise 10.2%, optimizer 1.2%, idle gaps 0.6%.
   - **Neutral dense micro-opts (dropped)**:
     - Plain causal `FlexAttention` vs cuDNN SDPA (`B=8, H=16/8, S=4096, D=128`): `7.66 ms` vs `5.33 ms` (**1.44x slower** — keep cuDNN SDPA for plain causal).
     - `SwiGLU` horizontal weight `cat(w_g, w_u)`: `4.23 ms` vs `4.20 ms` (neutral).
     - `compile_mode="max-autotune-no-cudagraphs"` on Qwen3 0.6B block: `14.06 ms` vs `14.06 ms` (neutral).
     - Pre-cast bf16 RoPE tables: `14.01 ms` vs `14.06 ms` (neutral).
2. **FSDP2 strided 2D `_foreach_copy_` (fixed before adoption)**:
   - Initial flat-buffer FSDP2 copied non-contiguous column views `mat[:, a:b]`, which fell back to slow non-vectorized copies and **regressed 4B `m1` by -3.2%** (`21,449 -> 20,764 tok/s`, AG `2.23 ms` vs `1.93 ms` baseline).
   - Switching to contiguous per-rank 1D slices `mat[r, a:b]` ↔ `uv[r]` turned 4B into a win (`+1.5%` on `4B m1`, `+0.45%` on `4B m2`) and pushed `0.6B m1` from `+40%` to **`+48.8%`** (`67,853 -> 100,995`).
   - Also benchmarked `torch._chunk_cat` (slower: `2.69 ms` on 0.6B, `3.84 ms` on 4B vs `0.58 ms` / `2.99 ms` for `flat_contig`) and `dist._coalescing_manager` (tied `flat_contig` on RS and slightly faster on 4B AG `1.61 ms` vs `1.82 ms`, but `flat_contig` coalesces on gloo/multi-node too).
3. **KDA Triton v4 (bf16 state matmuls, dropped)**:
   - `13.03 ms (4.15 GiB, 2.87e-3 err)` vs v3/v5 fp32/TF32 `11.73 ms (3.71 GiB, 7.88e-4 err)` — kept fp32/TF32 v5.
   - Kimi `checkpoint_kda=True` without block `activation_checkpointing` OOMs on 1x 93 GiB H100 even at `B=4` (4B fp32 weights + AdamW = 64 GiB leaves only 29 GiB for all 28 layers' MLA + MoE activations); `activation_checkpointing=True, B=8` remains optimal (`B=16` is only `+1.0%` at `75.3 GiB`).
4. **Inkling2 `micro_batch_size` sweep**:
   - With Wins #4, #5, #7, `m8` uses ~`50.5 GiB` (vs `52.2 GiB` before compiled MoE and `43.3 GiB` at `m4` baseline) and beats `m4` by `+4%`; `B=16` (`67.5 GiB`) adds only `+0.4%` (`12,647` vs `12,593 tok/s` excl CE). Recommend `micro_batch_size: 8` for future Inkling2 2B H100 runs.
5. **Muon `newton_schulz` symmetric Triton `xxT` & compiled `newton_schulz` (dropped)**:
   - Naive Triton symmetric `xxT` (`probe_ns_triton.py`) was `0.86x–0.98x` slower than Hopper cuBLAS WGMMA `bmm` across all 0.6B and 4B shapes even with half the FLOPs.
   - `torch.compile(newton_schulz)` was `6.31 ms` vs `5.90 ms` eager. Kept cuBLAS `bmm`.
   - `torch._foreach_add(grads, bufs)` in `_momentum` allocated temporary fp32 tensors; kept zero-alloc `torch.add(..., out=dst)` for `_momentum` and vectorized `_apply` + `_fused_adamw_` only.
6. **2-GPU DDP=2 & TP=2 sweep notes (NVLink)**:
   - **DDP=2**: near-linear scaling — `0.6B m8` `136,412 tok/s` (`68.2k/gpu`, 98.4% of 1-GPU `69.35k`), `4B m4 ckpt` `21,009 tok/s` (`10.5k/gpu`, 97.1% of 1-GPU `10.81k`). `reduce_dtype="bfloat16"` vs `"float32"` is within `0.5%` on NVLink (keep `float32` default).
   - **TP=2 `overlap`**: on 2-GPU NVLink, `overlap="none"` beats both `overlap="backward"` (`-5.1%` on 0.6B, `-3.9%` on 4B) and `overlap="collective_matmul"` (`-7.6%` on 0.6B, `-3.1%` on 4B) while saving `2.4–2.7 GiB`, because the eager autograd wrappers break Inductor fusion and save bf16 weight copies while 2-rank NVLink all-gather is sub-millisecond. `sp_dim="batch"` beats `sp_dim="seq"` by `+8.7%` on 0.6B (`107.9k` vs `99.2k`) and `+6.4%` on 4B (`22.7k` vs `21.3k`) by avoiding dim-1 transpose copies. Keep `overlap="none"` default.
   - **FSDP2 `reshard_after_forward=False`**: measured on baseline (`0.6B m1`: `+24.0%`, `+0.78 GiB`; `4B m1`: `+3.7%`, `+6.77 GiB`; `4B m2`: `+2.1%`, `+6.77 GiB`). Useful opt-in when spare HBM is available at small microbatch sizes.


---

## 2026-12-20 4x H100 NVL General Training Performance Pass

### Environment and methodology

- **Hardware**: 4× NVIDIA H100 NVL (93.1 GiB HBM each), paired NVLink (`NV12` on GPUs 0–1 and 2–3) with PCIe `NODE` between pairs. All 4 GPUs were exclusively idle (`0 MiB`) during the 4-GPU profiling and A/B runs; GPUs 1–3 became occupied late in the session so final validation ran on CPU + GPU 0 (`0 MiB`).
- **Software**: Python 3.14, `torch==2.14.1+cu132`, Triton 3.8.0, NCCL 2.30.7, `uv run --no-sync`, `HF_HUB_OFFLINE=1`, `data/smoke_climbmix`.
- **Base commit**: `801c416` (`dpg` branch; working tree had pre-existing checkpointer async-prune edits).

### Adopted wins

| # | Area | Summary | Measured steady-state impact (interleaved A/B) | Memory | Parity & Tests |
|---|------|---------|------------------------------------------------|--------|----------------|
| 1 | Dense Attention (`models/rope_triton.py`, `qwen3.py`, `olmo3.py`) | Fused single-pass BSHD Triton QK-RMSNorm+RoPE (`torchure::qk_rmsnorm_rope_{fwd,bwd}` custom ops, `fullgraph=True`), passing zero-copy `.transpose(1, 2)` views to cuDNN SDPA (eliminates 6 head transposes/layer + split norm/RoPE passes) | 3-rep A/B: 1-GPU Qwen3 0.6B `m8` `68,589 -> 70,755 tok/s` (**+3.16%**, paired window **+3.54%**); 4-GPU FSDP 0.6B `m8` `252,251 -> 260,019 tok/s` (**+3.08%**); 4-GPU FSDP 4B `m2 ckpt` `37,421 -> 37,690 tok/s` (**+0.70%** paired) | **`-3.50 GiB`** on 0.6B `m8` (`50.43 -> 46.93` 1-GPU; `44.84 -> 41.34` 4-GPU FSDP) | max loss diff `0.0001` (0.6B), `y_err <= 2.9e-3`, `grad_err <= 1.1e-2` across Qwen3 (plain, `doc_mask`, `ckpt`, `S=1`) and OLMo3 |
| 2 | Dense Pre-Norm (`models/norm_triton.py`, `qwen3.py`, `llama3.py`) | Fused Triton residual-add + RMSNorm (`torchure::add_rmsnorm_{fwd,bwd}`) for `x + attn_out -> norm2` (collapses Inductor's multi-pass norm2 backward + residual add + `reduce_kernel` into one pass writing `dx` once) | 3-rep A/B (on top of Win 1): 1-GPU Qwen3 0.6B `m8` `70,579 -> 71,271 tok/s` (**+1.00%**, 3/3 repeats; **+3.91% cumulative** over `68,589`); 1-GPU Llama3 1B `m4` `45,643 -> 45,955 tok/s` (**+0.68%**, 3/3 repeats); 4B `m2` block microbench `-3.78 ms/step` (**+0.75%**) | Unchanged | max loss diff `0.0001` (0.6B), `y_err=2.84e-3`, `dx_err=1.06e-3` |
| 3 | NCCL / `all_to_all` (`train/train.py`, `scripts/launch.sh`) | Config-aware `NCCL_P2P_LEVEL` default: keep `NCCL_P2P_LEVEL=SYS` for pure ring workloads (preserves +1.26% on 4-GPU DDP 4B and 8.4× on PCIe-only boxes), but leave NCCL's native NVL/SHM policy unset when `ep > 2` or sharded `muon` with `dp_shard > 2` (`SYS` collapses 4-GPU `all_to_all_single` 10.05×: `6.8` vs `67.8 GB/s`) | 2-rep interleaved A/B: 4-GPU Kimi K3.1 `ep=4` `12,462 -> 28,693 tok/s` (**2.303x / +130.3%**); 4-GPU Muon+FSDP 4B `m2` `21,880 -> 31,132 tok/s` (**1.423x / +42.3%**); 4-GPU AdamW+FSDP 4B `m2` `37,805 -> 37,916 tok/s` (**+0.29%**) | Unchanged | max loss diff `0.0004` (Kimi EP=4) |
| 4 | FSDP2 / HSDP (`parallelism/fsdp2.py`) | Zero-copy first-microbatch `sharded_grad` views directly into the contiguous `reduce_scatter` output buffer + dedicated `_hsdp_stream` chaining `dp_replicate` `all_reduce` immediately after `dp_shard` `reduce_scatter` without stalling compute | 3-rep A/B: 4-GPU FSDP 0.6B `m8` `259,551 -> 260,299` (**+0.29%**, 3/3); 4-GPU FSDP 4B `m2` `37,781 -> 37,911` (**+0.35%**); 4-GPU HSDP 0.6B `m8` `257,468 -> 257,881` (**+0.16%**); 4-GPU HSDP 4B `m2` `36,722 -> 36,860` (**+0.38%**) | Unchanged | 17/17 PASS on 4-GPU NCCL `tests/fsdp2.py`; 16/16 PASS on 4-rank CPU gloo |
| 5 | Context Parallel (`parallelism/context_parallel.py`) | Compiled ring-attention LSE merge (`_merge_two_compiled` using `sigmoid(lse1 - lse0)` for `cp=2`, `_merge_many_compiled` for `cp > 2`) on CUDA | 4-GPU `FSDP(2) x CP(2)` 0.6B 16k flex profile: `other eager` `491.9 -> 433.2 ms` (`-58.7 ms`), kernels/step `18,845 -> 13,465` | Unchanged | 4/4 PASS on 2-GPU NCCL `tests/flex_cp.py`; `tests/context_parallel.py` PASS |
| 6 | Fused Linear CE (`loss/fused_linear_ce.py`) | Allocate `empty_like` `grad_weight` on CUDA when `N > 0` and write chunk 0 via `torch.mm(..., out_dtype=torch.float32, out=grad_weight)` (avoids `zeros_like` + chunk-0 HBM read in both dense and vocab-parallel paths) | Eliminates 1.24 GiB (0.6B) / 3.10 GiB (4B) HBM traffic per microbatch; `-0.54 ms` microbench on 4B `m2` | Unchanged | `max_err=0.00e+00` vs `zeros_like + addmm`; `tests/fused_linear_ce.py` PASS |

### Investigated but NOT adopted (negative / neutral)

- **Standalone Triton `RMSNorm` on `norm1` (or `norm1` + `norm2`)**: Replacing `norm1` regressed compiled Qwen3 blocks by `-0.61%` on 0.6B (`13.646 -> 13.729 ms`) and `-0.50%` on 4B (`14.068 -> 14.139 ms`) because Inductor already fuses `norm1` backward with the skip-branch add; only `add_rmsnorm` on `norm2` won cleanly and was adopted.
- **Standalone Triton BSHD RoPE (`rope_bshd`) on Llama3 (no QK-norm)**: 3-rep interleaved A/B on 1-GPU Llama3 1B `m4` was neutral (`45,486 -> 45,510 tok/s`, `+0.05%`); Inductor already fuses pure RoPE without QK-norm. Dropped.
- **Dual CUDA gather+reduce side streams in FSDP2 (`_gather_stream` + `_reduce_stream`)**: Won on 4-GPU HSDP (`+1.05%` 0.6B `256,943 -> 259,641`, `+1.12%` & `-0.72 GiB` 4B `36,467 -> 36,639`) and FSDP 0.6B (`+0.41%`), but regressed 4-GPU FSDP 4B `m2` by `-1.58%` (`37,781 -> 37,176`) because side-stream `_foreach_copy_` gather unpack contended with GEMMs/NCCL. Kept only zero-copy `sharded_grad` + `_hsdp_stream` chaining.
- **Removing `NCCL_P2P_LEVEL=SYS` unconditionally**: Regressed 4-GPU DDP 4B `m2` by `-1.24%` (`37,189 -> 36,728 tok/s`). Made `NCCL_P2P_LEVEL` config-aware instead so both ring-only workloads and `all_to_all` workloads get their optimal path.

---

## 2026-12-20 follow-up: which Triton kernels stay

Reviewed the hand-written kernels against the roadmap principles (correctness
before throughput, config-driven, small readable models).

- **Reverted: `add_rmsnorm` (win 2 above, `models/norm_triton.py`).** Its own
  A/B was +1.00% on 0.6B, +0.68% on Llama 3 1B and +0.75% on a 4B block, with no
  memory saved. That does not pay for 176 lines, a hand-written backward with
  no committed test, and a residual line in two models that no longer reads
  as the architecture. It also works around Inductor's current fusion
  choices, so a torch upgrade can erase it. The code is in `41c00d6`. The
  cumulative +3.91% above therefore no longer applies; win 1's +3.16% does.
- **Kept: QK-norm + RoPE** (+3.2%, -3.50 GiB on 0.6B), **KDA scan** (+46% on
  Kimi 4B), **fused loss**.
- **Added:** config `triton_kernels` (default true; false runs the PyTorch
  paths), and `tests/triton_kernels.py`, values and every gradient against
  the PyTorch versions, run by `scripts/gpu_check.py`. The rule for new
  kernels is in `docs/architecture.md`.
- **Not run:** all four GPUs were busy, so the new test, the fused-loss test's
  new `triton_kernels=False` pass and throughput after the revert are written
  but unmeasured. The test's tolerances come from the errors recorded above.
