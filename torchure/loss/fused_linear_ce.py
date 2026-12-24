"""
chunked fused linear + cross-entropy (Liger-style).

on cuda with `triton_kernels: true`, online-lse triton kernels overwrite a
single reused `(chunk, vocab)` buffer in place; otherwise a compiled pytorch
path runs the same math (`triton_kernels: false` or cpu).

with a ~152k vocab, full logits are the biggest activation in the step
(2.5 GB bf16 at B=2, S=4096, plus the fp32 upcast in F.cross_entropy).

rows are processed in chunks. since d(loss)/d(logits) = softmax - onehot, each
chunk computes its loss AND grad_hidden / grad_W in the forward pass; backward
just scales the stashed grads in place. nothing logits-sized outlives a chunk,
and the GEMM count is the same as the unfused path.

matches F.cross_entropy(reduction="mean", ignore_index=...). optional
per-token `weights` scale each token's loss (and grad); the mean still
divides by the number of non-ignored tokens. optional `softcap` bounds the
logits to `softcap * tanh(logits / softcap)` before the loss (a model with a
logit softcap, e.g. inkling 2); its slope is folded into the stashed grads.
optional `token_loss`, an (N,) fp32 buffer, is filled with each token's
(weighted) loss, 0 where ignored: what the mean sums. it carries no grad
(per-source loss logging, objectives/autoregressive.py).
"""

import torch

from torchure.core.collective import all_reduce
from torchure.kernels import triton_kernels_enabled

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and triton_kernels_enabled() and x.is_cuda and len(x) > 0


if _HAS_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit
    def _ce_inplace_kernel(
        LOGITS, LABELS, ROW_W, LOSSES,
        V, stride_r,
        SOFTCAP: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """online fp32 logsumexp + in-place (softmax - onehot) * rw into LOGITS."""
        row = tl.program_id(0)
        row_ptr = LOGITS + row * stride_r
        label = tl.load(LABELS + row)
        rw = tl.load(ROW_W + row)

        if rw == 0.0:
            tl.store(LOSSES + row, 0.0)
            zeros = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs, zeros, mask=offs < V)
            return

        m = -float("inf")
        s = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                x = tl.where(
                    mask, SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP), -float("inf")
                )
            blk_m = tl.max(x, axis=0)
            new_m = tl.maximum(m, blk_m)
            s = s * tl.math.exp2((m - new_m) * _LOG2E) + tl.sum(
                tl.math.exp2((x - new_m) * _LOG2E), axis=0
            )
            m = new_m

        lse = m + tl.log(s)
        t_raw = tl.load(row_ptr + label).to(tl.float32)
        t_val = SOFTCAP * tl.extra.cuda.libdevice.tanh(t_raw / SOFTCAP) if HAS_SOFTCAP else t_raw
        tl.store(LOSSES + row, (lse - t_val) * rw)

        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                c = SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP)
                p = tl.math.exp2((c - lse) * _LOG2E)
                g = tl.where(offs == label, (p - 1.0) * rw, p * rw) * (
                    1.0 - (c / SOFTCAP) * (c / SOFTCAP)
                )
            else:
                p = tl.math.exp2((x - lse) * _LOG2E)
                g = tl.where(offs == label, (p - 1.0) * rw, p * rw)
            tl.store(row_ptr + offs, g, mask=mask)

    @triton.jit
    def _ce_loss_only_kernel(
        LOGITS, LABELS, ROW_W, LOSSES,
        V, stride_r,
        SOFTCAP: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """1-pass online fp32 logsumexp + target loss (eval / no-grad)."""
        row = tl.program_id(0)
        row_ptr = LOGITS + row * stride_r
        label = tl.load(LABELS + row)
        rw = tl.load(ROW_W + row)
        if rw == 0.0:
            tl.store(LOSSES + row, 0.0)
            return

        m = -float("inf")
        s = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                x = tl.where(
                    mask, SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP), -float("inf")
                )
            blk_m = tl.max(x, axis=0)
            new_m = tl.maximum(m, blk_m)
            s = s * tl.math.exp2((m - new_m) * _LOG2E) + tl.sum(
                tl.math.exp2((x - new_m) * _LOG2E), axis=0
            )
            m = new_m

        lse = m + tl.log(s)
        t_raw = tl.load(row_ptr + label).to(tl.float32)
        t_val = SOFTCAP * tl.extra.cuda.libdevice.tanh(t_raw / SOFTCAP) if HAS_SOFTCAP else t_raw
        tl.store(LOSSES + row, (lse - t_val) * rw)

    @triton.jit
    def _vp_local_lse_kernel(
        LOGITS, SAFE, OWNED, LOCAL_MAX, LOCAL_SUM, LOCAL_TARGET,
        V, stride_r,
        SOFTCAP: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """1-pass local (max, sum_exp, target) over this rank's vocab slice."""
        row = tl.program_id(0)
        row_ptr = LOGITS + row * stride_r
        safe = tl.load(SAFE + row)
        owned = tl.load(OWNED + row)

        m = -float("inf")
        s = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                x = tl.where(
                    mask, SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP), -float("inf")
                )
            blk_m = tl.max(x, axis=0)
            new_m = tl.maximum(m, blk_m)
            s = s * tl.math.exp2((m - new_m) * _LOG2E) + tl.sum(
                tl.math.exp2((x - new_m) * _LOG2E), axis=0
            )
            m = new_m

        t_raw = tl.load(row_ptr + safe).to(tl.float32)
        t_val = SOFTCAP * tl.extra.cuda.libdevice.tanh(t_raw / SOFTCAP) if HAS_SOFTCAP else t_raw
        tl.store(LOCAL_MAX + row, m)
        tl.store(LOCAL_SUM + row, s)
        tl.store(LOCAL_TARGET + row, t_val * owned)

    @triton.jit
    def _vp_grads_inplace_kernel(
        LOGITS, LSE, ROW_W, TARGET_COL,
        V, stride_r,
        SOFTCAP: tl.constexpr,
        HAS_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """overwrite this rank's vocab slice of LOGITS in place with grad_logits."""
        row = tl.program_id(0)
        row_ptr = LOGITS + row * stride_r
        rw = tl.load(ROW_W + row)
        if rw == 0.0:
            zeros = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v0 in range(0, V, BLOCK_V):
                offs = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs, zeros, mask=offs < V)
            return

        lse = tl.load(LSE + row)
        tcol = tl.load(TARGET_COL + row)
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                c = SOFTCAP * tl.extra.cuda.libdevice.tanh(x / SOFTCAP)
                p = tl.math.exp2((c - lse) * _LOG2E)
                g = tl.where(offs == tcol, (p - 1.0) * rw, p * rw) * (
                    1.0 - (c / SOFTCAP) * (c / SOFTCAP)
                )
            else:
                p = tl.math.exp2((x - lse) * _LOG2E)
                g = tl.where(offs == tcol, (p - 1.0) * rw, p * rw)
            tl.store(row_ptr + offs, g, mask=mask)


_COMPILED: dict = {}


def _compiled(fn, device: torch.device):
    """`fn` compiled (once) on cuda, as is on cpu."""
    if device.type != "cuda":
        return fn
    if fn not in _COMPILED:
        _COMPILED[fn] = torch.compile(fn, dynamic=False)
    return _COMPILED[fn]


def _softcapped(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    return logits if softcap is None else softcap * torch.tanh(logits / softcap)


def _cap_slope(capped: torch.Tensor, softcap: float) -> torch.Tensor:
    """d(capped) / d(raw logits), from the capped value."""
    return 1 - (capped / softcap) ** 2


def _chunk_stats(hidden, weight, labels, row_weight, softcap):
    logits = _softcapped((hidden @ weight.t()).float(), softcap)
    safe = labels.clamp_min(0).unsqueeze(1)
    lse = torch.logsumexp(logits, dim=-1)
    target = logits.gather(1, safe).squeeze(1)
    losses = (lse - target) * row_weight
    return losses.sum(), losses, logits, safe, lse, target


def _chunk_loss(hidden, weight, labels, row_weight, softcap):
    return _chunk_stats(hidden, weight, labels, row_weight, softcap)[:2]


def _chunk_fwd(
    hidden: torch.Tensor,      # (C, D) activation dtype (bf16 under autocast)
    weight: torch.Tensor,      # (V, D) pre-cast to hidden.dtype
    labels: torch.Tensor,      # (C,) long
    row_weight: torch.Tensor,  # (C,) fp32: the token's weight, 0 on ignored rows
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss_sum, losses, logits, safe, lse, target = _chunk_stats(
        hidden, weight, labels, row_weight, softcap
    )

    # d(loss_sum)/d(logits) = (softmax - onehot) * row weight. the softmax is
    # written straight in the activation dtype (no fp32 (C, V) buffer); the
    # target entry, where the onehot's -1 lands, is computed in fp32 and
    # rounded once, so a confident target keeps its small grad
    grad_logits = torch.exp(logits - lse.unsqueeze(1)) * row_weight.unsqueeze(1)
    target_grad = (torch.exp(target - lse) - 1) * row_weight
    if softcap is not None:
        # through the cap, to the raw logits
        grad_logits = grad_logits * _cap_slope(logits, softcap)
        target_grad = target_grad * _cap_slope(target, softcap)
    grad_logits = grad_logits.to(hidden.dtype)
    grad_logits.scatter_(1, safe, target_grad.to(hidden.dtype).unsqueeze(1))  # (C, V)
    grad_hidden = grad_logits @ weight                   # (C, D)
    # grad_W is accumulated by the caller with one addmm
    return loss_sum, losses, grad_hidden, grad_logits


def _row_weights(labels, ignore_index, weights) -> torch.Tensor:
    """(N,) fp32 per-token loss weight: `weights` (or 1), 0 where ignored."""
    valid = (labels != ignore_index).float()
    return valid if weights is None else valid * weights.float()


def _new_grad_weight(weight: torch.Tensor) -> torch.Tensor | None:
    """the fp32 buffer grad_W accumulates into, or None for a frozen weight."""
    return torch.zeros_like(weight, dtype=torch.float32) if weight.requires_grad else None


def _stash_grads(ctx, loss_sum, n_valid, grad_hidden, grad_weight) -> torch.Tensor:
    """
    keep the sum-reduced grads for backward and return the mean loss. plain
    ctx attributes, not save_for_backward, so backward can scale them in
    place and drop them early.
    """
    ctx.n_valid = n_valid
    ctx.grad_hidden = grad_hidden
    ctx.grad_weight = grad_weight
    return loss_sum / n_valid


def _scaled_grads(ctx, grad_out) -> tuple[torch.Tensor, torch.Tensor | None]:
    """backward for both variants: the stashed grads, scaled by grad_out / n_valid."""
    if ctx.n_valid is None:
        raise RuntimeError(
            "fused_linear_cross_entropy: backward called twice. the stashed "
            "grads are consumed in place on the first call, so retain_graph "
            "does not work through this op"
        )
    grad_hidden, grad_weight = ctx.grad_hidden, ctx.grad_weight
    scale = grad_out / ctx.n_valid
    # drop ctx refs so the buffers free as soon as autograd consumes them
    ctx.grad_hidden = ctx.grad_weight = ctx.n_valid = None

    # in place: grad_weight is a full fp32 (V, D), a copy would double it
    grad_hidden.mul_(scale.to(grad_hidden.dtype))
    if grad_weight is not None:
        grad_weight.mul_(scale)
    return grad_hidden, grad_weight


class _FusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden, weight, labels, ignore_index, chunk_size, weights, softcap, token_loss
    ):
        N, _ = hidden.shape
        V = weight.shape[0]
        w = weight.to(hidden.dtype)
        row_weight = _row_weights(labels, ignore_index, weights)

        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
        grad_hidden = torch.empty_like(hidden)
        if _use_triton(hidden):
            grad_weight = (
                torch.empty_like(weight, dtype=torch.float32) if weight.requires_grad else None
            )
            # reuse one (chunk, V) buffer in place: avoids a second logits-sized
            # allocation and keeps each row hot in L2 between the lse and grad passes
            buf_rows = min(chunk_size, N)
            logits_buf = torch.empty((buf_rows, V), dtype=hidden.dtype, device=hidden.device)
            losses_buf = torch.empty((buf_rows,), dtype=torch.float32, device=hidden.device)
            safe_labels = torch.where(labels != ignore_index, labels, -1).contiguous()
            row_weight = row_weight.contiguous()
            has_cap = softcap is not None
            cap_val = float(softcap) if has_cap else 1.0

            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                c = e - s
                logits = logits_buf[:c]
                losses = losses_buf[:c]
                torch.mm(hidden[s:e], w.t(), out=logits)
                _ce_inplace_kernel[(c,)](
                    logits, safe_labels[s:e], row_weight[s:e], losses,
                    V, logits.stride(0),
                    SOFTCAP=cap_val, HAS_SOFTCAP=has_cap,
                    BLOCK_V=4096, num_warps=8,
                )
                loss_sum += losses.sum()
                if token_loss is not None:
                    token_loss[s:e] = losses
                torch.mm(logits, w, out=grad_hidden[s:e])
                if grad_weight is not None:
                    if s == 0:
                        torch.mm(
                            logits.t(), hidden[s:e],
                            out_dtype=torch.float32, out=grad_weight,
                        )
                    else:
                        torch.addmm(
                            grad_weight, logits.t(), hidden[s:e],
                            out_dtype=torch.float32, out=grad_weight,
                        )
            del logits_buf, losses_buf
        else:
            grad_weight = _new_grad_weight(weight)
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                chunk_loss, losses, gh, grad_logits = _compiled(_chunk_fwd, hidden.device)(
                    hidden[s:e], w, labels[s:e], row_weight[s:e], softcap
                )
                loss_sum += chunk_loss
                if token_loss is not None:
                    token_loss[s:e] = losses
                grad_hidden[s:e] = gh
                if grad_weight is not None and hidden.is_cuda:
                    # bf16 GEMM accumulating straight into the fp32 buffer: no
                    # per-chunk bf16 (V, D) partial and no lossy rounding
                    torch.addmm(
                        grad_weight, grad_logits.t(), hidden[s:e],
                        out_dtype=torch.float32, out=grad_weight,
                    )
                elif grad_weight is not None:
                    # the out_dtype overload is cuda-only
                    grad_weight.addmm_(grad_logits.t().float(), hidden[s:e].float())
                # otherwise it stays alive through the next chunk, at peak memory
                del grad_logits

        n_valid = (labels != ignore_index).sum().clamp_min(1)
        return _stash_grads(ctx, loss_sum, n_valid, grad_hidden, grad_weight)

    @staticmethod
    def backward(ctx, grad_out):
        return (*_scaled_grads(ctx, grad_out), None, None, None, None, None, None)


# vocab-parallel variant.
#
# the weight is this rank's slice of the vocab rows (tensor parallel), so the
# logits are a slice too and the softmax needs every rank's. per chunk:
#
#     local logits -> row max           --all_reduce(max)--> global max
#     sum of exp(logits - max), and the
#     target logit where this rank owns
#     the label (0 elsewhere)            --all_reduce(sum)--> logsumexp, target
#
# two all_reduces of a few floats per row. the grad wrt the local logits is
# then local, and grad_hidden is a partial sum, all_reduced once at the end.
# the three pieces between the collectives are compiled on cuda, like _chunk_fwd.


def _vp_logits(hidden, weight, softcap):
    logits = _softcapped((hidden @ weight.t()).float(), softcap)  # (C, V/tp) fp32
    return logits, logits.max(dim=-1).values


def _vp_stats(logits, row_max, safe, owned):
    sum_exp = torch.exp(logits - row_max.unsqueeze(1)).sum(dim=-1)
    target = logits.gather(1, safe).squeeze(1) * owned
    return torch.stack([sum_exp, target])                # (2, C)


def _vp_grads(logits, lse, target, row_weight, safe, owned, weight, softcap):
    loss_sum = ((lse - target) * row_weight).sum()
    # (softmax - onehot) * row weight, restricted to this rank's vocab rows;
    # as in _chunk_fwd, only the entry at `safe` is finished in fp32 (for a
    # row whose label another rank owns that is column 0, rewritten as is)
    grad_logits = torch.exp(logits - lse.unsqueeze(1)) * row_weight.unsqueeze(1)
    at_safe = logits.gather(1, safe).squeeze(1)
    safe_grad = (torch.exp(at_safe - lse) - owned) * row_weight
    if softcap is not None:
        grad_logits = grad_logits * _cap_slope(logits, softcap)
        safe_grad = safe_grad * _cap_slope(at_safe, softcap)
    grad_logits = grad_logits.to(weight.dtype)
    grad_logits.scatter_(1, safe, safe_grad.to(weight.dtype).unsqueeze(1))
    return loss_sum, grad_logits @ weight, grad_logits


class _VocabParallelFusedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden, weight, labels, ignore_index, chunk_size, mesh, axis, weights, loss_only,
        softcap, token_loss,
    ):
        N, _ = hidden.shape
        w = weight.to(hidden.dtype)
        rows = weight.shape[0]
        device = hidden.device

        valid_all = labels != ignore_index
        local = labels - mesh.coordinate(axis) * rows
        owned_all = valid_all & (local >= 0) & (local < rows)
        safe_all = torch.where(owned_all, local, 0).unsqueeze(1)
        row_weight_all = _row_weights(labels, ignore_index, weights)

        loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        if not loss_only:
            grad_hidden = torch.empty_like(hidden)
            grad_weight = (
                torch.empty_like(weight, dtype=torch.float32)
                if (_use_triton(hidden) and weight.requires_grad)
                else _new_grad_weight(weight)
            )

        if _use_triton(hidden):
            buf_rows = min(chunk_size, N)
            logits_buf = torch.empty((buf_rows, rows), dtype=hidden.dtype, device=device)
            local_max_buf = torch.empty((buf_rows,), dtype=torch.float32, device=device)
            local_sum_buf = torch.empty((buf_rows,), dtype=torch.float32, device=device)
            local_tgt_buf = torch.empty((buf_rows,), dtype=torch.float32, device=device)
            safe_flat = safe_all.squeeze(1).contiguous()
            target_col_all = torch.where(owned_all, local, -1).contiguous()
            owned_f_all = owned_all.float().contiguous()
            row_weight_all = row_weight_all.contiguous()
            has_cap = softcap is not None
            cap_val = float(softcap) if has_cap else 1.0

            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                c = e - s
                logits = logits_buf[:c]
                lmax = local_max_buf[:c]
                lsum = local_sum_buf[:c]
                ltgt = local_tgt_buf[:c]
                row_weight = row_weight_all[s:e]
                owned = owned_f_all[s:e]
                safe = safe_flat[s:e]

                torch.mm(hidden[s:e], w.t(), out=logits)
                _vp_local_lse_kernel[(c,)](
                    logits, safe, owned, lmax, lsum, ltgt,
                    rows, logits.stride(0),
                    SOFTCAP=cap_val, HAS_SOFTCAP=has_cap,
                    BLOCK_V=4096, num_warps=8,
                )
                gmax = lmax.clone()
                all_reduce(gmax, mesh, axis, "max")
                stats = torch.stack([lsum * torch.exp(lmax - gmax), ltgt])
                all_reduce(stats, mesh, axis, "sum")
                lse = gmax + torch.log(stats[0])
                losses = (lse - stats[1]) * row_weight
                loss_sum += losses.sum()
                if token_loss is not None:
                    token_loss[s:e] = losses
                if loss_only:
                    continue

                _vp_grads_inplace_kernel[(c,)](
                    logits, lse, row_weight, target_col_all[s:e],
                    rows, logits.stride(0),
                    SOFTCAP=cap_val, HAS_SOFTCAP=has_cap,
                    BLOCK_V=4096, num_warps=8,
                )
                torch.mm(logits, w, out=grad_hidden[s:e])
                if grad_weight is not None:
                    if s == 0:
                        torch.mm(
                            logits.t(), hidden[s:e],
                            out_dtype=torch.float32, out=grad_weight,
                        )
                    else:
                        torch.addmm(
                            grad_weight, logits.t(), hidden[s:e],
                            out_dtype=torch.float32, out=grad_weight,
                        )
            del logits_buf, local_max_buf, local_sum_buf, local_tgt_buf
        else:
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                row_weight = row_weight_all[s:e]
                owned = owned_all[s:e].float()
                safe = safe_all[s:e]

                logits, row_max = _compiled(_vp_logits, device)(hidden[s:e], w, softcap)
                all_reduce(row_max, mesh, axis, "max")
                stats = _compiled(_vp_stats, device)(logits, row_max, safe, owned)
                all_reduce(stats, mesh, axis, "sum")
                lse = row_max + torch.log(stats[0])
                if token_loss is not None:
                    token_loss[s:e] = (lse - stats[1]) * row_weight
                if loss_only:
                    loss_sum += ((lse - stats[1]) * row_weight).sum()
                    del logits
                    continue

                chunk_loss, gh, grad_logits = _compiled(_vp_grads, device)(
                    logits, lse, stats[1], row_weight, safe, owned, w, softcap
                )
                loss_sum += chunk_loss
                grad_hidden[s:e] = gh
                if grad_weight is not None and device.type == "cuda":
                    torch.addmm(
                        grad_weight, grad_logits.t(), hidden[s:e],
                        out_dtype=torch.float32, out=grad_weight,
                    )
                elif grad_weight is not None:
                    # the out_dtype overload is cuda-only
                    grad_weight.addmm_(grad_logits.t().float(), hidden[s:e].float())
                del logits, grad_logits

        n_valid = valid_all.sum().clamp_min(1)
        if loss_only:
            return loss_sum / n_valid
        # each rank holds the part of grad_hidden that flows through its rows
        all_reduce(grad_hidden, mesh, axis, "sum")

        return _stash_grads(ctx, loss_sum, n_valid, grad_hidden, grad_weight)

    @staticmethod
    def backward(ctx, grad_out):
        return (
            *_scaled_grads(ctx, grad_out), None, None, None, None, None, None, None, None, None
        )


def fused_linear_cross_entropy(
    hidden: torch.Tensor,        # (B, S, D) or (N, D)
    weight: torch.Tensor,        # (V, D) lm_head weight
    labels: torch.Tensor,        # (B, S) or (N,), already shifted
    ignore_index: int = -100,
    chunk_size: int = 1024,
    vocab_axis: tuple | None = None,
    weights: torch.Tensor | None = None,  # (B, S) or (N,) per-token loss weights
    softcap: float | None = None,         # the model's logit softcap, if it has one
    token_loss: torch.Tensor | None = None,  # (N,) fp32 out: each token's loss
) -> torch.Tensor:
    """
    vocab_axis=(mesh, axis): `weight` is this rank's slice of the vocab rows
    along that mesh axis (tensor parallel). `hidden` and `labels` are still
    the full, replicated ones, and every rank returns the same full loss.
    """
    if hidden.dim() == 3:
        hidden = hidden.reshape(-1, hidden.shape[-1])
        labels = labels.reshape(-1)
    if weights is not None:
        weights = weights.reshape(-1)
    # autocast doesn't reach inside the autograd.Function, so a hidden state
    # that arrives in fp32 (a model that doesn't cast its residual stream)
    # would run everything in fp32; a no-op when it is already cast
    if torch.is_autocast_enabled(hidden.device.type):
        hidden = hidden.to(torch.get_autocast_dtype(hidden.device.type))
    if vocab_axis is not None:
        mesh, axis = vocab_axis
        return _VocabParallelFusedLinearCE.apply(
            hidden, weight, labels, ignore_index, chunk_size, mesh, axis, weights,
            not torch.is_grad_enabled(), softcap, token_loss,
        )
    if not torch.is_grad_enabled():
        N = len(labels)
        V = weight.shape[0]
        w = weight.to(hidden.dtype)
        row_weight = _row_weights(labels, ignore_index, weights)
        loss_sum = hidden.new_zeros((), dtype=torch.float32)
        if _use_triton(hidden):
            buf_rows = min(chunk_size, N)
            logits_buf = torch.empty((buf_rows, V), dtype=hidden.dtype, device=hidden.device)
            losses_buf = torch.empty((buf_rows,), dtype=torch.float32, device=hidden.device)
            safe_labels = torch.where(labels != ignore_index, labels, -1).contiguous()
            row_weight = row_weight.contiguous()
            has_cap = softcap is not None
            cap_val = float(softcap) if has_cap else 1.0
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                c = end - start
                logits = logits_buf[:c]
                losses = losses_buf[:c]
                torch.mm(hidden[start:end], w.t(), out=logits)
                _ce_loss_only_kernel[(c,)](
                    logits, safe_labels[start:end], row_weight[start:end], losses,
                    V, logits.stride(0),
                    SOFTCAP=cap_val, HAS_SOFTCAP=has_cap,
                    BLOCK_V=4096, num_warps=8,
                )
                loss_sum += losses.sum()
                if token_loss is not None:
                    token_loss[start:end] = losses
        else:
            chunk_loss = _compiled(_chunk_loss, hidden.device)
            for start in range(0, N, chunk_size):
                rows = slice(start, start + chunk_size)
                chunk_sum, losses = chunk_loss(
                    hidden[rows], w, labels[rows], row_weight[rows], softcap
                )
                loss_sum += chunk_sum
                if token_loss is not None:
                    token_loss[rows] = losses
        return loss_sum / (labels != ignore_index).sum().clamp_min(1)
    return _FusedLinearCE.apply(
        hidden, weight, labels, ignore_index, chunk_size, weights, softcap, token_loss
    )
