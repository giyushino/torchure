"""
fused Triton residual-add + RMSNorm (`h = x + r; y = rmsnorm(h, w, eps)`).

fusing the residual add and norm2 into one custom op keeps the forward in a
single HBM pass and collapses norm2 backward + residual-branch add + weight-grad
reduction (which inductor splits into multiple passes + reduce_kernel launches)
into one pass writing `dx` once for both residual branches.

registered as torch.library.custom_ops so torch.compile keeps each block in one
graph with no graph breaks.
"""

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def _use_fused(x: torch.Tensor, r: torch.Tensor, norm: nn.RMSNorm) -> bool:
    if not _HAS_TRITON or not x.is_cuda or norm.weight is None:
        return False
    if x.shape != r.shape or x.dtype != r.dtype or x.numel() == 0:
        return False
    D = x.shape[-1]
    return 0 < D <= 8192


if _HAS_TRITON:

    @triton.jit
    def _add_rmsnorm_fwd_kernel(
        X, R, W, H, Y, RSTD,
        stride_x, stride_r, stride_h, stride_y,
        N, D, eps,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < N
        cols = tl.arange(0, BLOCK_D)
        cmask = cols < D
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        mask = rmask[:, None] & cmask[None, :]
        x = tl.load(X + rows[:, None] * stride_x + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + rows[:, None] * stride_r + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(H + rows[:, None] * stride_h + cols[None, :], h, mask=mask)
        rstd = tl.math.rsqrt(tl.sum(h * h, axis=1) / D + eps)
        tl.store(RSTD + rows, rstd, mask=rmask)
        tl.store(Y + rows[:, None] * stride_y + cols[None, :], h * rstd[:, None] * w[None, :], mask=mask)

    @triton.jit
    def _add_rmsnorm_bwd_kernel(
        DH, DY, H, W, RSTD, DX, DW_PART,
        stride_dh, stride_dy, stride_h, stride_dx,
        N, D,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_D)
        cmask = cols < D
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK_D,), dtype=tl.float32)
        r0 = pid * ROWS_PER_CTA
        r1 = tl.minimum(r0 + ROWS_PER_CTA, N)
        for row0 in range(r0, r1, BLOCK_M):
            rows = row0 + tl.arange(0, BLOCK_M)
            rmask = rows < r1
            mask = rmask[:, None] & cmask[None, :]
            dh = tl.load(DH + rows[:, None] * stride_dh + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + rows[:, None] * stride_dy + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            h = tl.load(H + rows[:, None] * stride_h + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD + rows, mask=rmask, other=0.0).to(tl.float32)
            xhat = h * rstd[:, None]
            dw += tl.sum(dy * xhat, axis=0)
            g = dy * w[None, :]
            dot = tl.sum(g * xhat, axis=1) / D
            dx = dh + rstd[:, None] * (g - xhat * dot[:, None])
            tl.store(DX + rows[:, None] * stride_dx + cols[None, :], dx, mask=mask)
        tl.store(DW_PART + pid * D + cols, dw, mask=cmask)

    @torch.library.custom_op("torchure::add_rmsnorm_fwd", mutates_args=())
    def _add_rmsnorm_fwd_op(
        x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = x.shape
        D = shape[-1]
        x2 = x.reshape(-1, D).contiguous()
        r2 = r.reshape(-1, D).contiguous()
        N = x2.shape[0]
        h = torch.empty_like(x2)
        y = torch.empty_like(x2)
        rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
        BD = triton.next_power_of_2(D)
        BM = 4 if BD <= 1024 else 1
        _add_rmsnorm_fwd_kernel[(triton.cdiv(N, BM),)](
            x2, r2, w.contiguous(), h, y, rstd,
            x2.stride(0), r2.stride(0), h.stride(0), y.stride(0),
            N, D, eps, BLOCK_M=BM, BLOCK_D=BD, num_warps=4,
        )
        return h.view(shape), y.view(shape), rstd

    @_add_rmsnorm_fwd_op.register_fake
    def _(x, r, w, eps):
        return (
            torch.empty_like(x),
            torch.empty_like(x),
            torch.empty((x.numel() // x.shape[-1],), dtype=torch.float32, device=x.device),
        )

    @torch.library.custom_op("torchure::add_rmsnorm_bwd", mutates_args=())
    def _add_rmsnorm_bwd_op(
        dh: torch.Tensor, dy: torch.Tensor, h: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = h.shape
        D = shape[-1]
        dh2 = dh.reshape(-1, D).contiguous()
        dy2 = dy.reshape(-1, D).contiguous()
        h2 = h.reshape(-1, D).contiguous()
        N = h2.shape[0]
        dx = torch.empty_like(h2)
        BD = triton.next_power_of_2(D)
        BM = 4 if BD <= 1024 else 2
        target = 1024 if BD <= 1024 else 264
        nc = max(1, min(triton.cdiv(N, BM), target))
        rpc = ((N + nc - 1) // nc + BM - 1) // BM * BM
        nc = (N + rpc - 1) // rpc
        dwp = torch.empty((nc, D), dtype=torch.float32, device=h.device)
        _add_rmsnorm_bwd_kernel[(nc,)](
            dh2, dy2, h2, w.contiguous(), rstd, dx, dwp,
            dh2.stride(0), dy2.stride(0), h2.stride(0), dx.stride(0),
            N, D, ROWS_PER_CTA=rpc, BLOCK_M=BM, BLOCK_D=BD, num_warps=4,
        )
        return dx.view(shape), dwp.sum(dim=0).to(w.dtype)

    @_add_rmsnorm_bwd_op.register_fake
    def _(dh, dy, h, w, rstd):
        return torch.empty_like(h), torch.empty_like(w)

    def _setup_ar_ctx(ctx, inputs, output):
        _x, _r, w, _eps = inputs
        h, _y, rstd = output
        ctx.save_for_backward(h, w, rstd)

    def _bwd_ar(ctx, grad_h, grad_y, _grad_rstd):
        h, w, rstd = ctx.saved_tensors
        dx, dw = _add_rmsnorm_bwd_op(grad_h, grad_y, h, w, rstd)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dx if ctx.needs_input_grad[1] else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
        )

    _add_rmsnorm_fwd_op.register_autograd(_bwd_ar, setup_context=_setup_ar_ctx)


def add_rmsnorm(
    x: torch.Tensor, r: torch.Tensor, norm: nn.RMSNorm
) -> tuple[torch.Tensor, torch.Tensor]:
    """return `(x + r, norm(x + r))` in one fused pass on CUDA."""
    if _use_fused(x, r, norm):
        eps = float(norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps)
        h, y, _ = _add_rmsnorm_fwd_op(x, r, norm.weight, eps)
        return h, y
    h = x + r
    return h, norm(h)
