"""
fused BSHD QK-RMSNorm+RoPE Triton kernel (with pure-PyTorch fallback).

running per-head q_norm / k_norm and rotary embeddings in contiguous (B, S, H, D)
layout and handing a zero-copy `.transpose(1, 2)` view to SDPA avoids the
(B, S, H, D) <-> (B, H, S, D) transposes around cuDNN FlashAttention and fuses
norm + rope (fwd and bwd) into a single HBM pass.

registered as torch.library.custom_ops so torch.compile keeps each block in one
graph with no graph breaks.
"""

import torch
import torch.nn as nn

from torchure.kernels import triton_kernels_enabled
from torchure.models.layers import apply_rotary

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def _use_fused(x: torch.Tensor, cos: torch.Tensor) -> bool:
    if not _HAS_TRITON or not triton_kernels_enabled() or not x.is_cuda:
        return False
    if x.dim() != 4 or cos.dim() != 4:
        return False
    B, S, H, D = x.shape
    if B == 0 or S == 0 or H == 0:
        return False
    if D < 2 or D > 256 or (D & (D - 1)) != 0:
        return False
    return cos.shape[1] == 1 and cos.shape[2] == S and cos.shape[3] == D and cos.shape[0] in (1, B)


if _HAS_TRITON:

    @triton.jit
    def _qk_rmsnorm_rope_fwd_kernel(
        X, W, COS, SIN, Y, RSTD,
        stride_xb, stride_xs, stride_xh,
        stride_cb, stride_cs,
        stride_yb, stride_ys, stride_yh,
        BS, S, H, eps,
        D: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK_H: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        d_offs = tl.arange(0, HALF)

        w1 = tl.load(W + d_offs).to(tl.float32)
        w2 = tl.load(W + HALF + d_offs).to(tl.float32)

        t0 = pid_t * ROWS_PER_CTA
        t1 = tl.minimum(t0 + ROWS_PER_CTA, BS)
        for bs in range(t0, t1):
            b = bs // S
            s = bs - b * S
            c = tl.load(COS + b * stride_cb + s * stride_cs + d_offs).to(tl.float32)
            sn = tl.load(SIN + b * stride_cb + s * stride_cs + d_offs).to(tl.float32)

            bx = X + b * stride_xb + s * stride_xs + h_offs[:, None] * stride_xh
            x1 = tl.load(bx + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(bx + HALF + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)

            ss = tl.sum(x1 * x1 + x2 * x2, axis=1)
            rstd = tl.math.rsqrt(ss / D + eps)
            tl.store(RSTD + bs * H + h_offs, rstd, mask=h_mask)

            n1 = x1 * rstd[:, None] * w1[None, :]
            n2 = x2 * rstd[:, None] * w2[None, :]

            by = Y + b * stride_yb + s * stride_ys + h_offs[:, None] * stride_yh
            tl.store(by + d_offs[None, :], n1 * c[None, :] - n2 * sn[None, :], mask=h_mask[:, None])
            tl.store(by + HALF + d_offs[None, :], n2 * c[None, :] + n1 * sn[None, :], mask=h_mask[:, None])

    @triton.jit
    def _qk_rmsnorm_rope_bwd_kernel(
        DY, X, W, COS, SIN, RSTD, DX, DW_PART,
        stride_dyb, stride_dys, stride_dyh,
        stride_xb, stride_xs, stride_xh,
        stride_cb, stride_cs,
        stride_dxb, stride_dxs, stride_dxh,
        BS, S, H,
        D: tl.constexpr,
        HALF: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        d_offs = tl.arange(0, HALF)

        w1 = tl.load(W + d_offs).to(tl.float32)
        w2 = tl.load(W + HALF + d_offs).to(tl.float32)
        dw1 = tl.zeros((HALF,), dtype=tl.float32)
        dw2 = tl.zeros((HALF,), dtype=tl.float32)

        t0 = pid_t * ROWS_PER_CTA
        t1 = tl.minimum(t0 + ROWS_PER_CTA, BS)
        for bs in range(t0, t1):
            b = bs // S
            s = bs - b * S
            c = tl.load(COS + b * stride_cb + s * stride_cs + d_offs).to(tl.float32)
            sn = tl.load(SIN + b * stride_cb + s * stride_cs + d_offs).to(tl.float32)
            rstd = tl.load(RSTD + bs * H + h_offs, mask=h_mask, other=0.0).to(tl.float32)

            bdy = DY + b * stride_dyb + s * stride_dys + h_offs[:, None] * stride_dyh
            dy1 = tl.load(bdy + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            dy2 = tl.load(bdy + HALF + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)

            dn1 = dy1 * c[None, :] + dy2 * sn[None, :]
            dn2 = dy2 * c[None, :] - dy1 * sn[None, :]

            bx = X + b * stride_xb + s * stride_xs + h_offs[:, None] * stride_xh
            x1 = tl.load(bx + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
            x2 = tl.load(bx + HALF + d_offs[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)

            xh1 = x1 * rstd[:, None]
            xh2 = x2 * rstd[:, None]
            dw1 += tl.sum(tl.where(h_mask[:, None], dn1 * xh1, 0.0), axis=0)
            dw2 += tl.sum(tl.where(h_mask[:, None], dn2 * xh2, 0.0), axis=0)

            g1 = dn1 * w1[None, :]
            g2 = dn2 * w2[None, :]
            dot = tl.sum(g1 * xh1 + g2 * xh2, axis=1) / D

            bdx = DX + b * stride_dxb + s * stride_dxs + h_offs[:, None] * stride_dxh
            tl.store(bdx + d_offs[None, :], rstd[:, None] * (g1 - xh1 * dot[:, None]), mask=h_mask[:, None])
            tl.store(bdx + HALF + d_offs[None, :], rstd[:, None] * (g2 - xh2 * dot[:, None]), mask=h_mask[:, None])

        part_id = pid_t * tl.num_programs(1) + pid_h
        tl.store(DW_PART + part_id * D + d_offs, dw1)
        tl.store(DW_PART + part_id * D + HALF + d_offs, dw2)

    @torch.library.custom_op("torchure::qk_rmsnorm_rope_fwd", mutates_args=())
    def _qk_rmsnorm_rope_fwd_op(
        x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.stride(-1) != 1:
            x = x.contiguous()
        B, S, H, D = x.shape
        BS = B * S
        y = torch.empty((B, S, H, D), dtype=x.dtype, device=x.device)
        rstd = torch.empty((BS, H), dtype=torch.float32, device=x.device)
        cos2 = cos.squeeze(1)
        sin2 = sin.squeeze(1)
        if cos2.stride(-1) != 1:
            cos2 = cos2.contiguous()
        if sin2.stride(-1) != 1:
            sin2 = sin2.contiguous()
        stride_cb = 0 if cos2.shape[0] == 1 else cos2.stride(0)
        BLOCK_H = min(triton.next_power_of_2(H), 16)
        nh = triton.cdiv(H, BLOCK_H)
        rows_per_cta = 2
        _qk_rmsnorm_rope_fwd_kernel[(triton.cdiv(BS, rows_per_cta), nh)](
            x, w.contiguous(), cos2, sin2, y, rstd,
            x.stride(0), x.stride(1), x.stride(2),
            stride_cb, cos2.stride(1),
            y.stride(0), y.stride(1), y.stride(2),
            BS, S, H, eps, D=D, HALF=D // 2, BLOCK_H=BLOCK_H, ROWS_PER_CTA=rows_per_cta,
            num_warps=4,
        )
        return y, rstd

    @_qk_rmsnorm_rope_fwd_op.register_fake
    def _(x, w, cos, sin, eps):
        B, S, H, D = x.shape
        return (
            torch.empty((B, S, H, D), dtype=x.dtype, device=x.device),
            torch.empty((B * S, H), dtype=torch.float32, device=x.device),
        )

    @torch.library.custom_op("torchure::qk_rmsnorm_rope_bwd", mutates_args=())
    def _qk_rmsnorm_rope_bwd_op(
        dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if dy.stride(-1) != 1:
            dy = dy.contiguous()
        if x.stride(-1) != 1:
            x = x.contiguous()
        B, S, H, D = x.shape
        BS = B * S
        dx = torch.empty((B, S, H, D), dtype=x.dtype, device=x.device)
        cos2 = cos.squeeze(1)
        sin2 = sin.squeeze(1)
        if cos2.stride(-1) != 1:
            cos2 = cos2.contiguous()
        if sin2.stride(-1) != 1:
            sin2 = sin2.contiguous()
        stride_cb = 0 if cos2.shape[0] == 1 else cos2.stride(0)
        BLOCK_H = min(triton.next_power_of_2(H), 16)
        nh = triton.cdiv(H, BLOCK_H)
        n_t = max(1, min(BS, 1024 // nh))
        rows_per_cta = (BS + n_t - 1) // n_t
        n_t = (BS + rows_per_cta - 1) // rows_per_cta
        dw_part = torch.empty((n_t * nh, D), dtype=torch.float32, device=x.device)
        _qk_rmsnorm_rope_bwd_kernel[(n_t, nh)](
            dy, x, w.contiguous(), cos2, sin2, rstd, dx, dw_part,
            dy.stride(0), dy.stride(1), dy.stride(2),
            x.stride(0), x.stride(1), x.stride(2),
            stride_cb, cos2.stride(1),
            dx.stride(0), dx.stride(1), dx.stride(2),
            BS, S, H, D=D, HALF=D // 2, ROWS_PER_CTA=rows_per_cta, BLOCK_H=BLOCK_H,
            num_warps=4,
        )
        return dx, dw_part.sum(dim=0).to(w.dtype)

    @_qk_rmsnorm_rope_bwd_op.register_fake
    def _(dy, x, w, cos, sin, rstd):
        B, S, H, D = x.shape
        return torch.empty((B, S, H, D), dtype=x.dtype, device=x.device), torch.empty_like(w)

    def _setup_qk_ctx(ctx, inputs, output):
        x, w, cos, sin, _eps = inputs
        _, rstd = output
        ctx.save_for_backward(x, w, cos, sin, rstd)

    def _bwd_qk(ctx, grad_y, _grad_rstd):
        x, w, cos, sin, rstd = ctx.saved_tensors
        dx, dw = _qk_rmsnorm_rope_bwd_op(grad_y, x, w, cos, sin, rstd)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
        )

    _qk_rmsnorm_rope_fwd_op.register_autograd(_bwd_qk, setup_context=_setup_qk_ctx)


def qk_rmsnorm_rope(
    x: torch.Tensor, norm: nn.RMSNorm, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """
    per-head rmsnorm + rope on `(B, S, H, D)`, returning `(B, H, S, D)` as a
    zero-copy transpose view. `cos`/`sin` are `(B_or_1, 1, S, D)`.
    """
    if _use_fused(x, cos) and norm.weight is not None:
        eps = float(norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps)
        return _qk_rmsnorm_rope_fwd_op(x, norm.weight, cos, sin, eps)[0].transpose(1, 2)
    return apply_rotary(norm(x.transpose(1, 2)), cos, sin)
