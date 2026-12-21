"""
triton kernels for kimi delta attention's chunkwise scan (`_kda_scan`).

pure pytorch `_kda_scan` in `kimi_k31.py` spends ~60% of its time in the
intra-chunk pairwise decay matmuls, `torch.linalg.solve_triangular` (cuSOLVER
batched 64x64), and the python chunk-to-chunk state loop. this module replaces
those three pieces on cuda for chunk=64 and D divisible by 32:

  1. `_KDAIntraAB`: computes the strictly lower-triangular key-key decay matrix
     `a` and lower-triangular query-key decay matrix `aq` using `exp2` and
     factorized 16x16 tiles (off-diagonal via `tl.dot`, diagonal via a 16-step
     2d loop to avoid 3d register spills), with a zero-atomic backward.
  2. `_UnitTrilSolve64`: inverts each 64x64 unit-lower-triangular system via
     four 16x16 Neumann series blocks (exact for nilpotent strict lower
     triangular matrices) and solves with a batched matmul.
  3. `_KDAStateLoop`: runs the N-chunk state recurrence in registers, tiled
     across output columns (BV=32), with a matching reverse scan for backward.
"""

import torch
import torch.nn.functional as F

from torchure.kernels import triton_kernels_enabled

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_LOG2E = 1.4426950408889634


if HAS_TRITON:

    @triton.jit
    def _kda_intra_ab_fwd_kernel(
        Q, K, G2, A, AQ,
        C: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    ):
        chunk_id = tl.program_id(0)
        tile_id = tl.program_id(1)
        NT: tl.constexpr = C // BT
        ti = 0
        tj = 0
        rem = tile_id
        for r in tl.static_range(NT):
            if rem >= 0 and rem <= r:
                ti = r
                tj = rem
            rem -= r + 1

        t_offs = ti * BT + tl.arange(0, BT)
        i_offs = tj * BT + tl.arange(0, BT)
        base_cd = chunk_id * C * D
        base_cc = chunk_id * C * C

        if tj < ti:
            acc_a = tl.zeros((BT, BT), dtype=tl.float32)
            acc_aq = tl.zeros((BT, BT), dtype=tl.float32)
            for d0 in range(0, D, BD):
                d_offs = d0 + tl.arange(0, BD)
                q_t = tl.load(Q + base_cd + t_offs[:, None] * D + d_offs[None, :])
                k_t = tl.load(K + base_cd + t_offs[:, None] * D + d_offs[None, :])
                g_t = tl.load(G2 + base_cd + t_offs[:, None] * D + d_offs[None, :])
                k_i = tl.load(K + base_cd + i_offs[:, None] * D + d_offs[None, :])
                g_i = tl.load(G2 + base_cd + i_offs[:, None] * D + d_offs[None, :])
                g_r = tl.load(G2 + base_cd + (ti * BT) * D + d_offs)[None, :]
                e_t = tl.math.exp2(g_t - g_r)
                ke_i = k_i * tl.math.exp2(g_r - g_i)
                acc_a += tl.dot(k_t * e_t, tl.trans(ke_i), input_precision="tf32")
                acc_aq += tl.dot(q_t * e_t, tl.trans(ke_i), input_precision="tf32")
            tl.store(A + base_cc + t_offs[:, None] * C + i_offs[None, :], acc_a)
            tl.store(AQ + base_cc + t_offs[:, None] * C + i_offs[None, :], acc_aq)
        else:
            row_ids = tl.arange(0, BT)
            for j in range(0, BT):
                acc_a_col = tl.zeros((BT,), dtype=tl.float32)
                acc_aq_col = tl.zeros((BT,), dtype=tl.float32)
                col_idx = ti * BT + j
                for d0 in range(0, D, BD):
                    d_offs = d0 + tl.arange(0, BD)
                    q_t = tl.load(Q + base_cd + t_offs[:, None] * D + d_offs[None, :])
                    k_t = tl.load(K + base_cd + t_offs[:, None] * D + d_offs[None, :])
                    g_t = tl.load(G2 + base_cd + t_offs[:, None] * D + d_offs[None, :])
                    k_j = tl.load(K + base_cd + col_idx * D + d_offs)[None, :]
                    g_j = tl.load(G2 + base_cd + col_idx * D + d_offs)[None, :]
                    w = tl.math.exp2(tl.minimum(g_t - g_j, 0.0))
                    wk = w * k_j
                    acc_a_col += tl.sum(k_t * wk, axis=1)
                    acc_aq_col += tl.sum(q_t * wk, axis=1)
                acc_a_col = tl.where(row_ids > j, acc_a_col, 0.0)
                acc_aq_col = tl.where(row_ids >= j, acc_aq_col, 0.0)
                tl.store(A + base_cc + t_offs * C + col_idx, acc_a_col)
                tl.store(AQ + base_cc + t_offs * C + col_idx, acc_aq_col)

    @triton.jit
    def _kda_intra_ab_bwd_kernel(
        Q, K, G2, DA, DAQ,
        DQ, DK, DG,
        C: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
    ):
        chunk_id = tl.program_id(0)
        prog = tl.program_id(1)
        NT: tl.constexpr = C // BT
        ND: tl.constexpr = D // BD
        m = prog // ND
        db = prog % ND

        m_offs = m * BT + tl.arange(0, BT)
        d_offs = db * BD + tl.arange(0, BD)
        base_cd = chunk_id * C * D
        base_cc = chunk_id * C * C

        q_m = tl.load(Q + base_cd + m_offs[:, None] * D + d_offs[None, :])
        k_m = tl.load(K + base_cd + m_offs[:, None] * D + d_offs[None, :])
        g_m = tl.load(G2 + base_cd + m_offs[:, None] * D + d_offs[None, :])

        dq_m = tl.zeros((BT, BD), dtype=tl.float32)
        dk_m = tl.zeros((BT, BD), dtype=tl.float32)
        dg_m = tl.zeros((BT, BD), dtype=tl.float32)

        # row contributions (ti = m, tj < m)
        g_rm = tl.load(G2 + base_cd + (m * BT) * D + d_offs)[None, :]
        e_tm = tl.math.exp2(g_m - g_rm)
        for tj in range(0, m):
            i_offs = tj * BT + tl.arange(0, BT)
            da = tl.load(DA + base_cc + m_offs[:, None] * C + i_offs[None, :])
            daq = tl.load(DAQ + base_cc + m_offs[:, None] * C + i_offs[None, :])
            k_i = tl.load(K + base_cd + i_offs[:, None] * D + d_offs[None, :])
            g_i = tl.load(G2 + base_cd + i_offs[:, None] * D + d_offs[None, :])
            ke_i = k_i * tl.math.exp2(g_rm - g_i)
            g_kte = tl.dot(da, ke_i, input_precision="tf32")
            g_qte = tl.dot(daq, ke_i, input_precision="tf32")
            dk_m += g_kte * e_tm
            dq_m += g_qte * e_tm
            dg_m += (g_kte * k_m + g_qte * q_m) * e_tm

        # diagonal tile (ti = m, tj = m) in 2d registers (no 3d register spill)
        row_ids = tl.arange(0, BT)
        for j in range(0, BT):
            col_idx = m * BT + j
            da_col = tl.load(DA + base_cc + m_offs * C + col_idx)
            daq_col = tl.load(DAQ + base_cc + m_offs * C + col_idx)
            da_c = tl.where(row_ids > j, da_col, 0.0)[:, None]
            daq_c = tl.where(row_ids >= j, daq_col, 0.0)[:, None]

            k_j = tl.load(K + base_cd + col_idx * D + d_offs)[None, :]
            g_j = tl.load(G2 + base_cd + col_idx * D + d_offs)[None, :]
            w = tl.math.exp2(tl.minimum(g_m - g_j, 0.0))
            wk = w * k_j

            dk_m += da_c * wk
            dq_m += daq_c * wk
            base_tj = da_c * k_m + daq_c * q_m
            dw_w = base_tj * wk
            dg_m += dw_w

            col_dk = tl.sum(base_tj * w, axis=0)[None, :]
            col_dg = -tl.sum(dw_w, axis=0)[None, :]
            is_j = (row_ids == j)[:, None]
            dk_m = tl.where(is_j, dk_m + col_dk, dk_m)
            dg_m = tl.where(is_j, dg_m + col_dg, dg_m)

        # column contributions (ti > m, tj = m)
        for ti in range(m + 1, NT):
            t_offs = ti * BT + tl.arange(0, BT)
            da = tl.load(DA + base_cc + t_offs[:, None] * C + m_offs[None, :])
            daq = tl.load(DAQ + base_cc + t_offs[:, None] * C + m_offs[None, :])
            q_t = tl.load(Q + base_cd + t_offs[:, None] * D + d_offs[None, :])
            k_t = tl.load(K + base_cd + t_offs[:, None] * D + d_offs[None, :])
            g_t = tl.load(G2 + base_cd + t_offs[:, None] * D + d_offs[None, :])
            g_rt = tl.load(G2 + base_cd + (ti * BT) * D + d_offs)[None, :]
            e_t = tl.math.exp2(g_t - g_rt)
            e_i = tl.math.exp2(g_rt - g_m)
            g_kei = (
                tl.dot(tl.trans(da), k_t * e_t, input_precision="tf32")
                + tl.dot(tl.trans(daq), q_t * e_t, input_precision="tf32")
            )
            dk_m += g_kei * e_i
            dg_m -= g_kei * (k_m * e_i)

        tl.store(DQ + base_cd + m_offs[:, None] * D + d_offs[None, :], dq_m)
        tl.store(DK + base_cd + m_offs[:, None] * D + d_offs[None, :], dk_m)
        tl.store(DG + base_cd + m_offs[:, None] * D + d_offs[None, :], dg_m)

    @triton.jit
    def _inv16(L):
        eye = tl.where(tl.arange(0, 16)[:, None] == tl.arange(0, 16)[None, :], 1.0, 0.0)
        L2 = tl.dot(L, L, input_precision="ieee")
        L4 = tl.dot(L2, L2, input_precision="ieee")
        L8 = tl.dot(L4, L4, input_precision="ieee")
        M = tl.dot(eye - L, eye + L2, input_precision="ieee")
        M = tl.dot(M, eye + L4, input_precision="ieee")
        return tl.dot(M, eye + L8, input_precision="ieee")

    @triton.jit
    def _ld16(ptr, base, bi: tl.constexpr, bj: tl.constexpr):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        return tl.load(ptr + base + (bi * 16 + r[:, None]) * 64 + (bj * 16 + c[None, :]))

    @triton.jit
    def _st16(ptr, base, bi: tl.constexpr, bj: tl.constexpr, val):
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)
        tl.store(ptr + base + (bi * 16 + r[:, None]) * 64 + (bj * 16 + c[None, :]), val)

    @triton.jit
    def _unit_tril_inv64_kernel(L_ptr, M_ptr):
        cid = tl.program_id(0)
        base = cid * 64 * 64
        M00 = _inv16(_ld16(L_ptr, base, 0, 0))
        M11 = _inv16(_ld16(L_ptr, base, 1, 1))
        M22 = _inv16(_ld16(L_ptr, base, 2, 2))
        M33 = _inv16(_ld16(L_ptr, base, 3, 3))
        L10 = _ld16(L_ptr, base, 1, 0)
        L21 = _ld16(L_ptr, base, 2, 1)
        L32 = _ld16(L_ptr, base, 3, 2)
        L20 = _ld16(L_ptr, base, 2, 0)
        L31 = _ld16(L_ptr, base, 3, 1)
        L30 = _ld16(L_ptr, base, 3, 0)
        M10 = -tl.dot(tl.dot(M11, L10, input_precision="ieee"), M00, input_precision="ieee")
        M21 = -tl.dot(tl.dot(M22, L21, input_precision="ieee"), M11, input_precision="ieee")
        M32 = -tl.dot(tl.dot(M33, L32, input_precision="ieee"), M22, input_precision="ieee")
        M20 = -tl.dot(
            M22,
            tl.dot(L20, M00, input_precision="ieee") + tl.dot(L21, M10, input_precision="ieee"),
            input_precision="ieee",
        )
        M31 = -tl.dot(
            M33,
            tl.dot(L31, M11, input_precision="ieee") + tl.dot(L32, M21, input_precision="ieee"),
            input_precision="ieee",
        )
        M30 = -tl.dot(
            M33,
            tl.dot(L30, M00, input_precision="ieee")
            + tl.dot(L31, M10, input_precision="ieee")
            + tl.dot(L32, M20, input_precision="ieee"),
            input_precision="ieee",
        )
        _st16(M_ptr, base, 0, 0, M00)
        _st16(M_ptr, base, 1, 1, M11)
        _st16(M_ptr, base, 2, 2, M22)
        _st16(M_ptr, base, 3, 3, M33)
        _st16(M_ptr, base, 1, 0, M10)
        _st16(M_ptr, base, 2, 1, M21)
        _st16(M_ptr, base, 3, 2, M32)
        _st16(M_ptr, base, 2, 0, M20)
        _st16(M_ptr, base, 3, 1, M31)
        _st16(M_ptr, base, 3, 0, M30)

    @triton.jit
    def _kda_state_fwd_kernel(
        U0, WK, KL, DECAY, P, OUT0,
        STATES, U_OUT, OUT,
        N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, BV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        vj = tl.program_id(1)
        v_offs = vj * BV + tl.arange(0, BV)
        d_offs = tl.arange(0, D)
        c_offs = tl.arange(0, C)
        base_cd = bh * N * C * D
        base_dd = bh * N * D * D
        base_d = bh * N * D

        S = tl.zeros((D, BV), dtype=tl.float32)
        for c in range(N):
            tl.store(STATES + base_dd + c * D * D + d_offs[:, None] * D + v_offs[None, :], S)
            p_c = tl.load(P + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
            out0_c = tl.load(OUT0 + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :])
            tl.store(
                OUT + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :],
                out0_c + tl.dot(p_c, S, input_precision="tf32"),
            )
            if c < N - 1:
                wk_c = tl.load(WK + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
                u0_c = tl.load(U0 + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :])
                u_c = u0_c - tl.dot(wk_c, S, input_precision="tf32")
                tl.store(U_OUT + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :], u_c)
                dec_c = tl.load(DECAY + base_d + c * D + d_offs)
                kl_c = tl.load(KL + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
                S = dec_c[:, None] * S + tl.dot(tl.trans(kl_c), u_c, input_precision="tf32")

    @triton.jit
    def _kda_state_bwd_kernel(
        DOUT, P, WK, KL, DECAY, STATES,
        DU_OUT, DS_NEXT_OUT, D_DECAY_PARTIAL,
        N: tl.constexpr, C: tl.constexpr, D: tl.constexpr, BV: tl.constexpr, NV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        vj = tl.program_id(1)
        v_offs = vj * BV + tl.arange(0, BV)
        d_offs = tl.arange(0, D)
        c_offs = tl.arange(0, C)
        base_cd = bh * N * C * D
        base_dd = bh * N * D * D
        base_d = bh * N * D

        dS = tl.zeros((D, BV), dtype=tl.float32)
        for rev in range(N):
            c = N - 1 - rev
            p_c = tl.load(P + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
            dout_c = tl.load(DOUT + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :])
            if c < N - 1:
                tl.store(
                    DS_NEXT_OUT + base_dd + c * D * D + d_offs[:, None] * D + v_offs[None, :], dS
                )
                s_c = tl.load(STATES + base_dd + c * D * D + d_offs[:, None] * D + v_offs[None, :])
                tl.store(
                    D_DECAY_PARTIAL + (bh * NV + vj) * N * D + c * D + d_offs,
                    tl.sum(dS * s_c, axis=1),
                )
                kl_c = tl.load(KL + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
                du_c = tl.dot(kl_c, dS, input_precision="tf32")
                tl.store(DU_OUT + base_cd + c * C * D + c_offs[:, None] * D + v_offs[None, :], du_c)
                dec_c = tl.load(DECAY + base_d + c * D + d_offs)
                wk_c = tl.load(WK + base_cd + c * C * D + c_offs[:, None] * D + d_offs[None, :])
                dS = (
                    dec_c[:, None] * dS
                    - tl.dot(tl.trans(wk_c), du_c, input_precision="tf32")
                    + tl.dot(tl.trans(p_c), dout_c, input_precision="tf32")
                )
            else:
                dS = tl.dot(tl.trans(p_c), dout_c, input_precision="tf32")


class _KDAIntraAB(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, g):
        B, H, N, C, D = q.shape
        g2 = (g * _LOG2E).contiguous()
        a = torch.zeros((B, H, N, C, C), device=q.device, dtype=torch.float32)
        aq = torch.zeros((B, H, N, C, C), device=q.device, dtype=torch.float32)
        BT = 16
        NT = C // BT
        bd_fwd = 32 if D >= 32 else D
        _kda_intra_ab_fwd_kernel[(B * H * N, NT * (NT + 1) // 2)](
            q, k, g2, a, aq, C=C, D=D, BT=BT, BD=bd_fwd, num_warps=4,
        )
        ctx.save_for_backward(q, k, g2)
        return a, aq

    @staticmethod
    def backward(ctx, da, daq):
        q, k, g2 = ctx.saved_tensors
        B, H, N, C, D = q.shape
        da, daq = da.contiguous(), daq.contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dg = torch.empty_like(g2)
        BT = 16
        bd_bwd = 64 if D % 64 == 0 else 32
        NT, ND = C // BT, D // bd_bwd
        _kda_intra_ab_bwd_kernel[(B * H * N, NT * ND)](
            q, k, g2, da, daq, dq, dk, dg, C=C, D=D, BT=BT, BD=bd_bwd, num_warps=4,
        )
        return dq, dk, dg


class _UnitTrilSolve64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, L, rhs):
        with torch.amp.autocast("cuda", enabled=False):
            L = L.float().contiguous()
            rhs = rhs.float()
            M = torch.zeros_like(L)
            _unit_tril_inv64_kernel[(L.numel() // 4096,)](L, M, num_warps=4)
            sol = M @ rhs
        ctx.save_for_backward(M, sol)
        return sol

    @staticmethod
    def backward(ctx, dsol):
        M, sol = ctx.saved_tensors
        with torch.amp.autocast("cuda", enabled=False):
            dsol = dsol.float()
            drhs = M.transpose(-1, -2) @ dsol
            dL = -(drhs @ sol.transpose(-1, -2)).tril(-1)
        return dL, drhs


class _KDAStateLoop(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u0, wk, out0, p, kl, end_decay):
        B, H, N, C, D = u0.shape
        u0, wk, out0, p, kl = (t.float().contiguous() for t in (u0, wk, out0, p, kl))
        decay = end_decay.float().squeeze(-1).contiguous()
        states = torch.empty((B, H, N, D, D), device=u0.device, dtype=torch.float32)
        u_out = torch.zeros((B, H, N, C, D), device=u0.device, dtype=torch.float32)
        out = torch.empty((B, H, N, C, D), device=u0.device, dtype=torch.float32)
        BV = 32
        _kda_state_fwd_kernel[(B * H, D // BV)](
            u0, wk, kl, decay, p, out0, states, u_out, out,
            N=N, C=C, D=D, BV=BV, num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(p, wk, kl, decay, states, u_out)
        return out

    @staticmethod
    def backward(ctx, dout):
        p, wk, kl, decay, states, u_out = ctx.saved_tensors
        B, H, N, C, D = p.shape
        dout = dout.float().contiguous()
        BV = 32
        NV = D // BV
        du = torch.zeros((B, H, N, C, D), device=dout.device, dtype=torch.float32)
        dS_next = torch.zeros((B, H, N, D, D), device=dout.device, dtype=torch.float32)
        d_decay_part = torch.zeros((B * H, NV, N, D), device=dout.device, dtype=torch.float32)
        _kda_state_bwd_kernel[(B * H, NV)](
            dout, p, wk, kl, decay, states, du, dS_next, d_decay_part,
            N=N, C=C, D=D, BV=BV, NV=NV, num_warps=4, num_stages=2,
        )
        # share one read of `states` across dp and dwk
        with torch.amp.autocast("cuda", enabled=False):
            both = torch.cat([dout, -du], dim=-2) @ states.transpose(-1, -2)
            dp, dwk = both.split(C, dim=-2)
            dkl = u_out @ dS_next.transpose(-1, -2)
        d_decay = d_decay_part.sum(dim=1).view(B, H, N, D, 1)
        return du, dwk, dout, dp, dkl, d_decay


@torch.compile(dynamic=False)
def _kda_chunk_prep(q, k, v, log_alpha, beta, chunk: int):
    B, S, H, D = q.shape
    n = -(-S // chunk)
    pad = n * chunk - S

    def ch(t: torch.Tensor) -> torch.Tensor:
        t = t.float().transpose(1, 2)
        if pad:
            t = F.pad(t, (0, 0) * (t.dim() - 3) + (0, pad))
        return t.reshape(B, H, n, chunk, *t.shape[3:]).contiguous()

    qc = ch(q) * (D ** -0.5)
    kc, vc, lac, bc = ch(k), ch(v), ch(log_alpha), ch(beta)
    g = lac.cumsum(dim=3).contiguous()
    return qc, kc, vc, g, bc


@torch.compile(dynamic=False)
def _kda_prep_solve(k, v, g, beta, a):
    system = a * beta.unsqueeze(-1)
    decay = g.exp()
    rhs = beta.unsqueeze(-1) * torch.cat([v, k * decay], dim=-1)
    return system, decay, rhs


@torch.compile(dynamic=False)
def _kda_finish_intra(q, k, g, aq, decay, sol, d_v: int):
    u0, wk = sol.split([d_v, d_v], dim=-1)
    out0 = aq @ u0
    p = q * decay - aq @ wk
    kl = k * (g[..., -1:, :] - g).exp()
    end_decay = g[..., -1, :].exp().unsqueeze(-1)
    return (
        u0.contiguous(),
        wk.contiguous(),
        out0.contiguous(),
        p.contiguous(),
        kl.contiguous(),
        end_decay.contiguous(),
    )


def can_use_triton_kda(q: torch.Tensor, v: torch.Tensor, chunk: int) -> bool:
    D = q.shape[-1]
    return (
        HAS_TRITON
        and triton_kernels_enabled()
        and q.is_cuda
        and chunk == 64
        and D == v.shape[-1]
        and D >= 32
        and D % 32 == 0
        and (D & (D - 1)) == 0
    )


def kda_scan_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    chunk: int = 64,
) -> torch.Tensor:
    B, S, H, D = q.shape
    with torch.amp.autocast("cuda", enabled=False):
        qc, kc, vc, g, bc = _kda_chunk_prep(q, k, v, log_alpha, beta, chunk)
        a, aq = _KDAIntraAB.apply(qc, kc, g)
        system, decay, rhs = _kda_prep_solve(kc, vc, g, bc, a)
        sol = _UnitTrilSolve64.apply(system, rhs)
        u0, wk, out0, p, kl, end_decay = _kda_finish_intra(qc, kc, g, aq, decay, sol, vc.shape[-1])
        out = _KDAStateLoop.apply(u0, wk, out0, p, kl, end_decay)
    return out.reshape(B, H, -1, D)[:, :, :S].transpose(1, 2)
