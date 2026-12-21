"""
hand-written triton kernels vs the pytorch they replace: values and every
gradient, for QK-norm + RoPE and the KDA scan. one cuda gpu.

the kernels carry their own backwards, so nothing else would notice a wrong
gradient: ci has no cuda and only ever runs the pytorch paths. the fused loss
kernels are checked the same way in tests/fused_linear_ce.py.
run: uv run --no-sync tests/triton_kernels.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchure.kernels import set_triton_kernels
from torchure.models import rope_triton
from torchure.models.kimi_k31 import kda_triton
from torchure.models.kimi_k31.kimi_k31 import KDA_CHUNK, _kda_reference, _kda_scan
from torchure.models.layers import apply_rotary
from torchure.models.rope_triton import qk_rmsnorm_rope

DEVICE = "cuda"


def rel(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.double(), want.double()
    return ((got - want).norm() / want.norm().clamp_min(1e-12)).item()


def compare(name: str, got: dict, want: dict, tol: float, **loose: float) -> None:
    errors = {k: rel(got[k], want[k]) for k in want}
    print(f"{name}: " + " ".join(f"{k}={e:.1e}" for k, e in errors.items()))
    for k, e in errors.items():
        limit = loose.get(k, tol)
        assert e < limit, f"{name}: {k} rel err {e:.2e} >= {limit:.0e}"  # nan fails too


def rope_tables(B: int, S: int, D: int) -> tuple[torch.Tensor, torch.Tensor]:
    # a different start per row, as doc_mask's restarted positions give
    pos = torch.arange(S, device=DEVICE) + 17 * torch.arange(B, device=DEVICE)[:, None]
    freq = 10000.0 ** (-torch.arange(0, D, 2, device=DEVICE) / D)
    angle = pos[..., None] * freq
    angle = torch.cat((angle, angle), dim=-1)[:, None]          # (B, 1, S, D)
    return angle.cos(), angle.sin()


def check_qk(B, S, H, D, dtype, tol, batched=False, strided=False, compiled=False):
    torch.manual_seed(0)
    cos, sin = rope_tables(B if batched else 1, S, D)
    x0 = torch.randn(B, S, H, D, device=DEVICE, dtype=dtype)
    cotangent = torch.randn(B, H, S, D, device=DEVICE, dtype=dtype)
    w0 = 1 + 0.3 * torch.randn(D, device=DEVICE)

    def run(fn, dtype, strided=False):
        norm = nn.RMSNorm(D, eps=1e-6, device=DEVICE)
        with torch.no_grad():
            norm.weight.copy_(w0)
        x = x0.to(dtype).requires_grad_()
        # (B, H, S, D) storage behind a (B, S, H, D) view: not contiguous
        arg = x.transpose(1, 2).contiguous().transpose(1, 2) if strided else x
        y = fn(arg, norm, cos, sin)
        y.backward(cotangent.to(dtype))
        return {"y": y.detach(), "dx": x.grad, "dw": norm.weight.grad}

    assert rope_triton._use_fused(x0, cos), "the kernel would not run: this checks nothing"
    fn = torch.compile(qk_rmsnorm_rope, fullgraph=True) if compiled else qk_rmsnorm_rope
    want = run(lambda x, norm, c, s: apply_rotary(norm(x.transpose(1, 2)), c, s), torch.float32)
    compare(
        f"qk norm+rope B={B} S={S} H={H} D={D} {str(dtype)[6:]}"
        f"{' batched' * batched}{' strided' * strided}{' compiled' * compiled}",
        run(fn, dtype, strided), want, tol,
    )


def check_kda(S, D, floor, tol):
    torch.manual_seed(0)
    B, H = 2, 3
    shape = (B, S, H, D)
    q = F.normalize(torch.randn(shape, device=DEVICE), dim=-1)
    k = F.normalize(torch.randn(shape, device=DEVICE), dim=-1)
    v = torch.randn(shape, device=DEVICE)
    beta = torch.rand(shape[:3], device=DEVICE)
    log_alpha = -2 * torch.rand(shape, device=DEVICE)
    if floor:  # half the channels pinned at the -5 floor, the rest barely decaying
        log_alpha = torch.where(torch.rand(shape, device=DEVICE) < 0.5, -5.0, log_alpha * 1e-3)
    cotangent = torch.randn(shape, device=DEVICE)

    def run(fn, dtype):
        ins = {n: t.detach().to(dtype).requires_grad_() for n, t in
               (("q", q), ("k", k), ("v", v), ("log_alpha", log_alpha), ("beta", beta))}
        y = fn(*ins.values())
        y.backward(cotangent.to(y.dtype))
        return {"y": y.detach(), **{f"d{n}": t.grad for n, t in ins.items()}}

    assert kda_triton.can_use_triton_kda(q, v, KDA_CHUNK), "the kernel would not run: this checks nothing"
    # at the floor the chunked scan loses dlog_alpha to fp32 cancellation in the
    # summed decays: the pytorch path is itself 2.5e-2 off this fp64 reference
    loose = {"dlog_alpha": 1e-1} if floor else {}
    compare(f"kda S={S} D={D} {'floor' if floor else 'mild'}",
            run(_kda_scan, torch.float32), run(_kda_reference, torch.float64), tol, **loose)


def check_switch():
    """`triton_kernels: false` reaches every call site, compiled blocks included."""
    x = torch.randn(2, 8, 4, 64, device=DEVICE)
    cos, sin = rope_tables(1, 8, 64)
    norm = nn.RMSNorm(64, eps=1e-6, device=DEVICE)
    graphs = []

    def capture(gm, _inputs):
        graphs.append(gm.code)
        return gm

    fn = torch.compile(qk_rmsnorm_rope, backend=capture)
    try:
        fn(x, norm, cos, sin)
        set_triton_kernels(False)
        assert not kda_triton.can_use_triton_kda(x, x, KDA_CHUNK)
        got = fn(x, norm, cos, sin)
    finally:
        set_triton_kernels(True)
    assert torch.equal(got, apply_rotary(norm(x.transpose(1, 2)), cos, sin))
    assert [("qk_rmsnorm_rope_fwd" in code) for code in graphs] == [True, False], "no retrace on the switch"
    print("switch: off runs the pytorch path, compiled code retraces")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "needs a cuda gpu"
    # fp32 is the tight check of the math; bf16 is what training runs
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        check_qk(2, 129, 16, 64, dtype, tol)
        check_qk(2, 129, 20, 128, dtype, tol, batched=True)   # heads not a multiple of the tile
        check_qk(3, 1, 3, 32, dtype, tol)                     # one token, as in cached decode
        check_qk(2, 64, 4, 64, dtype, tol, strided=True)
        check_qk(2, 129, 16, 64, dtype, tol, batched=True, compiled=True)
        check_qk(4, 2048, 16, 64, dtype, tol)                 # many rows per backward program
    for D in (32, 64, 128):
        for S in (64, 150):                                   # one chunk; a ragged tail
            check_kda(S, D, floor=False, tol=2e-3)
            check_kda(S, D, floor=True, tol=2e-3)
    check_switch()
    print("all triton kernel checks passed")
