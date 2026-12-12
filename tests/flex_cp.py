"""CUDA ring vs full fp32 attention: torchrun --standalone --nproc-per-node 2 tests/flex_cp.py"""

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from torchure.core.mesh import build_mesh
from torchure.parallelism.context_parallel import CP


def check(mesh, layout, causal=True, window=None, documents=False):
    cp = CP(mesh, layout=layout, causal=causal, doc_eos=1 if documents else None)
    cp.flex = True
    torch.manual_seed(42)
    seq = 512
    q, k, v, grad = [
        torch.randn(2, h, seq, 64, device="cuda", dtype=torch.bfloat16).float()
        for h in (4, 2, 2, 4)
    ]
    pos = torch.arange(seq, device="cuda")
    distance = pos[:, None] - pos[None, :]
    mask = distance >= 0 if causal else None
    if window:
        mask &= distance < window
    if documents:
        ids = torch.randint(0, 97, (2, seq), device="cuda")
        cp.set_documents(ids)
        doc = F.pad((ids[:, :-1] == 1).long(), (1, 0)).cumsum(1)
        mask = mask & (doc[:, None, :, None] == doc[:, None, None, :])

    full = [x.requires_grad_() for x in (q, k, v)]
    local = [cp.local(x.detach(), 2).bfloat16().requires_grad_() for x in full]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(*full, attn_mask=mask, enable_gqa=True)
    expected.backward(grad)
    actual = cp._ring_attention(*local, window=window)
    actual.backward(cp.local(grad, 2).bfloat16())
    for name, got, ref in zip(
        ("out", "dq", "dk", "dv"), [actual, *(x.grad for x in local)],
        [expected, *(x.grad for x in full)], strict=True,
    ):
        want = cp.local(ref.detach(), 2)
        error = (got.float() - want).norm() / want.norm()
        assert error < 0.02, (layout, causal, window, documents, name, error)
    print(dist.get_rank(), layout, causal, window, documents, "PASS")


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        mesh = build_mesh({"cp": 2})
        check(mesh, "zigzag")
        check(mesh, "contiguous")
        check(mesh, "zigzag", window=73, documents=True)
        check(mesh, "contiguous", causal=False)
    finally:
        dist.destroy_process_group()
