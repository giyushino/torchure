"""
cached decoding of inkling 2 through the state protocol, on tiny cpu models in
fp32, against the full forward (`check` in tests/decode_state.py).

run: uv run tests/decode_inkling2.py

  attention  the reference's attend == sink_attention: relative bias, sink,
             window, and distances past the bias's reach
  decode     one-token steps give the full forward's logits: prompts longer
             than the window and than rel_extent, ragged, fed in pieces, 1 and
             3 passes, with the log scaling starting inside the prompt or
             inside the completion, with and without the logit softcap
  plan       one entry per visit
  compile    a layer's one-token step traces as one graph (moe stubbed: its
             cpu path is a python loop over the experts)
"""

import torch
from decode_state import TOL, build, check, random_prompts

from torchure.models.decode_state import ReferenceState, attend_dense
from torchure.models.inkling2.inkling2 import InklingMoE, sink_attention

# blocks of 2: a sliding and a full layer; the loop is layers 2..3
TINY = {
    "num_layers": 6, "emb_dim": 48, "num_heads": 4, "num_kv_heads": 2, "head_dim": 12,
    "vocab_size": 97, "block_size": 2, "loop_start": 2, "loop_end": 4, "num_passes": 3,
    "gate_rank": 8, "sliding_window": 6, "rel_dim": 4, "rel_extent": 5, "num_experts": 6,
    "experts_per_token": 2, "expert_dim": 32, "log_scale_floor": 8192,
}


def tiny(seed: int = 0, **overrides):
    model = build("inkling2_mini", {**TINY, **overrides}, seed)
    # the init leaves these uniform or zero, which would hide a wrong depth
    # mix, message or static tap
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("res_q", "message_q", "taps")):
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            elif name.endswith("rel_bank"):
                p.copy_(torch.randn(p.shape, generator=g))
        for name, b in model.named_buffers():
            if name.endswith("router_bias"):
                b.copy_(torch.randn(b.shape, generator=g) * 0.05)
    return model


def test_attention():
    torch.manual_seed(0)
    B, H, K, S, d = 2, 4, 2, 23, 8
    q, k, v = torch.randn(B, H, S, d), torch.randn(B, K, S, d), torch.randn(B, K, S, d)
    sink = torch.randn(B, H, S)
    distance = (torch.arange(S)[:, None] - torch.arange(S)).expand(B, S, S)
    for window, R in ((7, 7), (None, 5), (None, 40)):
        rel = torch.randn(B, H, S, R)
        want = sink_attention(q, k, v, rel, sink, window)
        allowed = distance >= 0
        if window is not None:
            allowed = allowed & (distance < window)
        got = attend_dense(q, k, v, distance, allowed, rel_logits=rel, sink=sink)
        assert (got - want).abs().max() < 1e-5, (window, R)
    print("ok  attention: attend_dense == sink_attention")


def test_decode():
    ragged = random_prompts((1, 5, 23, 9))
    cases = [
        {},
        {"num_passes": 1},
        {"log_scale_floor": 7, "log_scale_alpha": 1.0},      # crossed inside the longer prompts
        {"log_scale_floor": 28, "log_scale_alpha": 1.0},     # crossed while decoding the longest
        {"rel_extent": 64},
        {"logit_softcap": None},
        {"logit_softcap": 2.0},
    ]
    for case in cases:
        model = tiny(**case)
        gaps = (
            check(model, random_prompts((23,))),
            check(model, ragged),
            check(model, ragged, chunks=(4, 1, 7)),
            check(model, ragged, chunks=(1,)),
        )
        print(f"ok  inkling2 {case or ''}: largest logit gap {max(gaps):.1e} (limit {TOL:.0e})")

    # the scaling is really exercised: another floor gives other logits
    ids = torch.tensor(random_prompts((23,)))
    with torch.no_grad():
        a, b = (tiny(log_scale_floor=f, log_scale_alpha=1.0)(ids) for f in (7, 8192))
    assert (a - b).abs().max() > 1e-2


def test_plan():
    for passes in (1, 3):
        model = tiny(num_passes=passes)
        plan = model.decode_plan()
        assert len(plan) == model.depth == 6 + 2 * (passes - 1)
        assert [visit["kv"].window for visit in plan] == [6, None] * (model.depth // 2)
        assert all(set(visit) == {"kv", "k", "v", "attn_out", "ffn_out"} for visit in plan)
    print("ok  plan: one entry per visit")


def test_compile():
    """every visit's one-token step, compiled without a graph break, == eager."""
    prompt, token = torch.tensor(random_prompts((9,))), torch.tensor([[3]])
    routed = InklingMoE.forward
    InklingMoE.forward = lambda self, x: x * 0.5
    try:
        out = []
        for compiled in (False, True):
            model = tiny(log_scale_floor=7)
            state = ReferenceState(model.decode_plan(), 1, 16)
            state.run(model, prompt)
            if compiled:
                for layer in model.layers():
                    layer.forward = torch.compile(layer.forward, backend="eager", fullgraph=True)
            # (padding positions need nonzero(), whose size is data: the
            # reference's own indexing, not the model's, so it is replaced)
            out.append(_step(model, state, token))
    finally:
        InklingMoE.forward = routed
    assert torch.equal(*out), (out[0] - out[1]).abs().max()
    print("ok  compile: a layer's step is one graph")


class _OneToken:
    """a visit for S = 1 with fixed shapes, on a ReferenceState's tensors."""

    def __init__(self, state: ReferenceState, index: int):
        self.position_ids, self.valid = state.position_ids, None
        self.data = {name: state.data[index, name] for name in state.plan[index]}
        self.window = state.plan[index]["kv"].window

    def attend(self, name, q, k, v, *, scale=None, rel_logits=None, sink=None):
        keys, values = self.data[name]
        at = self.position_ids[:, 0]
        row = torch.arange(at.size(0))
        keys = keys.index_put((row, torch.arange(keys.size(1))[:, None], at), k[:, :, 0].transpose(0, 1))
        values = values.index_put((row, torch.arange(keys.size(1))[:, None], at), v[:, :, 0].transpose(0, 1))
        distance = self.position_ids[:, :, None] - torch.arange(keys.size(2))
        allowed = distance >= 0
        if self.window is not None:
            allowed = allowed & (distance < self.window)
        return attend_dense(q, keys, values, distance, allowed,
                            scale=scale, rel_logits=rel_logits, sink=sink)

    def conv(self, name, x):
        return torch.cat([self.data[name], x], dim=1)


def _step(model, state: ReferenceState, token: torch.Tensor) -> torch.Tensor:
    class OneToken:
        position_ids, valid = None, None

        def visit(self, index):
            return _OneToken(state, index)

    state.begin(token)
    with torch.no_grad():
        return model(token, state=OneToken())


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_attention()
    test_decode()
    test_plan()
    test_compile()
    print("all inkling2 decode tests passed")
