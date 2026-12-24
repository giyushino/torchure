"""
decoding kimi k3.1 through the state protocol (torchure/models/decode_state.py)
on tiny cpu models in fp32.

run: uv run tests/decode_kimi.py

  kda        _kda_scan resumed from a state, and the one-token _kda_step,
             against the step-by-step recurrence: outputs and final state, at
             lengths around the 64-token chunk and the 16-token sub-block
  model      prefill plus one-token steps against the training forward
             (tests/decode_state.check): ragged and chunked prompts, attn_res
             on and off, mla cached expanded and compact
  padding    a padded row leaves the state the row leaves alone, whatever the
             pad ids are
  compile    the one-token kda runs as one graph, shared by every kda layer,
             and the moe sort traces without a graph break
"""

import torch

from decode_state import TOL, build, check, decode, random_prompts
from torchure.models.decode_state import ConvSpec, KVSpec, RecurrentSpec, ReferenceState
from torchure.models.kimi_k31.kimi_k31 import (
    KDA_CHUNK,
    KDA_SUB,
    KimiDeltaAttention,
    _kda_reference,
    _kda_scan,
    _kda_step,
)
from torchure.models.moe import sort_by_expert

KIMI = {
    "num_layers": 5, "emb_dim": 64, "num_heads": 4, "head_dim": 16, "qk_nope_dim": 16,
    "qk_rope_dim": 8, "v_head_dim": 16, "q_lora_rank": 32, "kv_lora_rank": 24,
    "vocab_size": 97, "latent_dim": 32, "moe_dim": 32, "num_experts": 6,
    "experts_per_token": 2, "shared_dim": 32, "dense_dim": 96, "attn_res_block_size": 2,
}
# both sides of every boundary the scan has, plus one token
LENGTHS = (1, KDA_SUB - 1, KDA_SUB, KDA_SUB + 1, KDA_CHUNK - 1, KDA_CHUNK, KDA_CHUNK + 1,
           2 * KDA_CHUNK, 2 * KDA_CHUNK + KDA_SUB + 1)


def reference_with_state(q, k, v, log_alpha, beta):
    """_kda_reference's outputs, and its state read out column by column."""
    out = _kda_reference(q, k, v, log_alpha, beta)
    B, _, H, D = q.shape
    # a token that neither writes nor decays, asking for channel d: o = S[d]
    zero = torch.zeros(B, 1, H, D)
    rows = []
    for d in range(D):
        ask = zero.clone()
        ask[..., d] = D ** 0.5
        more = [torch.cat([a, b], 1) for a, b in
                ((q, ask), (k, zero), (v, zero), (log_alpha, zero), (beta, zero[..., 0]))]
        rows.append(_kda_reference(*more)[:, -1])
    return out, torch.stack(rows, dim=2)


def kda_inputs(S: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    B, H, D = 2, 3, 8
    unit = [torch.nn.functional.normalize(torch.randn(B, S, H, D, generator=g), dim=-1)
            for _ in range(2)]
    v = torch.randn(B, S, H, D, generator=g)
    log_alpha = -5 * torch.rand(B, S, H, D, generator=g) ** 4
    beta = torch.rand(B, S, H, generator=g)
    return (*unit, v, log_alpha, beta)


def test_kda():
    worst = 0.0
    for S in LENGTHS:
        inputs = kda_inputs(S)
        want, want_state = reference_with_state(*inputs)
        zeros = torch.zeros_like(want_state)
        runs = {"scan": _kda_scan(*inputs, state=zeros)}
        # resumed at an arbitrary cut
        cut = S // 3
        if cut:
            head, middle = _kda_scan(*(t[:, :cut] for t in inputs), state=zeros)
            tail, last = _kda_scan(*(t[:, cut:] for t in inputs), state=middle)
            runs["resumed"] = torch.cat([head, tail], 1), last
        state, outs = zeros, []
        for t in range(S):
            o, state = _kda_step(*(x[:, t : t + 1] for x in inputs), state)
            outs.append(o)
        runs["steps"] = torch.cat(outs, 1), state
        for name, (out, after) in runs.items():
            gap = max((out - want).abs().max().item(), (after - want_state).abs().max().item())
            assert gap < 1e-5, f"{name}, {S} tokens: {gap:.2e}"
            worst = max(worst, gap)
        assert torch.equal(_kda_scan(*inputs), runs["scan"][0]), "a zero state changes the scan"
        assert not zeros.any(), "the given state was modified"
    print(f"ok  kda: scan, resumed scan and single steps == the recurrence ({worst:.1e})")


def test_model():
    prompts = random_prompts(LENGTHS)
    for attn_res in (True, False):
        for compact in (True, False):
            model = build("kimi_k31", {**KIMI, "attn_res": attn_res})
            assert model.compact_mla, "compact is the default"
            model.compact_mla = compact
            gaps = (
                check(model, random_prompts((KDA_CHUNK + 3,))),
                check(model, prompts),
                check(model, prompts, chunks=(KDA_CHUNK, 1, 7, 33)),
                check(model, random_prompts((1, 3, 6)), chunks=(1,)),
            )
            print(f"ok  model: attn_res={attn_res}, compact={compact}: "
                  f"largest logit gap {max(gaps):.1e}")
    # the two caches against each other
    model.compact_mla = True
    tokens, logits = decode(model, prompts, 12)
    model.compact_mla = False
    other_tokens, other = decode(model, prompts, 12)
    assert tokens == other_tokens and (logits - other).abs().max() < TOL


def test_plan():
    model = build("kimi_k31", KIMI)
    plan = model.decode_plan()
    kda = {**{name: ConvSpec(64, 4) for name in "qkv"}, "s": RecurrentSpec((4, 16, 16))}
    assert plan == [kda, kda, kda, {"kv": KVSpec(1, 32, 24)}, {"kv": KVSpec(1, 32, 24)}]
    model.compact_mla = False
    assert model.decode_plan()[3] == {"kv": KVSpec(4, 24, 16)}
    try:
        build("kimi_k31", {**KIMI, "dsa_topk": 4}).decode_plan()
    except NotImplementedError:
        pass
    else:
        raise AssertionError("dsa_topk should refuse to decode")
    print("ok  plan: kda, compact and expanded mla, dsa refused")


@torch.no_grad()
def test_padding():
    """state after a padded row == state after the row alone, whatever the pad ids are."""
    model = build("kimi_k31", KIMI)
    prompts = random_prompts((3, KDA_SUB, KDA_CHUNK + 1, 90))
    width = 100
    states = []
    for fill in (0, 5):
        ids = torch.full((len(prompts), width), fill)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = torch.tensor(p)
        valid = torch.arange(width) < torch.tensor([len(p) for p in prompts])[:, None]
        state = ReferenceState(model.decode_plan(), len(prompts), width)
        state.run(model, ids, valid)
        states.append(state)
    for (visit, name), held in states[0].data.items():
        if name == "kv":
            continue    # stored by position: the padding was never written
        other = states[1].data[visit, name]
        assert torch.equal(held, other), f"visit {visit} {name!r} depends on the pad ids"
        for i, p in enumerate(prompts):
            alone = ReferenceState(model.decode_plan(), 1, width)
            alone.run(model, torch.tensor([p]))
            gap = (alone.data[visit, name][0] - held[i]).abs().max()
            assert gap < 1e-5, f"visit {visit} {name!r}, row {i}: {gap:.2e}"
    print("ok  padding: conv tails and recurrent state end at the last real token")


def test_sort_by_expert():
    g = torch.Generator().manual_seed(0)
    for N, k, experts in ((1, 1, 1), (7, 2, 6), (300, 4, 56), (5, 2, 40)):
        indices = torch.rand(N, experts, generator=g).topk(k, dim=-1).indices
        with torch.enable_grad():
            a = sort_by_expert(indices, experts)
        with torch.no_grad():
            b = sort_by_expert(indices, experts)
        for x, y in zip(a, b, strict=True):
            assert x.dtype == y.dtype and torch.equal(x, y)
    print("ok  sort_by_expert: the same pairs and counts with and without grad")


@torch.no_grad()
def test_compile():
    """a one-token kda block compiles to one graph, and blocks of a kind share it."""
    from torch._dynamo.testing import CompileCounter

    model = build("kimi_k31", {**KIMI, "num_layers": 4, "first_dense_layers": 4})
    prompt = torch.tensor(random_prompts((20,)))

    class Visit:
        """fixed storage, as an engine has"""
        position_ids, valid = None, None

        def __init__(self, held):
            self.held = held

        def conv(self, name, x):
            out = torch.cat([self.held[name], x], dim=1)
            self.held[name].copy_(out[:, 1:])
            return out

        def read(self, name):
            return self.held[name]

        def write(self, name, value):
            self.held[name].copy_(value)

    state = ReferenceState(model.decode_plan(), 1, 64)
    state.run(model, prompt)
    kda = [(i, b.attn) for i, b in enumerate(model.blocks)
           if isinstance(b.attn, KimiDeltaAttention)]
    assert len(kda) == 3
    counter = CompileCounter()
    x = torch.randn(1, 1, KIMI["emb_dim"])
    for i, attn in kda:
        held = {name: state.data[i, name].clone() for name in "qkvs"}
        eager, compiled = Visit(held), Visit({n: t.clone() for n, t in held.items()})
        run = torch.compile(attn.forward, backend=counter, fullgraph=True)
        for _ in range(3):
            a, b = attn(x, None, None, None, eager), run(x, None, None, None, compiled)
            assert torch.allclose(a, b, atol=1e-6)
        assert all(torch.allclose(eager.held[n], compiled.held[n], atol=1e-6) for n in held)
    assert counter.frame_count == 1, f"{counter.frame_count} graphs for 3 identical layers"

    indices = torch.rand(8, 6).topk(2, dim=-1).indices
    torch.compile(sort_by_expert, backend="eager", fullgraph=True)(indices, 6)
    print("ok  compile: the one-token kda is one graph, shared by its layers")


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_kda()
    test_plan()
    test_model()
    test_padding()
    test_sort_by_expert()
    test_compile()
    print("all kimi decoding tests passed")
