"""
cpu tests for the olmo3, kimi-k3.1, llama3 and inkling 2 mini model files.

run: uv run tests/models.py

covers the trainer contract both models have to satisfy (blocks / norm /
lm_head.weight / init_weights / tp_plan / activation_checkpointing /
return_final_hidden), the architecture invariants that make them not just
qwen3 with new names (olmo post-norm + 3:1 sliding:full + yarn; kimi
kda/mla hybrid + latent moe + situ-glu + block attn-res), and causality
of the kda scan / sliding window, which are the two places a silent
future leak would still train. inkling 2 mini: its chunked attention
against a dense reference, the loop (shared weights, every pass from the
same input, messages), and the logit softcap in the fused loss.
"""

import math

import torch
import torch.nn.functional as F
from torch._dynamo import config as dynamo_config

from torchure.core.meta import materialize
from torchure.inference.kv_cache import CachedDecoder
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.models.builder import build_model
from torchure.models.inkling2.inkling2 import (
    Inkling2,
    InklingCore,
    InklingMoE,
    MessageGate,
    sink_attention,
)
from torchure.models.kimi_k31.kimi_k31 import (
    KimiK31,
    LatentMoE,
    MultiHeadLatentAttention,
    SiTUMLP,
    _kda_reference,
    _kda_scan,
    situ_glu,
)
from torchure.models.llama3.llama3 import Llama3
from torchure.models.olmo3.olmo3 import Olmo3
from torchure.models.qwen3.qwen3 import Qwen3

OLMO_CFG = {
    "num_layers": 8, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
    "head_dim": 16, "vocab_size": 128, "ffn_dim": 128, "sliding_window": 4,
}
KIMI_CFG = {
    "num_layers": 8, "emb_dim": 64, "num_heads": 4, "head_dim": 16,
    "qk_nope_dim": 16, "qk_rope_dim": 8, "v_head_dim": 16,
    "q_lora_rank": 32, "kv_lora_rank": 16, "vocab_size": 128,
    "latent_dim": 32, "moe_dim": 32, "num_experts": 8,
    "experts_per_token": 2, "num_shared_experts": 1, "shared_dim": 32,
    "dense_dim": 128, "attn_res_block_size": 3,
}
LLAMA_CFG = {
    "num_layers": 4, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
    "vocab_size": 128, "ffn_dim": 128,
}
# 4 blocks of 2 layers (sliding, full); the middle two blocks loop
INKLING_CFG = {
    "num_layers": 8, "emb_dim": 64, "num_heads": 4, "num_kv_heads": 2, "head_dim": 16,
    "vocab_size": 128, "block_size": 2, "loop_start": 2, "loop_end": 6, "num_passes": 3,
    "gate_rank": 8, "sliding_window": 4, "rel_dim": 4, "rel_extent": 6,
    "num_experts": 8, "experts_per_token": 2, "expert_dim": 32,
}
SEQ = 12


def build(cls, cfg, seed=0):
    torch.manual_seed(seed)
    model = cls(**cfg)
    model.init_weights()
    return model


def check_trainer_contract(model, vocab, name):
    ids = torch.randint(0, vocab, (2, SEQ))
    logits = model(ids)
    assert logits.shape == (2, SEQ, vocab), (name, logits.shape)
    assert torch.isfinite(logits).all(), name

    hidden = model(ids, return_final_hidden=True)
    assert hidden.shape == (2, SEQ, model.emb_dim), (name, hidden.shape)

    logits2, states = model(ids, return_hidden_states=True)
    assert len(states) == len(model.blocks) + 1, name
    assert torch.allclose(logits, logits2), name

    mask = torch.ones(2, SEQ, dtype=torch.bool)
    mask[0, -3:] = False
    masked = model(ids, attention_mask=mask)
    assert torch.isfinite(masked).all(), name

    loss = F.cross_entropy(logits[:, :-1].reshape(-1, vocab), ids[:, 1:].reshape(-1))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, (name, missing)
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p.grad).all()]
    assert not bad, (name, bad)
    model.zero_grad(set_to_none=True)

    model.activation_checkpointing = True
    out = model(ids)
    out.float().mean().backward()
    assert all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()
    ), name
    model.activation_checkpointing = False
    model.zero_grad(set_to_none=True)
    print(f"{name}: trainer contract ok (loss {loss.item():.3f})")


def check_meta_init(cls, cfg, name):
    with torch.device("meta"):
        model = cls(**cfg)
    materialize(model, torch.device("cpu"))
    model.init_weights()
    for n, p in model.named_parameters():
        assert not p.is_meta and torch.isfinite(p).all(), (name, n)
    for n, b in model.named_buffers():
        assert not b.is_meta and torch.isfinite(b).all(), (name, n)
    print(f"{name}: meta build + materialize + init_weights ok")


def test_olmo():
    model = build(Olmo3, OLMO_CFG)
    check_trainer_contract(model, OLMO_CFG["vocab_size"], "olmo3")
    check_meta_init(Olmo3, OLMO_CFG, "olmo3")

    sliding = [b.attn.sliding_window is not None for b in model.blocks]
    assert sliding == [True, True, True, False] * 2, sliding
    assert model.lm_head.weight is not model.token_emb.weight
    assert abs(model.rope.attention_factor - (0.1 * math.log(8.0) + 1.0)) < 1e-6
    plan = model.tp_plan(2)
    assert len(plan["regions"]) == 2 * len(model.blocks)
    assert len(plan["column"]) == 5 * len(model.blocks)
    assert plan["vocab"] == [model.token_emb, model.lm_head]

    # sliding locality: a token 6 back must not move layer-0's output at t
    # (window 4), while the full-attention layer further down may see it.
    layer0 = build(Olmo3, OLMO_CFG, seed=3).blocks[0]
    torch.manual_seed(3)
    x = torch.randn(1, SEQ, OLMO_CFG["emb_dim"])
    pos = torch.arange(SEQ).unsqueeze(0)
    cos, sin = model.rope(pos)
    changed = x.clone()
    changed[0, 0] += 5.0
    out_a = layer0(x, cos, sin)
    out_b = layer0(changed, cos, sin)
    assert torch.allclose(out_a[0, -1], out_b[0, -1], atol=1e-5), "sliding leak"
    assert not torch.allclose(out_a[0, 1], out_b[0, 1]), "sliding window inert"
    print("olmo3: 3:1 sliding:full, untied head, yarn, tp_plan, sliding locality ok")


@torch.no_grad()
def test_cached_decode():
    for cls, cfg in ((Qwen3, {**LLAMA_CFG, "head_dim": 16}), (Llama3, LLAMA_CFG)):
        model = build(cls, cfg).eval()
        ids = torch.randint(0, cfg["vocab_size"], (2, 13))
        for prefix in (1, 7):
            cache = CachedDecoder(model, ids.size(1))
            for end in range(prefix, ids.size(1) + 1):
                got = cache(ids[:, cache.length:end])
                expected = model(ids[:, :end])[:, -1]
                torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
                assert torch.equal(got.argmax(-1), expected.argmax(-1))
            try:
                cache(ids[:, :1])
            except ValueError:
                pass
            else:
                raise AssertionError("cache grew beyond its allocation")


def test_llama():
    model = build(Llama3, LLAMA_CFG)
    check_trainer_contract(model, LLAMA_CFG["vocab_size"], "llama3")
    check_meta_init(Llama3, LLAMA_CFG, "llama3")

    # what makes it not qwen3: no qk-norm, untied head unless asked
    assert not any("q_norm" in n or "k_norm" in n for n, _ in model.named_parameters())
    assert model.lm_head.weight is not model.token_emb.weight
    assert model.blocks[0].attn.head_dim == LLAMA_CFG["emb_dim"] // LLAMA_CFG["num_heads"]
    plan = model.tp_plan(2)
    assert plan["shared"] == [] and len(plan["regions"]) == 2 * len(model.blocks)
    assert len(plan["column"]) == 5 * len(model.blocks)
    assert plan["vocab"] == [model.token_emb, model.lm_head]
    assert len(model.cp_plan()["attention"]) == len(model.blocks)
    assert model.pp_plan()["blocks"] is model.blocks

    tied = build(Llama3, {**LLAMA_CFG, "tie_embeddings": True})
    assert tied.lm_head.weight is tied.token_emb.weight
    check_trainer_contract(tied, LLAMA_CFG["vocab_size"], "llama3 (tied)")
    check_meta_init(Llama3, {**LLAMA_CFG, "tie_embeddings": True}, "llama3 (tied)")
    untied_params = sum(p.numel() for p in model.parameters())
    tied_params = sum(p.numel() for p in tied.parameters())
    assert untied_params - tied_params == LLAMA_CFG["vocab_size"] * LLAMA_CFG["emb_dim"]

    # causality: tokens after t cannot change outputs at or before t
    ids = torch.randint(0, LLAMA_CFG["vocab_size"], (1, SEQ))
    changed = ids.clone()
    changed[0, 8:] = (changed[0, 8:] + 1) % LLAMA_CFG["vocab_size"]
    out_a, out_b = model(ids), model(changed)
    assert torch.allclose(out_a[0, :8], out_b[0, :8], atol=1e-5), "llama3 future leak"
    assert not torch.allclose(out_a[0, 8:], out_b[0, 8:]), "llama3 change inert"
    # the padding-mask path agrees with the flash path on a full mask
    full = torch.ones_like(ids, dtype=torch.bool)
    assert torch.allclose(model(ids, attention_mask=full), out_a, rtol=1e-4, atol=1e-5)
    print("llama3: no qk-norm, untied / tied head, plans, causality ok")


def test_kimi():
    model = build(KimiK31, KIMI_CFG)
    check_trainer_contract(model, KIMI_CFG["vocab_size"], "kimi_k31")
    check_meta_init(KimiK31, KIMI_CFG, "kimi_k31")

    attn_types = [isinstance(b.attn, MultiHeadLatentAttention) for b in model.blocks]
    assert attn_types == [False, False, False, True, False, False, False, True], attn_types
    assert isinstance(model.blocks[0].ffn, SiTUMLP), "first layer must be dense"
    assert all(isinstance(b.ffn, LatentMoE) for b in model.blocks[1:])
    assert model.lm_head.weight is not model.token_emb.weight

    # situ-glu is bounded by beta * linear_beta = 100, whatever the inputs
    big = situ_glu(torch.full((4,), 1e4), torch.full((4,), -1e4), 4.0, 25.0)
    assert big.abs().max() <= 100.0

    plan = model.tp_plan(2)
    assert plan["regions"] == [] and plan["vocab"] == [model.token_emb, model.lm_head]

    # block compile: every kind of block must fit under dynamo's per-function
    # graph limit, or the later kinds silently run eager. a kind is (kda or
    # mla, dense or moe ffn, block boundary or not, finished block sums)
    kinds = model._block_kinds()
    with torch.device("meta"):
        default_kinds = KimiK31()._block_kinds()
    assert (kinds, default_kinds) == (6, 15), (kinds, default_kinds)
    assert dynamo_config.recompile_limit >= 2 * default_kinds + 2

    # checkpoint_kda recomputes only the scans in backward: same loss and grads
    ids = torch.randint(0, KIMI_CFG["vocab_size"], (2, SEQ))
    grads = {}
    for flag in (False, True):
        m = build(KimiK31, KIMI_CFG | {"checkpoint_kda": flag})
        m(ids).float().square().mean().backward()
        grads[flag] = {n: p.grad for n, p in m.named_parameters()}
    for n, g in grads[False].items():
        assert torch.allclose(g, grads[True][n], rtol=1e-4, atol=1e-7), f"checkpoint_kda: {n}"

    # attn-res off must also work (plain pre-norm residual path)
    plain = build(KimiK31, {**KIMI_CFG, "attn_res": False}, seed=1)
    assert torch.isfinite(plain(torch.randint(0, 128, (1, SEQ)))).all()
    # dsa indexer on must also work
    sparse = build(KimiK31, {**KIMI_CFG, "dsa_topk": 3}, seed=1)
    assert torch.isfinite(sparse(torch.randint(0, 128, (1, SEQ)))).all()

    # kda causality: tokens after t cannot change outputs at or before t
    block = build(KimiK31, KIMI_CFG, seed=5).blocks[0]
    torch.manual_seed(5)
    x = torch.randn(1, SEQ, KIMI_CFG["emb_dim"])
    pos = torch.arange(SEQ).unsqueeze(0)
    cos, sin = model.rope(pos)
    changed = x.clone()
    changed[0, 8:] += 5.0
    out_a = block(x, cos, sin, None, (x,), True)
    out_b = block(changed, cos, sin, None, (x,), True)
    assert torch.allclose(out_a[0, :8], out_b[0, :8], atol=1e-5), "kda future leak"
    assert not torch.allclose(out_a[0, 8:], out_b[0, 8:]), "kda change inert"
    # no context / pipeline parallel plan: a kimi config asking for cp or pp
    # must fail at build, not train something else
    for plan in (model.cp_plan, model.pp_plan):
        try:
            plan()
        except NotImplementedError:
            continue
        raise AssertionError(f"kimi_k31.{plan.__name__} should not exist yet")
    print("kimi_k31: hybrid kda/mla, latent moe, situ bound, attn-res, dsa, kda causality ok")


def test_kda_chunkwise():
    """the chunkwise closed form is the step-by-step recurrence, values and grads."""
    torch.manual_seed(0)
    B, S, H, D = 2, 150, 3, 8
    q = F.normalize(torch.randn(B, S, H, D), dim=-1)
    k = F.normalize(torch.randn(B, S, H, D), dim=-1)
    v = torch.randn(B, S, H, D)
    beta = torch.rand(B, S, H)
    # mild decay, and the worst case: half the channels pinned at the -5
    # floor, where exp(g_t) / exp(g_i) would overflow within one chunk
    mild = -2 * torch.rand(B, S, H, D)
    harsh = torch.where(torch.rand(B, S, H, D) < 0.5, torch.full((B, S, H, D), -5.0), mild * 1e-3)
    for name, log_alpha in (("mild", mild), ("floor", harsh)):
        ref = _kda_reference(q.double(), k.double(), v.double(), log_alpha.double(), beta.double())
        for chunk in (7, 32, 64, 1000):  # ragged tail, sub-blocks, the default, one chunk
            out = _kda_scan(q, k, v, log_alpha, beta, chunk=chunk)
            err = (out.double() - ref).abs().max().item()
            assert err < 5e-5, f"kda {name} chunk={chunk}: max err {err:.2e}"

    ins = [t.clone().requires_grad_() for t in (q, k, v, mild, beta)]

    def grads(fn):
        for t in ins:
            t.grad = None
        fn(*ins).pow(2).sum().backward()
        return [t.grad.clone() for t in ins]

    want = grads(_kda_reference)
    for chunk in (16, 64):
        got = grads(lambda *a, c=chunk: _kda_scan(*a, chunk=c))
        for g, w in zip(got, want, strict=True):
            assert torch.allclose(g, w, rtol=1e-3, atol=1e-5), f"kda chunk={chunk}: grads differ"
    print("kimi_k31: chunkwise kda == step-by-step recurrence (values, grads, decay floor) ok")


def test_moe_dispatch():
    """the sorted, grouped expert bank is the obvious per-expert loop."""
    torch.manual_seed(0)
    moe = LatentMoE(
        emb_dim=16, latent_dim=8, moe_dim=12, num_experts=6, experts_per_token=2,
        num_shared_experts=1, shared_dim=8, beta=4.0, linear_beta=25.0,
    )
    # a bias that keeps experts 4 and 5 from ever being picked
    moe.router_bias[4:] = -10.0
    x = torch.randn(2, 9, 16, requires_grad=True)
    out = moe(x)

    z = moe.latent_norm(moe.down_proj(x)).reshape(18, -1)
    probs = torch.sigmoid(moe.router(z))
    _, indices = (probs + moe.router_bias).topk(2, dim=-1)
    picked = probs.gather(-1, indices)
    weights = picked / picked.sum(dim=-1, keepdim=True)
    bank = moe.experts
    naive = torch.zeros_like(z)
    for n in range(18):
        for slot in range(2):
            e = indices[n, slot]
            hidden = situ_glu(bank.gate.weight[e] @ z[n], bank.up.weight[e] @ z[n], 4.0, 25.0)
            naive[n] += weights[n, slot] * (bank.down.weight[e] @ hidden)
    want = moe.up_proj(naive.reshape(2, 9, -1)) + moe.shared_experts[0](x)
    assert torch.allclose(out, want, atol=1e-5), "grouped dispatch != per-expert loop"

    assert moe.load.sum() == 18 * 2 and (moe.load[4:] == 0).all()
    out.sum().backward()
    # an expert no token picked still leaves its params with a grad (zeros)
    for linear in (bank.gate, bank.up, bank.down):
        assert linear.weight.grad is not None and (linear.weight.grad[4:] == 0).all()
        assert linear.weight.grad[:4].abs().sum() > 0
    with torch.no_grad():
        moe(x)
    assert moe.load.sum() == 18 * 2, "a no-grad forward must not count toward the load"

    # under autocast the bank gets rows in the autocast dtype even though the
    # latent norm's fp32 gain makes its output fp32 (fp32 weights: one gpu,
    # ddp). an fp32 row misses the bank's grouped gemm on cuda, which is bf16
    # only, for a python loop over the experts
    seen = []
    hook = bank.register_forward_pre_hook(lambda _, args: seen.append(args[0].dtype))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        cast = moe(x)
    hook.remove()
    assert seen == [torch.bfloat16], f"kimi latent moe: bank input {seen} under bf16 autocast"
    assert (cast.float() - out).abs().max() < 0.05 * out.abs().max(), "bf16 moe far from fp32"

    # the balancing rule moves the bias toward the starved experts
    model = build(KimiK31, KIMI_CFG, seed=3)
    layer = model.moe_layers()[0]
    layer.load.copy_(torch.tensor([9.0, 0, 3, 3, 3, 3, 3, 0]))
    stats = model.balance_step()
    rate = model.router_bias_rate
    assert torch.allclose(layer.router_bias, rate * torch.tensor([-1.0, 1, 0, 0, 0, 0, 0, 1]))
    assert layer.load.sum() == 0 and stats["moe/dead_experts"] >= 2
    assert stats["moe/max_load"] == 3.0 and stats["moe/min_load"] == 0.0
    print("kimi_k31: grouped expert dispatch, load counting, bias balancing ok")


def dense_sink_attention(q, k, v, rel_logits, sink, window, key_mask):
    """sink_attention as the reference model writes it: full (S, S) scores, bias by gather."""
    B, H, S, d = q.shape
    groups, extent = H // k.shape[1], rel_logits.shape[-1]
    k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    position = torch.arange(S)
    distance = position[:, None] - position[None, :]
    bias = rel_logits.gather(-1, distance.clamp(0, extent - 1).expand(B, H, S, S))
    bias = bias.masked_fill((distance < 0) | (distance >= extent), 0.0)
    scores = q @ k.transpose(-1, -2) * d ** -0.5 + bias
    allowed = (distance >= 0).expand(B, 1, S, S)
    if window is not None:
        allowed = allowed & (distance < window)
    if key_mask is not None:
        allowed = allowed & key_mask[:, None, None, :]
    scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.cat([scores, sink[..., None]], dim=-1).softmax(dim=-1)[..., :-1]
    return probs @ v


def test_inkling_attention():
    """chunked scoring and the skewed bias are the dense (S, S) computation."""
    torch.manual_seed(0)
    B, H, K, S, d = 2, 4, 2, 23, 8
    q, k, v = torch.randn(B, H, S, d), torch.randn(B, K, S, d), torch.randn(B, K, S, d)
    sink = torch.randn(B, H, S)
    mask = torch.ones(B, S, dtype=torch.bool)
    mask[0, 5:9] = False
    mask[1, -3:] = False
    # (window, bias extent, queries per chunk)
    cases = [
        (4, 4, None), (4, 4, 3), (4, 4, 7), (6, 6, 6), (30, 30, None),
        (None, 6, None), (None, 6, 5), (None, 40, None), (None, 40, 4),
    ]
    for window, extent, chunk in cases:
        rel = torch.randn(B, H, S, extent)
        for key_mask in (None, mask):
            got = sink_attention(q, k, v, rel, sink, window, key_mask, chunk)
            want = dense_sink_attention(q, k, v, rel, sink, window, key_mask)
            assert torch.allclose(got, want, atol=1e-5), (window, extent, chunk)
    # and its gradients: the chunks are split out of q / the bias / the sink
    # once, and the key windows overlap
    weight = torch.randn(B, H, S, d)
    for window, extent, chunk in ((4, 4, 3), (None, 6, 5)):
        args = [t.clone().requires_grad_() for t in (q, k, v, torch.randn(B, H, S, extent), sink)]
        grads = [
            torch.autograd.grad((fn(*args, window, mask, *extra) * weight).sum(), args)
            for fn, extra in ((sink_attention, (chunk,)), (dense_sink_attention, ()))
        ]
        for got, want in zip(*grads, strict=True):
            assert torch.allclose(got, want, atol=1e-5), (window, extent, chunk)
    # the sink only takes probability away: a huge one silences the layer
    out = sink_attention(q, k, v, torch.zeros(B, H, S, 4), torch.full((B, H, S), 50.0), 4)
    assert out.abs().max() < 1e-6
    print("inkling2_mini: chunked sink attention == dense reference (windows, bias, masks) ok")


def test_inkling():
    model = build(Inkling2, INKLING_CFG)
    vocab = INKLING_CFG["vocab_size"]
    check_trainer_contract(model, vocab, "inkling2_mini")
    check_meta_init(Inkling2, INKLING_CFG, "inkling2_mini")

    layers = model.layers()
    assert [layer.attn.window for layer in layers] == [4, None] * 4
    assert [layer.is_boundary for layer in layers] == [True, False] * 4
    assert [layer.message_gates is not None for layer in layers] == [False] * 2 + [True] * 4 + [False] * 2
    assert len(model.blocks) == 5 and isinstance(model.core, InklingCore)
    assert len(model.core.layers) == 4 and model.depth == 8 + 2 * 4
    assert model.lm_head.weight is not model.token_emb.weight
    # looping adds visits, not weights
    sd = model.state_dict()
    assert len({v.data_ptr() for v in sd.values()}) == len(sd), "aliased state_dict entries"
    # block compile reaches the core's layers: a compiled core.forward (what
    # the trainer does to every block) is swapped for compiled layer forwards,
    # since the per-layer checkpoints inside it are not traced into. nothing
    # is traced until a forward runs, and none does here
    compiled = build(Inkling2, INKLING_CFG)
    core = compiled.core
    core.adopt_compile()
    assert "forward" not in vars(core) and not any("forward" in vars(la) for la in core.layers)
    core.forward = torch.compile(core.forward)
    core.adopt_compile()
    assert "forward" not in vars(core), "the core's own loop should be python again"
    assert all(hasattr(vars(la)["forward"], "_torchdynamo_orig_callable") for la in core.layers)
    assert dynamo_config.recompile_limit >= 2 * (8 + 4) + 2

    once = Inkling2(**INKLING_CFG | {"num_passes": 1})
    assert sum(p.numel() for p in once.parameters()) == sum(p.numel() for p in model.parameters())

    plan = model.tp_plan(2)
    assert plan["regions"] == [] and plan["vocab"] == [model.token_emb, model.lm_head]
    assert len(model.ep_plan()) == 8
    for refuse in (model.cp_plan, model.pp_plan):
        try:
            refuse()
        except NotImplementedError:
            continue
        raise AssertionError(f"inkling2.{refuse.__name__} should not exist yet")

    # the depth-mix and message queries start at zero and the gates near
    # identity; move them so every path below carries signal
    torch.manual_seed(1)
    for name, param in model.named_parameters():
        if name.endswith(("res_q", "message_q", "taps")):
            torch.nn.init.normal_(param, std=0.5)
        elif "message_gates" in name:
            torch.nn.init.normal_(param, std=0.3)
    ids = torch.randint(0, vocab, (2, SEQ))
    out = model(ids)

    # causality, through the convs, the attention and three passes
    changed = ids.clone()
    changed[:, 8:] = (changed[:, 8:] + 1) % vocab
    out_changed = model(changed)
    assert torch.allclose(out[:, :8], out_changed[:, :8], atol=1e-5), "future leak"
    assert not torch.allclose(out[:, 8:], out_changed[:, 8:]), "change inert"

    # padding is not attended to and is zeros to the convs, and there is no
    # absolute position: a left-padded row is the row alone
    padded = torch.cat([torch.zeros(2, 3, dtype=torch.long), ids], dim=1)
    mask = torch.ones_like(padded, dtype=torch.bool)
    mask[:, :3] = False
    assert torch.allclose(model(padded, attention_mask=mask)[:, 3:], out, atol=1e-5), "padding leaks"
    assert not torch.allclose(model(padded)[:, 3:], out, atol=1e-5), "padding mask inert"

    # the loop: passes change the function; with the messages gated out
    # every pass is the first one again (each starts from the same input)
    model.core.num_passes = 1
    out_once = model(ids)
    model.core.num_passes = 3
    assert not torch.allclose(out, out_once, atol=1e-4), "passes inert"
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, MessageGate):
                module.forget_proj.weight.zero_()
                module.write_proj.weight.zero_()
    assert torch.allclose(model(ids), out_once, atol=1e-5), "a pass didn't restart from the loop's input"

    # activation checkpointing (per layer visit): same loss and grads
    grads = {}
    for flag in (False, True):
        m = build(Inkling2, INKLING_CFG, seed=2)
        m.activation_checkpointing = flag
        m(ids).float().square().mean().backward()
        grads[flag] = {n: p.grad for n, p in m.named_parameters()}
        # a core layer's load counts every pass (checkpointing counts each
        # visit twice, forward and re-run; balancing only reads ratios)
        loads = torch.stack([moe.load.sum() for moe in m.moe_layers()])
        assert (loads / loads[0]).tolist() == [1.0] * 2 + [3.0] * 4 + [1.0] * 2, loads
    for n, g in grads[False].items():
        assert torch.allclose(g, grads[True][n], rtol=1e-4, atol=1e-7), f"checkpointing: {n}"
    print("inkling2_mini: layer pattern, loop (shared weights, restart, messages), causality, "
          "padding, checkpointing ok")


def test_inkling_moe_and_softcap():
    torch.manual_seed(0)
    moe = InklingMoE(
        emb_dim=16, expert_dim=12, num_experts=6, experts_per_token=2, route_scale=8.0,
        gate_softcap=4.0, up_softcap=25.0,
    )
    moe.router_bias[4:] = -10.0
    x = torch.randn(2, 9, 16)
    out = moe(x)
    z = x.reshape(18, 16)
    scores = torch.sigmoid(moe.router(z))
    _, indices = (scores + moe.router_bias).topk(2, dim=-1)
    picked = scores.gather(-1, indices)
    weights = 8.0 * picked / picked.sum(dim=-1, keepdim=True)
    bank = moe.experts
    naive = torch.zeros_like(z)
    for n in range(18):
        for slot in range(2):
            e = indices[n, slot]
            gate, up = bank.gate.weight[e] @ z[n], bank.up.weight[e] @ z[n]
            hidden = 4 * torch.tanh(gate / 4) * torch.sigmoid(gate) * 25 * torch.tanh(up / 25)
            naive[n] += weights[n, slot] * (bank.down.weight[e] @ hidden)
    assert torch.allclose(out, naive.reshape(2, 9, 16), atol=1e-5), "dispatch != per-expert loop"
    assert moe.load.sum() == 36 and (moe.load[4:] == 0).all()

    model = build(Inkling2, INKLING_CFG, seed=3)
    layer = model.moe_layers()[0]
    layer.load.copy_(torch.tensor([9.0, 0, 3, 3, 3, 3, 3, 0]))
    stats = model.balance_step()
    rate = model.router_bias_rate
    assert torch.allclose(layer.router_bias, rate * torch.tensor([-1.0, 1, 0, 0, 0, 0, 0, 1]))
    assert layer.load.sum() == 0 and stats["moe/dead_experts"] >= 2

    # the logit softcap: in the model's logits and, with the same value and
    # grads, in the fused loss the trainer uses (it reads lm_head.weight)
    model = build(Inkling2, INKLING_CFG | {"logit_softcap": 1.5}, seed=4)
    with torch.no_grad():
        model.lm_head.weight.mul_(40)
    ids = torch.randint(0, 128, (2, SEQ))
    logits = model(ids)
    assert 1.4 < logits.abs().max() <= 1.5, logits.abs().max()
    labels = ids.clone()
    labels[0, :3] = -100
    want = F.cross_entropy(logits.reshape(-1, 128), labels.reshape(-1), ignore_index=-100)
    want.backward()
    want_grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    hidden = model(ids, return_final_hidden=True)
    for chunk in (7, 64):
        got = fused_linear_cross_entropy(
            hidden, model.lm_head.weight, labels, -100, chunk, softcap=model.logit_softcap
        )
        assert torch.allclose(got, want, atol=1e-5), (got, want)
        with torch.no_grad():
            no_grad = fused_linear_cross_entropy(
                hidden, model.lm_head.weight, labels, -100, chunk, softcap=model.logit_softcap
            )
        assert torch.allclose(no_grad, want, atol=1e-5)
    uncapped = fused_linear_cross_entropy(hidden, model.lm_head.weight, labels, -100, 7)
    assert (uncapped - want).abs() > 0.1, "the cap should matter in this test"
    got.backward()
    for n, p in model.named_parameters():
        assert torch.allclose(p.grad, want_grads[n], rtol=1e-3, atol=1e-6), f"softcap grad: {n}"
    print("inkling2_mini: expert dispatch, balancing, logit softcap in the fused loss ok")


def test_registry_and_counts():
    for name, cfg in (("olmo3", OLMO_CFG), ("kimi_k31", KIMI_CFG), ("llama3", LLAMA_CFG)):
        model = build_model(name, cfg)
        assert len(model.blocks) == cfg["num_layers"], name
    assert isinstance(build_model("inkling2_mini", INKLING_CFG), Inkling2)
    with torch.device("meta"):
        olmo = Olmo3()
        kimi = KimiK31()
        llama = Llama3()
        inkling = Inkling2()
    # llama 3 8B
    llama_total = sum(p.numel() for p in llama.parameters()) / 1e9
    assert 8.0 < llama_total < 8.06, llama_total
    olmo_total = sum(p.numel() for p in olmo.parameters()) / 1e9
    assert 7.0 < olmo_total < 7.6, olmo_total
    assert sum(b.attn.sliding_window is not None for b in olmo.blocks) == 24
    kimi_total = sum(p.numel() for p in kimi.parameters()) / 1e9
    assert 3.5 < kimi_total < 4.5, kimi_total
    # inkling 2 mini's decoder: the release's 26.4B less the vision tower
    inkling_total = sum(p.numel() for p in inkling.parameters()) / 1e9
    assert 26.0 < inkling_total < 26.2, inkling_total
    assert inkling.depth == 48 and len(inkling.blocks) == 13
    assert sum(layer.attn.window is not None for layer in inkling.layers()) == 20
    print(f"registry ok; defaults: olmo3 {olmo_total:.2f}B, kimi_k31 {kimi_total:.2f}B, "
          f"llama3 {llama_total:.2f}B, inkling2_mini {inkling_total:.2f}B")


if __name__ == "__main__":
    test_olmo()
    test_llama()
    test_cached_decode()
    test_kimi()
    test_kda_chunkwise()
    test_moe_dispatch()
    test_inkling_attention()
    test_inkling()
    test_inkling_moe_and_softcap()
    test_registry_and_counts()
    print("all model tests passed")
