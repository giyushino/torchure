"""
the masked diffusion objective's bidirectional document masking and its
monte carlo nll bound (objectives/masked_diffusion.py), on cpu.

run: uv run tests/diffusion_lm.py            (gloo, up to 4 ranks, no network)

document masking: the block mask built from the doc ids is the one flex
attention's create_block_mask builds from the mask function; a packed, noised
row gives each document the logits it gets alone, also when its eos is among
the masked tokens; the objective's loss is the hand-written one over the
documents run one by one. on cpu attention runs the dense-mask sdpa fallback
(layers.masked_attention), so the flex kernel itself is not exercised here.

nll bound: on rows short enough to enumerate every mask, the mean of each
estimator ("iid", "stratified", "count") over many draws is the exact
expectation over t and the masks, for 1 pass and for K; the variance falls
with K, and masking an exact count has a fraction of the variance of
independent masks at the same K.

trainer: a ddp run with doc_eos_id and eval_samples in the objective config
trains, and K evaluation passes leave the training stream where one does.
"""

import math
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trainer as trainer_test  # noqa: E402  (tests/trainer.py: the cpu launcher)

from torchure.models.qwen3.qwen3 import Qwen3  # noqa: E402
from torchure.objectives.masked_diffusion import (  # noqa: E402
    MaskedDiffusionObjective,
    bidirectional_doc_mask,
    document_ids,
    documents,
)

VOCAB = 64
EOS = 3
MASK = VOCAB - 1
QWEN = {"num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 32, "head_dim": 8,
        "vocab_size": VOCAB}
# flex attention blocks are 128 wide: docs of these lengths straddle blocks
DOC_LENS = [[100, 1, 250, 161], [512], [37, 300, 175]]


def build(causal=False, seed=0):
    torch.manual_seed(seed)
    model = Qwen3(**QWEN, causal=causal)
    model.init_weights()
    return model


def packed_rows(gen):
    """(rows (3, 512), [(row, start, end)] of every document). a row's last doc has no eos."""
    rows, spans = [], []
    for r, lens in enumerate(DOC_LENS):
        row, start = [], 0
        for i, n in enumerate(lens):
            doc = torch.randint(EOS + 1, MASK, (n,), generator=gen)
            if i < len(lens) - 1:
                doc[-1] = EOS
            row.append(doc)
            spans.append((r, start, start + n))
            start += n
        rows.append(torch.cat(row))
    return torch.stack(rows), spans


def test_document_ids():
    ids = torch.tensor([[5, 5, EOS, 5, EOS, EOS, 5, 5]])
    doc, pos = document_ids(ids, EOS)
    assert doc.tolist() == [[1, 1, 1, 2, 2, 3, 4, 4]], doc.tolist()
    assert pos.tolist() == [[0, 1, 2, 0, 1, 0, 0, 1]], pos.tolist()


def test_block_mask():
    """the mask from the doc ids is create_block_mask's, field by field."""
    gen = torch.Generator().manual_seed(0)
    cases = 0
    for S, eos_rate in ((512, 0.004), (512, 0.05), (1000, 0.002), (1000, 0.02), (90, 0.1),
                        (1024, 0), (640, 0.001), (128, 0)):
        for _ in range(3):
            ids = torch.full((4, S), EOS + 1)
            ids[torch.rand(4, S, generator=gen) < eos_rate] = EOS
            doc, _ = document_ids(ids, EOS)
            mask = bidirectional_doc_mask(doc)
            want = create_block_mask(mask.mask_mod, 4, None, S, S, device=ids.device)
            for field in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices",
                          "q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices"):
                got, ref = getattr(mask, field), getattr(want, field)
                assert got.dtype == ref.dtype and torch.equal(got, ref), (S, eos_rate, field)
            assert mask.seq_lengths == want.seq_lengths and mask.BLOCK_SIZE == want.BLOCK_SIZE
            cases += 1
    assert cases == 24


def test_packed_equals_alone():
    """a noised packed row under the mask == each of its (noised) documents alone."""
    gen = torch.Generator().manual_seed(0)
    model = build()
    ids, spans = packed_rows(gen)
    noised = torch.where(torch.rand(ids.shape, generator=gen) < 0.4, MASK, ids)
    # every eos is masked: the documents must still be found
    noised[ids == EOS] = MASK
    with torch.no_grad():
        with documents(model, ids, EOS):
            packed = model(noised)
        assert model.doc_mask_eos is None and "document_mask" not in vars(model), "not restored"
        plain = model(noised)
        worst = 0.0
        for r, a, b in spans:
            alone = model(noised[r:r + 1, a:b])[0]
            worst = max(worst, (packed[r, a:b] - alone).abs().max().item())
    scale = packed.abs().max().item()
    assert worst <= 1e-4 * scale, (worst, scale)
    assert (packed[0] - plain[0]).abs().max() > 1e-2 * scale, "the mask had no effect"
    assert (packed[1] - plain[1]).abs().max() <= 1e-4 * scale, "a one-document row changed"
    # bidirectional within a document: a later token moves an earlier one's logits
    other = noised.clone()
    other[0, 300] = (other[0, 300] + 1) % MASK  # in row 0's third doc, [101, 351)
    with torch.no_grad(), documents(model, ids, EOS):
        moved = (model(other) - packed)[0].abs().amax(-1)
    assert moved[101:300].min() > 0 and moved[:101].max() == 0 and moved[351:].max() == 0

    # found on the noised ids instead (what the model's own doc mask would do),
    # the documents merge
    with torch.no_grad(), documents(model, noised, EOS):
        merged = model(noised)
    assert (merged[0] - packed[0]).abs().max() > 1e-2 * scale


def test_objective_doc_mask():
    """the loss with doc_eos_id is the 1/t-weighted nll of the documents run alone."""
    gen = torch.Generator().manual_seed(1)
    ids, spans = packed_rows(gen)
    batch = {"input_ids": ids, "labels": ids}
    for fused in (False, True):
        model = build()
        obj = MaskedDiffusionObjective(MASK, fused_linear_ce=fused, doc_eos_id=EOS, ce_chunk_size=500)
        torch.manual_seed(3)
        loss = obj.compute_loss(model, batch)
        torch.manual_seed(3)
        noised, targets, t = obj.noise(ids, ids)
        total = 0.0
        for r, a, b in spans:
            logits = model(noised[r:r + 1, a:b])[0]
            nll = F.cross_entropy(logits, targets[r, a:b], reduction="sum", ignore_index=-100)
            total = total + nll / t[r, 0]
        torch.testing.assert_close(loss, total / ids.numel(), rtol=1e-4, atol=1e-6)
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        assert not missing, missing

    obj = MaskedDiffusionObjective(MASK, fused_linear_ce=False, doc_eos_id=EOS)
    for name, model, change in (("a causal model", build(causal=True), {}),
                                ("context parallel", build(), {"cp": object()})):
        for key, value in change.items():
            setattr(obj, key, value)
        try:
            obj.compute_loss(model, batch)
        except AssertionError:
            assert model.doc_mask_eos is None
            continue
        raise AssertionError(f"{name} should be refused")


def exact_bound(model, x, eps):
    """
    E over t ~ U(eps, 1) and the masks of the objective's loss, by
    enumerating the masks (eps = 0: the bound itself, in closed form).
    """
    B, S = x.shape
    # integral of t^(m-1) (1-t)^(S-m) / (1 - eps) over [eps, 1], by midpoints
    edges = torch.linspace(eps, 1, 200_001, dtype=torch.float64)
    t = (edges[1:] + edges[:-1]) / 2
    width = (edges[1] - edges[0]) / (1 - eps)
    total = torch.zeros((), dtype=torch.float64)
    with torch.no_grad():
        for pattern in range(1, 2**S):
            masked = torch.tensor([(pattern >> i) & 1 for i in range(S)], dtype=torch.bool)
            m = int(masked.sum())
            if eps == 0:
                weight = math.factorial(m - 1) * math.factorial(S - m) / math.factorial(S)
            else:
                weight = (t ** (m - 1) * (1 - t) ** (S - m)).sum() * width
            logits = model(torch.where(masked, MASK, x))
            nll = F.cross_entropy(logits[:, masked].flatten(0, 1).double(),
                                  x[:, masked].flatten(), reduction="sum")
            total += weight * nll
    return (total / x.numel()).item()


def test_nll_bound():
    S, rows, draws = 5, 4, 600
    model = build().eval()
    # larger weights than the init: a token's nll then depends on what else is masked
    for p in model.parameters():
        p.data.mul_(3)
    x = torch.randint(EOS + 1, MASK, (rows, S), generator=torch.Generator().manual_seed(2))
    batch = {"input_ids": x, "labels": x}
    obj = MaskedDiffusionObjective(MASK, fused_linear_ce=False, eps=1e-3)
    # what training's one draw per row estimates, and the bound it is cut off from
    exact = {"iid": exact_bound(model, x, obj.eps), "count": exact_bound(model, x, 0)}
    exact["stratified"] = exact["iid"]
    assert abs(exact["iid"] - exact["count"]) < 5e-3 * exact["count"], exact

    stats = {}
    for sampling in ("iid", "stratified", "count"):
        for samples in (1, 4, 16):
            torch.manual_seed(100 + samples)
            with torch.no_grad():
                est = torch.stack([
                    obj.nll_bound(model, batch, samples, sampling).double() for _ in range(draws)
                ])
            mean, var = est.mean().item(), est.var().item()
            stats[sampling, samples] = var
            stderr = (var / draws) ** 0.5
            # unbiased: within 4 standard errors of the exact expectation
            assert abs(mean - exact[sampling]) < 4 * stderr, (sampling, samples, mean, exact, stderr)
        # the variance falls with the sample count (1/K for independent
        # passes; the bounds leave room for the noise of a variance estimate)
        assert stats[sampling, 16] < 0.25 * stats[sampling, 1], stats
    # fixing the count removes most of a pass's variance
    for samples in (1, 4, 16):
        assert stats["count", samples] < 0.2 * stats["iid", samples], stats
    print(f"  exact {exact['iid']:.4f} (eps {obj.eps}), {exact['count']:.4f} (the bound); "
          "variance " + ", ".join(f"{a} K={k}: {v:.4f}" for (a, k), v in stats.items()), flush=True)

    # one level in every 1/K of the range per row; counts cover 1..n
    levels = obj.noise_levels(x, 8, "stratified")
    u = (levels.squeeze(-1) - obj.eps) / (1 - obj.eps)
    assert torch.equal((u * 8).long().sort(dim=0).values, torch.arange(8)[:, None].expand(8, rows))
    labels = x.clone()
    labels[:, :2] = -100  # 3 valid tokens per row
    counts = (obj.noise_levels(labels, 3, "count") * 3).round().long().squeeze(-1)
    assert torch.equal(counts.sort(dim=0).values, torch.arange(1, 4)[:, None].expand(3, rows))
    for t in obj.noise_levels(labels, 3, "count"):
        noised, targets, _ = obj.noise(x, labels, t, exact_count=True)
        masked = noised == MASK
        assert torch.equal(masked.sum(1), (t * 3).round().long().squeeze(1))
        assert not masked[:, :2].any() and torch.equal(targets != -100, masked)

    # eval mode switches compute_loss to K passes; training and K = 1 are the old path
    many = MaskedDiffusionObjective(MASK, fused_linear_ce=False, eval_samples=4)
    torch.manual_seed(7)
    a = many.compute_loss(model, batch)
    torch.manual_seed(7)
    b = many.nll_bound(model, batch, 4)
    assert torch.equal(a, b)
    for objective, training in ((many, True), (obj, True), (obj, False)):
        model.train(training)
        torch.manual_seed(7)
        got = objective.compute_loss(model, batch)
        torch.manual_seed(7)
        noised, targets, t = obj.noise(x, x)
        nll = F.cross_entropy(model(noised).flatten(0, 1), targets.flatten(), reduction="none")
        torch.testing.assert_close(got, (nll.view_as(x) / t).sum() / x.numel())


def test_trainer():
    with tempfile.TemporaryDirectory() as tmp:
        base = trainer_test.write_inputs(tmp)
        eos = trainer_test.Tokenizer.from_file(base["data"]["tokenizer"]).token_to_id("<|endoftext|>")
        runs = {}
        for i, samples in enumerate((1, 4)):
            name = f"diffusion_k{samples}"
            runs[samples] = trainer_test.run(tmp, name, {
                **base, "mesh": {"dp": 2},
                "model": {**base["model"], "config": {**base["model"]["config"], "causal": False}},
                # [UNK] stands in for the mask token
                "objective": {"name": "masked_diffusion", "config": {
                    "mask_token_id": 0, "ce_chunk_size": 48, "doc_eos_id": eos,
                    "eval_samples": samples,
                }},
                "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, f"{name}_ckpt")},
            }, 2, 31731 + i)
        (one, one_evals), (many, many_evals) = runs[1], runs[4]
        assert sorted(one) == list(range(1, trainer_test.STEPS + 1)), one
        assert one == many, f"the evaluation passes moved the training stream: {one} vs {many}"
        assert sorted(many_evals) == sorted(one_evals) == [4, 8] and one_evals != many_evals
        # 8 steps in, the model is still near uniform: ln(vocab) per token.
        # (one pass over 3 small batches is too noisy to be held to that)
        for loss in many_evals.values():
            assert abs(loss - math.log(trainer_test.VOCAB)) < 0.4, many_evals
        print(f"  val nll bound, 1 pass {one_evals} vs 4 passes {many_evals}", flush=True)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"[{name}] PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAIL: {type(e).__name__}: {e}", flush=True)
            failed.append(name)
    raise SystemExit(1 if failed else 0)
