"""
muon (torchure/optimizer/muon.py), on cpu.

run:
    uv run tests/muon.py
    uv run tests/muon.py --backend nccl --ranks 2    # the row-shard check alone, bf16 on gpus

1. newton-schulz: singular values of the output land near 1, for wide, tall
   and batched (expert-bank) inputs, with the input's singular vectors.
2. the update: a muon step is -lr * 0.2 * sqrt(max(out, in)) * ns(grad) plus
   decoupled weight decay; the non-muon groups track torch's AdamW.
3. the builder: linear and expert-bank weights go to muon; the head, tied
   embeddings, norms and biases go to adamw; a weight fsdp cuts by rows is
   handed to muon as a row shard, any other cut through a matrix is refused.
4. row shards (3 ranks, gloo): every rank holding only its rows of each
   matrix, zero-padded where 3 doesn't divide them, steps to the same
   weights as one muon holding the matrices whole. the padding stays zero
   and the ranks split the newton-schulz work evenly.
5. the trainer: a 2-rank ddp run's loss goes down and a resume from its own
   checkpoint follows the same loss curve. so does fsdp resuming that
   checkpoint (weights and momentum resharded by rows). tensor parallel is
   refused.
"""

import argparse
import math
import os
import shutil
import sys
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from torchure.checkpoint.layout import ShardLayout
from torchure.core.mesh import Mesh
from torchure.core.placement import padded_chunk
from torchure.models.builder import MODEL_REGISTRY
from torchure.models.moe import GroupedLinear
from torchure.optimizer.builder import build_optimizer
from torchure.optimizer.muon import Muon, RowShards, newton_schulz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trainer as trainer_test  # noqa: E402


def check_newton_schulz() -> str:
    torch.manual_seed(0)
    worst = (1.0, 1.0)
    for shape in ((32, 64), (64, 32), (48, 48), (3, 16, 40)):
        g = torch.randn(shape)
        out = newton_schulz(g, 5)
        assert out.shape == g.shape and out.dtype == g.dtype
        sv = torch.linalg.svdvals(out)
        worst = (min(worst[0], sv.min().item()), max(worst[1], sv.max().item()))
        assert 0.6 < sv.min() and sv.max() < 1.25, f"{shape}: singular values in [{sv.min()}, {sv.max()}]"
        u, _, vh = torch.linalg.svd(g, full_matrices=False)
        cos = (out * (u @ vh)).sum() / (out.norm() * (u @ vh).norm())
        assert cos > 0.97, f"{shape}: cosine to U V^T {cos}"
    # a batch is each matrix on its own
    g = torch.randn(3, 16, 40)
    each = torch.stack([newton_schulz(m, 5) for m in g])
    assert torch.allclose(newton_schulz(g, 5), each, atol=1e-5)
    return f"singular values in [{worst[0]:.2f}, {worst[1]:.2f}]"


def check_update() -> str:
    torch.manual_seed(0)
    lr, wd = 0.01, 0.1
    w = nn.Parameter(torch.randn(24, 40))
    b = nn.Parameter(torch.randn(40))
    ref_b = nn.Parameter(b.detach().clone())
    opt = Muon([{"params": [w]}, {"params": [b], "muon": False}], lr=lr, weight_decay=wd)
    ref = torch.optim.AdamW([ref_b], lr=lr, weight_decay=wd, betas=(0.9, 0.95))

    w0, grad = w.detach().clone(), torch.randn(24, 40)
    for step in range(4):
        w.grad = grad.clone() if step == 0 else torch.randn(24, 40)
        b.grad = torch.randn(40)
        ref_b.grad = b.grad.clone()
        opt.step()
        ref.step()
        if step == 0:
            # nesterov's first update is (1 + momentum) * grad, and ns is scale-free
            want = w0 * (1 - lr * wd) - lr * 0.2 * math.sqrt(40) * newton_schulz(grad, 5)
            assert torch.allclose(w, want, atol=1e-5), (w - want).abs().max()
        assert torch.allclose(b, ref_b, atol=1e-6), f"step {step}: adamw group off by {(b - ref_b).abs().max()}"

    state = opt.state_dict()
    again = Muon([{"params": [w]}, {"params": [b], "muon": False}], lr=lr, weight_decay=wd)
    again.load_state_dict(state)
    assert torch.equal(again.state[w]["momentum_buffer"], opt.state[w]["momentum_buffer"])
    assert again.state[b]["step"] == 4

    try:
        Muon([b], lr=lr)
    except AssertionError as e:
        assert "matrices" in str(e)
    else:
        raise AssertionError("a vector in a muon group")
    return "first step matches the closed form; adamw groups match torch.optim.AdamW"


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 8)
        self.experts = GroupedLinear(4, 8, 8)
        self.norm = nn.LayerNorm(8)
        self.gate = nn.Parameter(torch.zeros(2, 8))
        self.lm_head = nn.Linear(8, 16, bias=False)


def check_builder() -> str:
    cfg = {"lr": 1e-3, "weight_decay": 0.1}

    def groups(model):
        names = {id(p): n for n, p in model.named_parameters()}
        opt = build_optimizer(model, "muon", cfg)
        assert [g["muon"] for g in opt.param_groups] == [True, False, False]
        assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.1, 0.0]
        seen = [names[id(p)] for g in opt.param_groups for p in g["params"]]
        assert sorted(seen) == sorted(names.values()), "every param in exactly one group"
        return [{names[id(p)] for p in g["params"]} for g in opt.param_groups]

    toy = Toy()
    muon, decayed, rest = groups(toy)
    assert muon == {"proj.weight", "experts.weight"}, muon
    assert decayed == {"token_emb.weight", "lm_head.weight"}, decayed
    assert rest == {"proj.bias", "norm.weight", "norm.bias", "gate"}, rest

    qwen = MODEL_REGISTRY["qwen3_dense"](
        num_layers=2, num_heads=4, num_kv_heads=2, emb_dim=32, head_dim=8, ffn_dim=64, vocab_size=64,
    )
    muon, decayed, rest = groups(qwen)
    # tied: the head is the embedding, and neither is muon's
    assert decayed == {"token_emb.weight"}, decayed
    assert muon and all(n.endswith("_proj.weight") for n in muon), muon
    assert all(qwen.get_parameter(n).dim() == 1 for n in rest), rest

    # expert parallel cuts the bank's leading dim: each matrix stays whole
    ok = ShardLayout((2,), (0,), {id(toy.experts.weight): ((0, 0),)}, {id(toy.experts.weight): (8, 8, 8)})
    build_optimizer(toy, "muon", cfg, ok)
    # fsdp cuts a matrix by rows (and an expert bank between matrices)
    mesh = object()
    fsdp = ShardLayout(
        (3,), (0,), {id(toy.proj.weight): ((0, 0),), id(toy.experts.weight): ((0, 0),)},
        {id(toy.proj.weight): (8, 8), id(toy.experts.weight): (4, 8, 8)}, ("dp_shard",),
    )
    shards = build_optimizer(toy, "muon", cfg, fsdp, mesh).shards
    assert shards == RowShards(mesh, "dp_shard", {id(toy.proj.weight): 8}), shards
    assert build_optimizer(toy, "muon", cfg, ok, mesh).shards is None
    # any other cut through a matrix: by columns, by tp, by two axes
    for param, cuts, axes in (
        (toy.proj.weight, ((0, 1),), ("dp_shard",)),
        (toy.proj.weight, ((0, 0),), ("tp",)),
        (toy.proj.weight, ((0, 0), (1, 0)), ("tp", "dp_shard")),
        (toy.experts.weight, ((0, -1),), ("dp_shard",)),
        (toy.experts.weight, ((0, 1),), ("dp_shard",)),
    ):
        bad = ShardLayout((2,) * len(axes), (0,) * len(axes), {id(param): cuts}, {id(param): tuple(param.shape)}, axes)
        try:
            build_optimizer(toy, "muon", cfg, bad, mesh)
        except ValueError as e:
            assert "whole" in str(e), e
        else:
            raise AssertionError(f"accepted a weight cut {cuts} over {axes}")
    # other optimizers don't care
    build_optimizer(toy, "adamw", cfg, bad)
    return f"qwen3: {len(muon)} muon matrices"


# (how many, rows, cols): rows that 3 ranks don't divide, fewer matrices than
# ranks, fewer rows than ranks
SHARDED = ((5, 10, 6), (4, 5, 12), (1, 7, 7), (2, 2, 9))


def _shards_worker(rank: int, ranks: int, backend: str, port: int):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, rank=rank, world_size=ranks, timeout=timedelta(seconds=120))
    device = torch.device(f"cuda:{rank}" if backend == "nccl" else "cpu")
    mesh = Mesh({"dp_shard": ranks})
    # bf16 newton-schulz batches differently on the owner than on one rank
    tol = 2e-2 if backend == "nccl" else 1e-5

    def shard(full: torch.Tensor) -> torch.Tensor:
        length, start, valid = padded_chunk(full.shape[0], ranks, rank)
        out = full.new_zeros(length, *full.shape[1:])
        out[:valid] = full[start:start + valid]
        return out

    # the same on every rank
    gen = torch.Generator().manual_seed(0)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device)

    whole = [nn.Parameter(rand(rows, cols)) for count, rows, cols in SHARDED for _ in range(count)]
    bank, bias = rand(3, 4, 6), rand(6)
    lr, wd = 0.02, 0.1
    msg = "PASS"
    try:
        sharded = [nn.Parameter(shard(p.detach())) for p in whole]
        ref_rest = [nn.Parameter(bank.clone()), nn.Parameter(bias.clone())]
        rest = [nn.Parameter(bank.clone()), nn.Parameter(shard(bias))]
        ref = Muon([{"params": [*whole, ref_rest[0]]}, {"params": ref_rest[1:], "muon": False}], lr=lr, weight_decay=wd)
        opt = Muon(
            [{"params": [*sharded, rest[0]]}, {"params": rest[1:], "muon": False}], lr=lr, weight_decay=wd,
            shards=RowShards(mesh, "dp_shard", {id(s): p.shape[0] for s, p in zip(sharded, whole, strict=True)}),
        )
        for step in range(3):
            for p, s in zip([*whole, *ref_rest], [*sharded, *rest], strict=True):
                p.grad = rand(*p.shape)
                s.grad = p.grad.clone() if s.shape == p.shape and s.dim() == 3 else shard(p.grad)
            ref.step()
            opt.step()
            for p, s in zip([*whole, *ref_rest], [*sharded, *rest], strict=True):
                want = p.detach() if s.dim() == 3 else shard(p.detach())
                diff = (s - want).abs().max().item()
                assert diff <= tol, f"step {step}: a {tuple(p.shape)} weight is off by {diff}"
                _, _, valid = padded_chunk(p.shape[0], ranks, rank)
                assert s.dim() == 3 or not s[valid:].any(), f"step {step}: padding rows of {tuple(p.shape)} moved"
        counts = [b.counts for b in opt._buckets if b.counts is not None]
        assert [sum(c) for c in counts] == [count for count, _, _ in SHARDED], counts
        work = [
            sum(c[coord] * min(rows, cols) ** 2 * max(rows, cols) for c, (_, rows, cols) in zip(counts, SHARDED, strict=True))
            for coord in range(ranks)
        ]
        assert max(work) - min(work) <= max(min(r, c) ** 2 * max(r, c) for _, r, c in SHARDED), work
        state = opt.state[sharded[0]]["momentum_buffer"]
        assert state.shape == sharded[0].shape, "momentum isn't sharded like its param"
    except AssertionError as e:
        msg = f"FAIL: {e}"
    except Exception as e:  # noqa: BLE001
        msg = f"ERROR: {type(e).__name__}: {e}"
    verdicts = [None] * ranks
    dist.all_gather_object(verdicts, msg)
    dist.destroy_process_group()
    bad = {r: v for r, v in enumerate(verdicts) if v != "PASS"}
    if bad:
        if rank == 0:
            print(" || ".join(f"rank{r}: {v}" for r, v in bad.items()), flush=True)
        raise SystemExit(1)


def check_shards(backend: str, ranks: int, port: int) -> str:
    mp.spawn(_shards_worker, args=(ranks, backend, port), nprocs=ranks)
    return f"{sum(count for count, _, _ in SHARDED)} matrices in rows over {ranks} ranks ({backend}) match muon on the whole matrices"


def check_trainer(port: int) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        base = trainer_test.write_inputs(tmp)
        steps, resume = trainer_test.STEPS, 2 * trainer_test.SAVE
        config = {
            **base, "mesh": {"dp": 2}, "eval": {"every": None},
            "optimizer": {**base["optimizer"], "name": "muon"},
            "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, "ckpt")},
        }
        losses, _ = trainer_test.run(tmp, "muon", config, 2, port)
        assert sorted(losses) == list(range(1, steps + 1)), f"logged steps {sorted(losses)}"
        assert losses[steps] < losses[1] - 0.05, f"the loss didn't go down: {losses}"

        resumed_root = os.path.join(tmp, "resumed")
        shutil.copytree(
            os.path.join(tmp, "ckpt", "run", str(resume)), os.path.join(resumed_root, "run", str(resume))
        )
        config["checkpointing"] = {**base["checkpointing"], "dir": resumed_root, "resume": resume}
        resumed, _ = trainer_test.run(tmp, "muon_resumed", config, 2, port + 1)
        rest = range(resume + 1, steps + 1)
        assert sorted(resumed) == list(rest), f"the resumed run logged steps {sorted(resumed)}"
        diff = trainer_test.worst(resumed, losses, rest)
        assert diff <= trainer_test.TOL, f"resumed from step {resume}, off by {diff:.4f}: {resumed} vs {losses}"

        # the same checkpoint onto row shards
        fsdp_root = os.path.join(tmp, "fsdp")
        shutil.copytree(
            os.path.join(tmp, "ckpt", "run", str(resume)), os.path.join(fsdp_root, "run", str(resume))
        )
        fsdp = {**config, **trainer_test.FSDP,
                "checkpointing": {**base["checkpointing"], "dir": fsdp_root, "resume": resume}}
        resharded, _ = trainer_test.run(tmp, "muon_fsdp", fsdp, 2, port + 2)
        assert sorted(resharded) == list(rest), f"the fsdp run logged steps {sorted(resharded)}"
        fsdp_diff = trainer_test.worst(resharded, losses, rest)
        assert fsdp_diff <= trainer_test.TOL, (
            f"fsdp from ddp's step {resume}, off by {fsdp_diff:.4f}: {resharded} vs {losses}"
        )

        tp = {**config, "mesh": {"tp": 2},
              "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, "tp")}}
        try:
            trainer_test.run(tmp, "muon_tp", tp, 2, port + 3)
        except AssertionError as e:
            assert "muon needs each weight matrix whole" in str(e), e
        else:
            raise AssertionError("muon ran on tensor-parallel pieces")
        return (
            f"ddp x2 {losses[1]:.3f} -> {losses[steps]:.3f}; resume from step {resume}: max loss diff "
            f"{diff:.4f}; fsdp x2 from the same checkpoint: {fsdp_diff:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    parser.add_argument("--ranks", type=int, default=3)
    args = parser.parse_args()
    if args.backend == "gloo":
        print(f"OK   newton-schulz: {check_newton_schulz()}")
        print(f"OK   update: {check_update()}")
        print(f"OK   builder: {check_builder()}")
    print(f"OK   row shards: {check_shards(args.backend, args.ranks, 29639)}")
    if args.backend == "gloo":
        print(f"OK   trainer: {check_trainer(29640)}")
