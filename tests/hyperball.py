"""
hyperball (torchure/optimizer/hyperball.py), on cpu.

run:
    uv run tests/hyperball.py
    uv run tests/hyperball.py --backend nccl --ranks 2    # row-shard check on gpus

1. closed-form update & sphere invariance: for both `base="muon"` (MuonH) and
   `base="adam"` (AdamH), every step matches
   W_{t+1} = R * normalize(W_t - lr * R * normalize(u_t)), pins ||W||_F to
   R = ||W_0||_F across steps, handles 3-d expert banks per slice, leaves
   zero-radius / zero-grad matrices finite, and routes non-hyperball groups
   through AdamW.
2. the builder: linear and expert-bank weights go to hyperball (with 0 weight
   decay); the head, tied embeddings, norms and biases go to adamw; fsdp row
   shards are passed as RowShards and tensor parallel cuts are refused.
3. row shards (3 ranks, gloo): for both `base="muon"` and `base="adam"`,
   ranks holding padded row shards step to the same weights as one unsharded
   HyperBall, keeping padding rows strictly zero and preserving R.
4. the trainer: a 2-rank ddp run's loss goes down and a resume from its own
   checkpoint follows the same loss curve, including fsdp resuming that
   checkpoint (resharding weights and optimizer state by rows).
"""

import argparse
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
from torchure.optimizer.hyperball import HyperBall
from torchure.optimizer.muon import RowShards, newton_schulz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trainer as trainer_test  # noqa: E402


def _retract(w: torch.Tensor, u: torch.Tensor, radius: float, lr: float) -> torch.Tensor:
    trial = w - (lr * radius / u.norm()) * u
    return trial * (radius / trial.norm())


def check_updates() -> str:
    for base in ("muon", "adam"):
        torch.manual_seed(0)
        lr, wd = 0.05, 0.1
        w = nn.Parameter(torch.randn(24, 40))
        bank = nn.Parameter(torch.randn(3, 12, 16))
        z = nn.Parameter(torch.zeros(8, 8))
        b = nn.Parameter(torch.randn(40))
        ref_b = nn.Parameter(b.detach().clone())

        opt = HyperBall(
            [
                {"params": [w, bank, z], "weight_decay": 0.0},
                {"params": [b], "weight_decay": wd, "hyperball": False},
            ],
            lr=lr, base=base,
        )
        ref = torch.optim.AdamW([ref_b], lr=lr, weight_decay=wd, betas=(0.9, 0.95))

        w0 = w.detach().clone()
        r0 = w0.norm().item()
        bank_r0 = bank.detach().norm(dim=(-2, -1))
        g0 = torch.randn(24, 40)

        for step in range(4):
            w.grad = g0.clone() if step == 0 else torch.randn(24, 40)
            bank.grad = torch.randn(3, 12, 16)
            z.grad = torch.randn(8, 8)
            b.grad = torch.randn(40)
            ref_b.grad = b.grad.clone()
            opt.step()
            ref.step()

            if step == 0:
                if base == "muon":
                    u0 = newton_schulz(g0, 5)
                else:
                    # on step 1, bias-corrected m_hat = g0 and v_hat = g0^2
                    u0 = g0 / (g0.abs() + 1e-8)
                want = _retract(w0, u0, r0, lr)
                assert torch.allclose(w, want, atol=1e-5), f"{base}: {(w - want).abs().max()}"

            # radius stays pinned to initial frobenius norm on every step
            assert abs(w.norm().item() - r0) < 1e-5, f"{base} step {step}: {w.norm().item()} vs {r0}"
            assert torch.allclose(bank.norm(dim=(-2, -1)), bank_r0, atol=1e-5)
            # zero-radius matrix stays finite and zero
            assert torch.equal(z, torch.zeros_like(z))
            assert torch.allclose(b, ref_b, atol=1e-6)

        # state_dict roundtrip preserves exact radius and moments
        state = opt.state_dict()
        again = HyperBall(
            [
                {"params": [w, bank, z], "weight_decay": 0.0},
                {"params": [b], "weight_decay": wd, "hyperball": False},
            ],
            lr=lr, base=base,
        )
        again.load_state_dict(state)
        assert abs(again.state[w]["radius"] - r0) < 1e-7
        assert again.state[b]["step"] == 4

    try:
        HyperBall([nn.Parameter(torch.randn(8))], lr=0.01)
    except AssertionError as e:
        assert "matrices" in str(e)
    else:
        raise AssertionError("a vector in a hyperball group")

    try:
        HyperBall([nn.Parameter(torch.randn(4, 4))], base="sgd")
    except AssertionError as e:
        assert "base" in str(e)
    else:
        raise AssertionError("invalid base accepted")

    return "muon & adam bases match closed form, keep ||W||_F == ||W_0||_F, adamw matches torch"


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
        opt = build_optimizer(model, "hyperball", cfg)
        assert [g["hyperball"] for g in opt.param_groups] == [True, False, False]
        assert [g["weight_decay"] for g in opt.param_groups] == [0.0, 0.1, 0.0]
        seen = [names[id(p)] for g in opt.param_groups for p in g["params"]]
        assert sorted(seen) == sorted(names.values())
        return [{names[id(p)] for p in g["params"]} for g in opt.param_groups]

    toy = Toy()
    hb, decayed, rest = groups(toy)
    assert hb == {"proj.weight", "experts.weight"}, hb
    assert decayed == {"token_emb.weight", "lm_head.weight"}, decayed
    assert rest == {"proj.bias", "norm.weight", "norm.bias", "gate"}, rest

    qwen = MODEL_REGISTRY["qwen3_dense"](
        num_layers=2, num_heads=4, num_kv_heads=2, emb_dim=32, head_dim=8, ffn_dim=64, vocab_size=64,
    )
    hb, decayed, rest = groups(qwen)
    assert decayed == {"token_emb.weight"}, decayed
    assert hb and all(n.endswith("_proj.weight") for n in hb), hb
    assert all(qwen.get_parameter(n).dim() == 1 for n in rest), rest

    mesh = object()
    fsdp = ShardLayout(
        (3,), (0,), {id(toy.proj.weight): ((0, 0),), id(toy.experts.weight): ((0, 0),)},
        {id(toy.proj.weight): (8, 8), id(toy.experts.weight): (4, 8, 8)}, ("dp_shard",),
    )
    shards = build_optimizer(toy, "hyperball", cfg, fsdp, mesh).shards
    assert shards == RowShards(mesh, "dp_shard", {id(toy.proj.weight): 8}), shards

    tp = ShardLayout((2,), (0,), {id(toy.proj.weight): ((0, 0),)}, {id(toy.proj.weight): (8, 8)}, ("tp",))
    try:
        build_optimizer(toy, "hyperball", cfg, tp, mesh)
    except ValueError as e:
        assert "tensor parallel" in str(e), e
    else:
        raise AssertionError("tp cut accepted")
    return "groups match muon split with wd=0 on constrained matrices; fsdp row shards ok, tp refused"


def _row_shard_worker(rank: int, world: int, port: int, backend: str, base: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, rank=rank, world_size=world, timeout=timedelta(minutes=2))
    try:
        mesh = Mesh({"dp_shard": world})
        torch.manual_seed(11)
        shapes = ((17, 12), (17, 12), (24, 16), (7, 20), (13, 13))
        full_params = [nn.Parameter(torch.randn(s, device=device)) for s in shapes]
        whole_opt = HyperBall(full_params, lr=0.04, base=base)

        sharded_params, rows, meta = [], {}, []
        for full in full_params:
            length, start, valid = padded_chunk(full.shape[0], world, rank)
            buf = torch.zeros(length, full.shape[1], device=device)
            if valid:
                buf[:valid].copy_(full.data[start:start + valid])
            p = nn.Parameter(buf)
            sharded_params.append(p)
            rows[id(p)] = full.shape[0]
            meta.append((start, valid))

        shard_opt = HyperBall(
            sharded_params, lr=0.04, base=base, shards=RowShards(mesh, "dp_shard", rows),
        )

        for step in range(4):
            torch.manual_seed(200 + step)
            for full, p, (start, valid) in zip(full_params, sharded_params, meta, strict=True):
                g = torch.randn_like(full)
                full.grad = g
                p.grad = torch.zeros_like(p)
                if valid:
                    p.grad[:valid].copy_(g[start:start + valid])
            whole_opt.step()
            shard_opt.step()

            for full, p, (start, valid) in zip(full_params, sharded_params, meta, strict=True):
                if valid:
                    assert torch.allclose(p[:valid], full[start:start + valid], atol=1e-5, rtol=1e-5), (
                        f"{base} step {step} rank {rank}: max {(p[:valid] - full[start:start + valid]).abs().max()}"
                    )
                if valid < p.shape[0]:
                    assert torch.equal(p[valid:], torch.zeros_like(p[valid:])), "padding modified"
    finally:
        dist.destroy_process_group()


def check_row_shards(backend: str, world: int, port_base: int) -> str:
    for i, base in enumerate(("muon", "adam")):
        mp.spawn(_row_shard_worker, args=(world, port_base + i, backend, base), nprocs=world, join=True)
    return f"{world} ranks ({backend}), padded shards match unsharded for muon & adam bases"


def check_trainer(port_base: int) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        base = trainer_test.write_inputs(tmp)
        steps, resume = trainer_test.STEPS, 2 * trainer_test.SAVE
        config = {
            **base, "mesh": {"dp": 2}, "eval": {"every": None},
            "optimizer": {
                **base["optimizer"], "name": "hyperball",
                "config": {**base["optimizer"]["config"], "lr": 3e-2, "base": "muon"},
            },
            "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, "ckpt")},
        }
        losses, _ = trainer_test.run(tmp, "hb", config, 2, port_base)
        assert sorted(losses) == list(range(1, steps + 1)), f"logged steps {sorted(losses)}"
        assert losses[steps] < losses[1] - 0.05, f"the loss didn't go down: {losses}"

        resumed_root = os.path.join(tmp, "resumed")
        shutil.copytree(
            os.path.join(tmp, "ckpt", "run", str(resume)),
            os.path.join(resumed_root, "run", str(resume)),
        )
        config["checkpointing"] = {**base["checkpointing"], "dir": resumed_root, "resume": resume}
        resumed, _ = trainer_test.run(tmp, "hb_resumed", config, 2, port_base + 1)
        rest = range(resume + 1, steps + 1)
        assert sorted(resumed) == list(rest), f"the resumed run logged steps {sorted(resumed)}"
        diff = trainer_test.worst(resumed, losses, rest)
        assert diff <= trainer_test.TOL, f"resumed from step {resume}, off by {diff:.4f}"

        fsdp_root = os.path.join(tmp, "fsdp")
        shutil.copytree(
            os.path.join(tmp, "ckpt", "run", str(resume)),
            os.path.join(fsdp_root, "run", str(resume)),
        )
        fsdp = {
            **config, **trainer_test.FSDP,
            "checkpointing": {**base["checkpointing"], "dir": fsdp_root, "resume": resume},
        }
        resharded, _ = trainer_test.run(tmp, "hb_fsdp", fsdp, 2, port_base + 2)
        assert sorted(resharded) == list(rest), f"the fsdp run logged steps {sorted(resharded)}"
        fsdp_diff = trainer_test.worst(resharded, losses, rest)
        assert fsdp_diff <= trainer_test.TOL, (
            f"fsdp from ddp's step {resume}, off by {fsdp_diff:.4f}"
        )
        return (
            f"ddp x2 {losses[1]:.3f} -> {losses[steps]:.3f}; "
            f"resume max diff {diff:.4f}; fsdp reshard diff {fsdp_diff:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="gloo", choices=("gloo", "nccl"))
    parser.add_argument("--ranks", type=int, default=3)
    parser.add_argument("--port-base", type=int, default=29840)
    args = parser.parse_args()
    if args.backend == "nccl":
        print(f"ok  row_shards  {check_row_shards('nccl', args.ranks, args.port_base)}")
        return
    for name, fn in (
        ("updates", check_updates),
        ("builder", check_builder),
        ("row_shards", lambda: check_row_shards("gloo", args.ranks, args.port_base)),
        ("trainer", lambda: check_trainer(args.port_base + 10)),
    ):
        print(f"ok  {name:<12}{fn()}")


if __name__ == "__main__":
    main()
