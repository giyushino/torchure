"""
FSDP.full_params: the full weights read back out of the shards, between steps.

run (gloo/cpu): uv run tests/fsdp_full_params.py

on 1 to 4 ranks, tied (qwen3) and untied (llama3) models whose rows do not
divide by the rank count:

  values     every named parameter once, bit for bit what the shards hold
             (assembled here with plain torch.distributed), before and after
             optimizer steps; full_params(bf16) is the cast of the fp32 values
  meta init  the same for a model materialized as shards
  hsdp       gathered along dp_shard only, equal on every rank
  frozen     params fsdp does not shard are included
  no trace   a run that exports (or abandons an export halfway) every step has
             the losses of one that never does
  refusals   not while a unit is gathered, and at the call, not at next()
"""

import os
import socket
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchure.core.mesh import Mesh
from torchure.models.builder import build_model
from torchure.parallelism.fsdp2 import FSDP

VOCAB = 61      # odd widths: no rank count above 1 divides the vocab or the mlp
SHAPE = {"num_layers": 2, "num_heads": 2, "num_kv_heads": 1, "emb_dim": 32, "vocab_size": VOCAB,
         "ffn_dim": 43}
CONFIGS = {
    "qwen3_dense": {**SHAPE, "head_dim": 16},
    "llama3": {**SHAPE, "tie_embeddings": False},
}


def build(name: str):
    torch.manual_seed(0)
    model = build_model(name, CONFIGS[name])
    model.init_weights()
    return model


def wrap(model, mesh, replicate_dim=None, **kwargs) -> FSDP:
    return FSDP(model, mesh, model.blocks, shard_dim="dp", replicate_dim=replicate_dim,
                param_dtype=torch.bfloat16, **kwargs)


def batch(step: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(100 * step + dist.get_rank())
    return torch.randint(0, VOCAB, (2, 12), generator=g)


def train_step(model, fsdp, optimizer, step: int) -> float:
    ids = batch(step)
    logits = model(ids).float()
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
    loss.backward()
    fsdp.sync()
    optimizer.step()
    optimizer.zero_grad()
    return loss.item()


def assemble(model, fsdp, mesh) -> dict[str, torch.Tensor]:
    """the full weights from every rank's param.data, without FSDP's own code."""
    out = {}
    for name, param in model.named_parameters():
        shape = fsdp.full_shape_of(param)
        if fsdp.shard_dim_of(param) is None:
            out[name] = param.detach().clone()
            continue
        shards = [None] * mesh.size("dp")
        dist.all_gather_object(shards, param.data.clone(), group=mesh.get_group("dp"))
        out[name] = torch.cat(shards)[: shape[0]]
    return out


def check_export(model, fsdp, mesh) -> dict[str, torch.Tensor]:
    want = assemble(model, fsdp, mesh)
    pairs = list(fsdp.full_params())
    got = dict(pairs)
    assert len(pairs) == len(got) and got.keys() == want.keys(), (
        f"names: {sorted(n for n, _ in pairs)} != {sorted(want)}"
    )
    # compared after the iterator is exhausted: what it yielded stays valid
    for name, tensor in want.items():
        assert got[name].dtype == tensor.dtype and torch.equal(got[name], tensor), name
    for name, tensor in fsdp.full_params(torch.bfloat16):
        assert tensor.dtype == torch.bfloat16, name
        assert torch.equal(tensor, want[name].to(torch.bfloat16)), f"{name}: bf16 is not the cast"
    if fsdp.group_size > 1:
        assert fsdp.unsharded_bytes_live() == 0
    return got


def test_values(mesh, name):
    model = build(name)
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    fsdp = wrap(model, mesh)
    for n, tensor in check_export(model, fsdp, mesh).items():
        assert torch.equal(tensor, initial[n]), f"{n}: not the weights it was built with"
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(2):
        train_step(model, fsdp, optimizer, step)
        trained = check_export(model, fsdp, mesh)
    assert not any(torch.equal(trained[n], initial[n]) for n in initial), "nothing trained"
    assert ("lm_head.weight" in trained) == (name == "llama3")
    # loads into a plain model
    plain = build(name)
    missing, unexpected = plain.load_state_dict(trained, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}


def test_meta(mesh, name):
    if mesh.size("dp") == 1:
        return
    with torch.device("meta"):
        model = build_model(name, CONFIGS[name])
    fsdp = wrap(model, mesh, device=torch.device("cpu"))
    torch.manual_seed(dist.get_rank())
    model.init_weights()
    fsdp.finish_init()
    check_export(model, fsdp, mesh)


def test_frozen(mesh, name):
    model = build(name)
    frozen = {"blocks.0.norm1.weight", "blocks.1.ffn.up_proj.weight"}
    for n, p in model.named_parameters():
        p.requires_grad_(n not in frozen)
    fsdp = wrap(model, mesh)
    assert frozen <= check_export(model, fsdp, mesh).keys()


def test_no_trace(mesh, name):
    def run(export):
        model = build(name)
        fsdp = wrap(model, mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        losses = []
        for step in range(4):
            losses.append(train_step(model, fsdp, optimizer, step))
            export(fsdp)
        return losses

    def abandon(fsdp):
        weights = fsdp.full_params(torch.bfloat16)
        for _ in range(3):
            next(weights)
        weights.close()

    plain = run(lambda fsdp: None)
    assert run(lambda fsdp: list(fsdp.full_params())) == plain, "an export changed the training"
    assert run(abandon) == plain, "an abandoned export changed the training"


def test_refusals(mesh, name):
    if mesh.size("dp") == 1:
        return
    model = build(name)
    fsdp = wrap(model, mesh)
    with torch.no_grad():
        model(batch(0))         # no backward: the root unit stays gathered
    try:
        fsdp.full_params()      # (never iterated)
    except AssertionError as e:
        assert "between steps" in str(e)
    else:
        raise AssertionError("read the weights while a unit was gathered")
    fsdp.reshard()
    check_export(model, fsdp, mesh)


def test_hsdp(name):
    mesh = Mesh({"dp_replicate": 2, "dp": 2})
    model = build(name)
    fsdp = wrap(model, mesh, replicate_dim="dp_replicate")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for step in range(2):
        train_step(model, fsdp, optimizer, step)
    mine = check_export(model, fsdp, mesh)
    for n, tensor in mine.items():
        first = tensor.clone()
        dist.broadcast(first, src=0)
        assert torch.equal(first, tensor), f"{n} differs between replicas"


def worker(rank: int, world_size: int, port: int):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=120))
    mesh = Mesh({"dp": world_size})
    # an exception ends this rank; the others then fail on the lost peer
    for name in CONFIGS:
        for test in (test_values, test_meta, test_frozen, test_no_trace, test_refusals):
            test(mesh, name)
        if world_size == 4:
            test_hsdp(name)
        if rank == 0:
            print(f"ok  {name}, {world_size} rank{'s' if world_size > 1 else ''}", flush=True)
    dist.destroy_process_group()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for ranks in (1, 2, 3, 4):
        mp.spawn(worker, args=(ranks, free_port()), nprocs=ranks)
    print("all full_params tests passed")
