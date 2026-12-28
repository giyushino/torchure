"""
the looped transformer's random-depth training, truncated backprop and
state injection (models/looped/looped.py), on cpu.

run: uv run tests/looped_depth.py            (gloo, up to 4 ranks, no network)
     uv run tests/looped_depth.py --only trainer

single process: the defaults are still the plain looped model (state_dict
keys, outputs equal to the bit against the unrolled reference); the depth of
a step is a function of (loop_seed, step) and nothing else; injection and the
truncated backward against hand-written references; evaluation at more loops
than trained; one compiled graph per grad mode whatever depths are drawn.

2 gloo ranks, engine level: every rank draws the same depth each step while
their torch rngs differ, and the fsdp grads (the core is one unit, called
once per forward) match a single-process reference run at that depth.

trainer: a ddp run with every option on logs the depth of each step; fsdp,
tp (sequence parallel: the injection weight is synced as the norms are) and
pp layouts resume its step-2 checkpoint and must reproduce its loss curve
and depths, which they would not if a rank drew another depth or the step
counter did not survive the checkpoint.
"""

import argparse
import os
import re
import sys
import tempfile
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch._dynamo.testing import CompileCounter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trainer as trainer_test  # noqa: E402  (tests/trainer.py: the cpu launcher)

from torchure.core.mesh import Mesh  # noqa: E402
from torchure.core.meta import materialize  # noqa: E402
from torchure.core.placement import Shard  # noqa: E402
from torchure.models.looped.looped import LoopedQwen3  # noqa: E402
from torchure.models.qwen3.qwen3 import Qwen3  # noqa: E402
from torchure.parallelism.fsdp2 import FSDP  # noqa: E402

VOCAB = 64
SEQ = 12
QWEN = {"num_heads": 4, "num_kv_heads": 2, "emb_dim": 32, "head_dim": 8, "vocab_size": VOCAB}
LOOPED = {**QWEN, "prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1}
# every option on
FULL = {
    **LOOPED, "loop_dist": "uniform", "loop_min": 1, "loop_max": 5, "grad_loops": 2,
    "injection": "linear", "loop_seed": 3,
}


def build(cfg, seed=0):
    torch.manual_seed(seed)
    model = LoopedQwen3(**cfg)
    model.init_weights()
    return model


def ids(batch=2, seed=1):
    return torch.randint(0, VOCAB - 2, (batch, SEQ), generator=torch.Generator().manual_seed(seed))


def lm_loss(model, x):
    return F.cross_entropy(model(x)[:, :-1].flatten(0, 1), x[:, 1:].flatten())


def manual(model, x, loops, grad_loops=None):
    """the forward written out: prelude, `loops` core passes with injection, coda."""
    grad_loops = loops if grad_loops is None else min(grad_loops, loops)
    core = model.core
    cos, sin = model.rope(torch.arange(x.shape[1]).expand(x.shape[0], -1), cacheable=True)
    h = model.token_emb(x)
    for block in model.blocks[:model.core_index]:
        h = block(h, cos, sin)
    e, state = h, h
    if core.injection != "none":
        state = torch.zeros_like(e)
    for i in range(loops):
        if i == loops - grad_loops:
            state = state.detach()
        with torch.set_grad_enabled(i >= loops - grad_loops):
            if core.injection == "add":
                state = state + e
            elif core.injection == "linear":
                state = torch.cat([state, e], dim=-1) @ core.inject.weight.t()
            for layer in core.layers:
                state = layer(state, cos, sin)
    for block in model.blocks[model.core_index + 1:]:
        state = block(state, cos, sin)
    return model.lm_head(model.norm(state))


def test_defaults_unchanged():
    """no option set: the old state_dict, the old function, to the bit."""
    model = build(LOOPED)
    block = [k for k in Qwen3(num_layers=1, **QWEN).state_dict() if k.startswith("blocks.0.")]
    names = [k.removeprefix("blocks.0.") for k in block]
    expected = (
        ["token_emb.weight"]
        + [f"blocks.0.{n}" for n in names]
        + [f"blocks.1.layers.{i}.{n}" for i in range(2) for n in names]
        + [f"blocks.2.{n}" for n in names]
        + ["norm.weight", "lm_head.weight"]
    )
    assert list(model.state_dict()) == expected, list(model.state_dict())
    assert not model.core.dynamic and model.balance_step() == {}

    # the unrolled reference of tests/experimental_archs.py, compared exactly
    blocks = model.transformer_blocks()
    flat = Qwen3(num_layers=8, **QWEN)
    flat.load_state_dict(
        {k: v for k, v in model.state_dict().items() if not k.startswith("blocks.")}, strict=False
    )
    flat.blocks = torch.nn.ModuleList(blocks[:1] + blocks[1:3] * 3 + blocks[3:])
    x = ids()
    out = model(x)
    assert torch.equal(out, flat(x))
    # a draw from the global rng between two forwards changes nothing either
    torch.rand(3)
    assert torch.equal(model(x), out)

    # the python-driven loop with nothing to vary is the same function
    pinned = build({**LOOPED, "loop_dist": "uniform", "loop_min": 3, "loop_max": 3})
    assert pinned.core.dynamic
    pinned.load_state_dict(model.state_dict())  # no loop_step in it: tolerated
    for ckpt in (False, True):
        model.activation_checkpointing = pinned.activation_checkpointing = ckpt
        model.zero_grad()
        pinned.zero_grad()
        a, b = lm_loss(model, x), lm_loss(pinned, x)
        a.backward()
        b.backward()
        assert torch.equal(a, b)
        for (name, p), q in zip(model.named_parameters(), pinned.parameters(), strict=True):
            torch.testing.assert_close(q.grad, p.grad, msg=name)


def test_depth_schedule():
    """a step's depth depends on (loop_seed, step) only, and stays in bounds."""
    for dist_name in ("uniform", "poisson_lognormal"):
        cfg = {**LOOPED, "num_loops": 8, "loop_dist": dist_name, "loop_max": 40}
        a, b = build(cfg, seed=0), build(cfg, seed=123)
        torch.manual_seed(5)
        first = [a.sample_loops(s) for s in range(2000)]
        state = torch.get_rng_state()
        assert first == [b.sample_loops(s) for s in range(2000)], "depends on the torch rng"
        assert torch.equal(state, torch.get_rng_state()), "the draw moved the global rng"
        assert min(first) >= 1 and max(first) <= 40 and len(set(first)) > 8
        other = build({**cfg, "loop_seed": 1})
        assert first != [other.sample_loops(s) for s in range(2000)]
        if dist_name == "poisson_lognormal":
            mean = sum(first) / len(first)
            assert abs(mean - 8) < 0.4, mean
    # the default bounds keep the uniform mean at num_loops
    model = build({**LOOPED, "num_loops": 8, "loop_dist": "uniform"})
    draws = [model.sample_loops(s) for s in range(4000)]
    assert (min(draws), max(draws)) == (1, 15) and abs(sum(draws) / 4000 - 8) < 0.3


def test_step_counter():
    """balance_step reports the depth the step ran and advances; a state_dict resumes it."""
    model = build(FULL)
    assert "loop_step" in model.state_dict() and "blocks.1.inject.weight" in model.state_dict()
    x = ids()
    ran = []
    hook = model.core.register_forward_pre_hook(lambda m, args: ran.append(m.depth()))
    logged = []
    for step in range(6):
        model(x)
        model(x)  # a second microbatch of the step: the same depth
        logged.append(model.balance_step())
        assert int(model.loop_step) == step + 1
    want = [model.sample_loops(s) for s in range(6)]
    assert [int(m["loops"]) for m in logged] == want
    assert [int(m["grad_loops"]) for m in logged] == [min(w, 2) for w in want]
    assert ran == [(w, min(w, 2)) for w in want for _ in range(2)], ran
    assert len(set(want)) > 1, "pick a seed whose first steps differ"

    resumed = build(FULL, seed=9)
    resumed(x)  # a forward before the load must not pin the step
    resumed.load_state_dict(model.state_dict())
    resumed(x)
    assert int(resumed.balance_step()["loops"]) == model.sample_loops(6)

    # evaluation runs num_loops whatever training drew, and num_loops can be raised
    model.eval()
    ran.clear()
    with torch.no_grad():
        base = model(x)
        model.core.num_loops = 9
        more = model(x)
    assert ran == [(3, 2), (9, 2)], ran
    assert torch.isfinite(more).all() and (more - base).abs().max() > 1e-5
    hook.remove()


def test_injection_and_truncation():
    """outputs and grads against the forward written out by hand."""
    x = ids()
    for injection in ("add", "linear"):
        for loops, grad_loops in ((4, None), (4, 1), (4, 2), (2, 3)):
            cfg = {**LOOPED, "num_loops": loops, "injection": injection, "grad_loops": grad_loops}
            for ckpt in (False, True):
                model = build(cfg)
                model.activation_checkpointing = ckpt
                reference = build(cfg)
                out = model(x)
                want = manual(reference, x, loops, grad_loops)
                torch.testing.assert_close(out, want)
                F.cross_entropy(out[:, :-1].flatten(0, 1), x[:, 1:].flatten()).backward()
                F.cross_entropy(want[:, :-1].flatten(0, 1), x[:, 1:].flatten()).backward()
                for (name, p), q in zip(
                    model.named_parameters(), reference.parameters(), strict=True
                ):
                    assert p.grad is not None, f"{name} got no grad"
                    torch.testing.assert_close(p.grad, q.grad, msg=f"{injection} {loops} {name}")

    # the cut is real: the full backward gives the core other grads
    full = build({**LOOPED, "num_loops": 4, "injection": "add"})
    cut = build({**LOOPED, "num_loops": 4, "injection": "add", "grad_loops": 1})
    lm_loss(full, x).backward()
    lm_loss(cut, x).backward()
    w = "blocks.1.layers.0.ffn.down_proj.weight"
    a, b = dict(full.named_parameters())[w].grad, dict(cut.named_parameters())[w].grad
    assert (a - b).abs().max() > 1e-6

    # the state starts from noise when asked to: two forwards differ, in training and eval
    noisy = build({**LOOPED, "injection": "add", "state_init_std": 0.5})
    assert (noisy(x) - noisy(x)).abs().max() > 1e-6

    for bad in ({"grad_loops": 1}, {"state_init_std": 0.1}, {"injection": "concat"},
                {"loop_dist": "normal"}, {"loop_dist": "uniform", "loop_min": 4, "loop_max": 2}):
        try:
            LoopedQwen3(**LOOPED, **bad)
        except AssertionError:
            continue
        raise AssertionError(f"{bad} should be refused")


def test_meta_build():
    """the sharded path: meta -> materialize -> init sets the counter and the injection weight."""
    with torch.device("meta"):
        model = LoopedQwen3(**FULL)
    materialize(model, torch.device("cpu"))
    model.loop_step.fill_(77)  # whatever the allocation held
    model.init_weights()
    assert int(model.loop_step) == 0 and model.core.inject.weight.std() > 0
    assert torch.isfinite(model(ids())).all()
    plan = model.tp_plan(2)
    assert any(m is model.core.inject for m in plan["seq_local"])
    assert model.pp_plan()["costs"] == [1, 6, 1]


def test_compile_graphs():
    """
    what the trainer does (compile each block's forward): with random depth
    the graphs are one core iteration with grad and one without, whatever
    depths are drawn. the fixed model retraces its unrolled loop per depth.
    """
    x = ids()
    counts = {}
    for name, cfg in (("random", FULL), ("fixed", LOOPED)):
        torch._dynamo.reset()
        model, reference = build(cfg), build(cfg)
        counter = CompileCounter()
        model.core.forward = torch.compile(model.core.forward, backend=counter)
        seen = []
        for depth in (3, 5, 1, 4, 2):
            if name == "fixed":
                model.core.num_loops = reference.core.num_loops = depth
            else:
                # steps whose depth this is
                step = next(s for s in range(1000) if model.sample_loops(s) == depth)
                model._step, model._loops = step, None
                reference._step, reference._loops = step, None
            loss = lm_loss(model, x)
            loss.backward()
            torch.testing.assert_close(loss, lm_loss(reference, x))
            seen.append(counter.frame_count)
        counts[name] = seen
    torch._dynamo.reset()
    # (the frame that hands over to python, and the two iterations)
    assert len(set(counts["random"])) == 1 and counts["random"][0] <= 3, counts
    assert counts["fixed"] == [1, 2, 3, 4, 5], counts


# --- 2 ranks, engine level ---------------------------------------------------


def _fsdp_worker(rank: int, world: int, port: int, failures, depths):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    mesh = Mesh({"dp": world})
    x = ids(batch=world, seed=7)
    errors, mine = [], []
    reference = build(FULL)
    model = build(FULL)
    fsdp = FSDP(model, mesh, model.blocks, shard_dim="dp", replicate_dim=None)
    # what the trainer does after the build: a random stream per data rank
    torch.manual_seed(1000 + rank)
    for step in range(5):
        torch.rand(rank + 1)  # the ranks' streams drift further apart
        lm_loss(reference, x).backward()
        lm_loss(model, x[rank:rank + 1]).backward()
        fsdp.sync()
        for (name, p), q in zip(model.named_parameters(), reference.parameters(), strict=True):
            expected = Shard(0).local_slice(q.grad, world, rank)
            if p.grad is None or not torch.allclose(p.grad, expected, rtol=1e-4, atol=1e-6):
                errors.append(f"step {step} {name}")
            p.grad = q.grad = None
        mine.append(int(model.balance_step()["loops"]))
        assert int(reference.balance_step()["loops"]) == mine[-1]
    depths.append((rank, mine))
    if errors:
        failures.append(f"rank {rank}: grads differ in {errors[:6]}")
    dist.destroy_process_group()


def test_ranks_agree():
    world = 2
    manager = mp.Manager()
    failures, depths = manager.list(), manager.list()
    mp.spawn(_fsdp_worker, args=(world, 31711, failures, depths), nprocs=world)
    assert not failures, list(failures)
    by_rank = dict(depths)
    assert by_rank[0] == by_rank[1], by_rank
    assert len(set(by_rank[0])) > 1, f"every step drew the same depth: {by_rank[0]}"


# --- the trainer -------------------------------------------------------------

# at the default 1e-8, adam steps a near-zero grad by ~lr whatever its size, so
# fp rounding (another cpu's kernels, another torch) moves these losses past
# trainer_test.TOL with no layout change at all. this keeps rounding under
# 1e-4, and a dropped or doubled grad sync still fails (notes/CI_ROUNDING.md)
ADAM_EPS = 5e-4
LOOPS = re.compile(r"^step=(\d+) .*\|\| loops=([\d.]+)")
LAYOUTS = [
    ("fsdp dp_shard=2", {"dp_shard": 2}, trainer_test.FSDP),
    ("fsdp + activation checkpointing", {"dp_shard": 2},
     {**trainer_test.FSDP, "activation_checkpointing": True}),
    ("ddp dp=2 x tp=2", {"dp": 2, "tp": 2}, {}),
    ("pp=2 x ddp dp=2", {"pp": 2, "dp": 2}, {}),
]


def logged_loops(tmp: str, name: str) -> dict[int, int]:
    out = {}
    with open(os.path.join(tmp, f"{name}.rank0.log")) as f:
        for line in f:
            if m := LOOPS.match(line):
                out[int(m.group(1))] = round(float(m.group(2)))
    return out


def test_trainer():
    steps, resume = trainer_test.STEPS, trainer_test.RESUME
    model_cfg = {k: v for k, v in FULL.items()} | {"ffn_dim": 64}
    probe = LoopedQwen3(**model_cfg)
    want = {s + 1: probe.sample_loops(s) for s in range(steps)}
    assert len(set(want.values())) > 2, want
    with tempfile.TemporaryDirectory() as tmp:
        base = trainer_test.write_inputs(tmp)
        base["model"] = {"name": "looped_qwen3", "config": model_cfg}
        base["optimizer"]["config"]["eps"] = ADAM_EPS
        root = os.path.join(tmp, "ref_ckpt")
        config = {**base, "mesh": {"dp": 2},
                  "checkpointing": {**base["checkpointing"], "dir": root}}
        reference, ref_evals = trainer_test.run(tmp, "ref", config, 2, 31712)
        assert sorted(reference) == list(range(1, steps + 1)), reference
        assert logged_loops(tmp, "ref") == want, (logged_loops(tmp, "ref"), want)
        assert reference[steps] < reference[1], reference

        rest = range(resume + 1, steps + 1)
        for i, (name, mesh, overrides) in enumerate(LAYOUTS):
            world = 1
            for size in mesh.values():
                world *= size
            tag = f"layout{i}"
            copy = os.path.join(tmp, f"{tag}_ckpt")
            trainer_test.shutil.copytree(
                os.path.join(root, "run", str(resume)), os.path.join(copy, "run", str(resume))
            )
            config = {**base, **overrides, "mesh": mesh,
                      "checkpointing": {**base["checkpointing"], "dir": copy, "resume": resume}}
            resumed, evals = trainer_test.run(tmp, tag, config, world, 31713 + i)
            assert sorted(resumed) == list(rest), f"{name}: logged steps {sorted(resumed)}"
            diff = max(abs(resumed[s] - reference[s]) for s in rest)
            assert diff <= trainer_test.TOL, f"{name}: off by {diff:.4f}: {resumed} vs {reference}"
            loops = logged_loops(tmp, tag)
            assert loops == {s: want[s] for s in rest}, f"{name}: depths {loops} vs {want}"
            for step, loss in evals.items():
                assert abs(loss - ref_evals[step]) <= trainer_test.TOL, (name, evals, ref_evals)
            print(f"  [{name}] resumed at step {resume}: max loss diff {diff:.5f}, depths {loops}",
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="run the tests whose name contains this")
    args = parser.parse_args()
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in tests:
        if args.only and args.only not in name:
            continue
        try:
            fn()
            print(f"[{name}] PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAIL: {type(e).__name__}: {e}", flush=True)
            failed.append(name)
    raise SystemExit(1 if failed else 0)
