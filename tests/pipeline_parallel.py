"""
equivalence tests for torchure/parallelism/pipeline_parallel.py.

run (gloo/cpu, no gpus needed):
    uv run tests/pipeline_parallel.py
    uv run tests/pipeline_parallel.py --only "1f1b pp=2 m=4"   # scenarios by name
    uv run tests/pipeline_parallel.py --bubble                 # measured vs theoretical bubble

the invariant: pipeline parallel changes where the layers run, never the
math. a pp run must match one process holding the full model: same loss, and
each stage's grads and trained weights must be the full model's for the
params it holds. every rank rebuilds the single-process reference locally
(same seed, same deterministic batch), so nothing is gathered for the
comparison.

a scenario is a mesh (pp x dp), the schedule (gpipe / 1f1b), the number of
microbatches per step and ddp on the dp axis. (fsdp doesn't compose with pp
yet: it assumes each backward follows its own forward, and a pipeline stage
runs several forwards first.)

checks, per scenario:
    stages        every block is on exactly one stage; the tied embedding /
                  head weight is on the first and last stage only
    grads         one step: the loss, and every held param's grad after the
                  dp sync and the tied-weight swap
    act ckpt      the same with activation checkpointing on
    training      3 adamw steps with clipping: per-step loss, the clipped
                  global grad norm (summed over stages, the tied weight
                  counted once) and the trained weights
    meta init     built from the meta device, no rank holds another stage's
                  weights, and both ends hold the same tied weight
"""

import argparse
import os
import time
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from torchure.core import collective as C
from torchure.core.grad_helper import clip_grad_norm
from torchure.core.mesh import Mesh, build_mesh
from torchure.core.meta import materialize
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.parallelism.data_parallel import DDP
from torchure.parallelism.pipeline_parallel import PP, stage_blocks

CFG = {
    "num_layers": 5,   # not a multiple of the stage counts: stages are uneven
    "num_heads": 4,
    "num_kv_heads": 2,
    "emb_dim": 32,
    "head_dim": 8,
    "ffn_dim": 64,
    "vocab_size": 64,
}
SEQ = 12
MICRO = 2          # sequences per dp rank per microbatch
STEPS = 3
MAX_NORM = 0.5     # small enough that clipping is active
IGNORE = -100


@dataclass(frozen=True)
class Scenario:
    pp: int
    schedule: str = "1f1b"
    m: int = 4
    dp: int = 1

    @property
    def world(self) -> int:
        return self.pp * self.dp

    @property
    def name(self) -> str:
        dp = f" x ddp dp={self.dp}" if self.dp > 1 else ""
        return f"{self.schedule} pp={self.pp} m={self.m}{dp}"


SCENARIOS = [
    Scenario(2, "gpipe"),
    Scenario(2, "1f1b"),
    # fewer microbatches than stages, and exactly one
    Scenario(3, "1f1b", m=2),
    Scenario(2, "1f1b", m=1),
    Scenario(3, "gpipe", m=3),
    Scenario(4, "1f1b", m=6),
    Scenario(2, "1f1b", dp=2),
    Scenario(2, "gpipe", dp=2),
]


def build_full(seed: int = 0) -> Qwen3:
    torch.manual_seed(seed)
    model = Qwen3(**CFG)
    model.init_weights()
    # init leaves norm weights at exactly 1; move them so their grads matter
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    return model


def batch(step: int, micro: int, dp: int) -> torch.Tensor:
    """the global batch of one microbatch: (dp * MICRO, SEQ)."""
    g = torch.Generator().manual_seed(1000 + 10 * step + micro)
    return torch.randint(0, CFG["vocab_size"], (dp * MICRO, SEQ), generator=g)


def mean_ce(hidden: torch.Tensor, weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    labels = torch.full_like(ids, IGNORE)
    labels[:, :-1] = ids[:, 1:]
    logits = hidden @ weight.t()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def ref_name(name: str) -> str:
    """a stage's param name in the full model (the tied weight is listed under the embedding)."""
    return "token_emb.weight" if name == "lm_head.weight" else name


class Run:
    """a model under one scenario's parallelism, on this rank."""

    def __init__(self, mesh: Mesh, sc: Scenario, seed: int = 0, meta: bool = False):
        self.mesh, self.sc = mesh, sc
        cpu = torch.device("cpu")
        if meta:
            with torch.device("meta"):
                self.model = Qwen3(**CFG)
        else:
            self.model = build_full(seed)
        self.pp = PP(mesh, self.model, **self.model.pp_plan(), schedule=sc.schedule)
        if meta:
            materialize(self.model, cpu)
            torch.manual_seed(100 + dist.get_rank())
            self.model.init_weights()
            self.pp.finish_init()
        self.par = DDP(self.model, mesh, dim="dp")

    def compute(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        extra = {k: v for k, v in b.items() if k != "input_ids"}
        hidden = self.model(b["input_ids"], return_final_hidden=True, **extra)
        if not self.pp.is_last:
            return hidden
        return mean_ce(hidden, self.model.lm_head.weight, b["input_ids"]) / self.sc.m

    def step(self, step: int) -> torch.Tensor:
        """one step's forwards and backwards; returns the full-batch loss (a collective)."""
        micro = iter(range(self.sc.m))
        coord = self.mesh.coordinate("dp")

        def next_batch():
            ids = batch(step, next(micro), self.sc.dp)
            return {"input_ids": ids.narrow(0, coord * MICRO, MICRO)}

        def sync_on():
            self.par.requires_sync = True

        self.par.requires_sync = False
        loss = self.pp.step(next_batch, self.compute, self.sc.m, before_last_backward=sync_on)
        # only the last stage has it
        C.all_reduce(loss, self.mesh, "pp", "sum")
        if self.sc.dp > 1:
            C.all_reduce(loss, self.mesh, "dp", "avg")
        return loss

    def sync_and_clip(self, max_norm):
        self.par.sync()
        self.pp.sync()
        return clip_grad_norm(
            self.model.parameters(), self.mesh, max_norm,
            shard_dims_of=self.pp.shard_dims_of,
            counts=self.pp.counts,
        )


def ref_step(ref: Qwen3, step: int, sc: Scenario) -> torch.Tensor:
    total = 0.0
    for micro in range(sc.m):
        ids = batch(step, micro, sc.dp)
        loss = mean_ce(ref(ids, return_final_hidden=True), ref.lm_head.weight, ids) / sc.m
        loss.backward()
        total += float(loss.detach())
    return torch.tensor(total)


class Checks:
    def __init__(self):
        self.errors: list[str] = []

    def close(self, label, got, expected, rtol=1e-4, atol=1e-6):
        if tuple(got.shape) != tuple(expected.shape):
            self.errors.append(f"{label}: shape {tuple(got.shape)} != {tuple(expected.shape)}")
        elif not torch.allclose(got, expected, rtol=rtol, atol=atol):
            self.errors.append(f"{label}: max abs diff {(got - expected).abs().max():.3e}")

    def true(self, label, cond):
        if not cond:
            self.errors.append(label)


def check_stages(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    held = [i for s in range(sc.pp) for i in stage_blocks(CFG["num_layers"], sc.pp, s)]
    assert held == list(range(CFG["num_layers"])), f"blocks lost or duplicated: {held}"
    sizes = [len(stage_blocks(CFG["num_layers"], sc.pp, s)) for s in range(sc.pp)]
    assert max(sizes) - min(sizes) <= 1, f"unbalanced stages {sizes}"

    run = Run(mesh, sc)
    stage = mesh.coordinate("pp")
    mine = [i for i, b in enumerate(run.model.blocks) if not isinstance(b, nn.Identity)]
    checks.true(f"stage {stage} holds blocks {mine}", mine == list(run.pp.block_range))
    names = {name for name, _ in run.model.named_parameters()}
    first, last = stage == 0, stage == sc.pp - 1
    checks.true("embedding off stage 0", ("token_emb.weight" in names) == first)
    checks.true("head off the last stage", ("lm_head.weight" in names) == last)
    checks.true("final norm off the last stage", ("norm.weight" in names) == last)
    full = dict(build_full().named_parameters())
    checks.true("a stage holds a param the full model doesn't", {ref_name(n) for n in names} <= set(full))


def check_one_step(mesh: Mesh, sc: Scenario, checks: Checks, act_ckpt: bool) -> None:
    tag = "act-ckpt " if act_ckpt else ""
    run = Run(mesh, sc)
    run.model.activation_checkpointing = act_ckpt
    ref = build_full()
    ref_loss = ref_step(ref, 0, sc)
    ref_grads = {name: p.grad for name, p in ref.named_parameters()}

    loss = run.step(0)
    run.sync_and_clip(None)
    checks.close(f"{tag}loss", loss, ref_loss, atol=1e-5)
    for name, p in run.model.named_parameters():
        checks.close(f"{tag}grad {name}", p.grad, ref_grads[ref_name(name)], atol=1e-5)


def check_training(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    ref = build_full()
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.1)
    ref_losses, ref_norms = [], []
    for step in range(STEPS):
        ref_losses.append(float(ref_step(ref, step, sc)))
        ref_norms.append(float(torch.nn.utils.clip_grad_norm_(ref.parameters(), MAX_NORM)))
        ref_opt.step()
        ref_opt.zero_grad()

    run = Run(mesh, sc)
    optimizer = torch.optim.AdamW(run.model.parameters(), lr=1e-2, weight_decay=0.1)
    losses, norms = [], []
    for step in range(STEPS):
        losses.append(float(run.step(step)))
        norms.append(float(run.sync_and_clip(MAX_NORM)))
        optimizer.step()
        optimizer.zero_grad()

    assert max(ref_norms) > MAX_NORM, "clipping never engaged; the test would prove less"
    checks.close("losses", torch.tensor(losses), torch.tensor(ref_losses), rtol=1e-3)
    checks.close("grad norms", torch.tensor(norms), torch.tensor(ref_norms), rtol=1e-3)
    trained = dict(ref.named_parameters())
    for name, p in run.model.named_parameters():
        # loose: see tests/tensor_parallel.py
        checks.close(
            f"trained {name}", p.data, trained[ref_name(name)].data,
            rtol=1e-3, atol=1e-3,
        )


def check_meta_init(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    run = Run(mesh, sc, meta=True)
    model = run.model
    assert not any(p.is_meta for p in model.parameters())
    assert not any(b.is_meta for b in model.buffers())
    # both ends must hold the same tied weight: its checksum, with the
    # middle stages abstaining, has equal max and min over the pp group
    stage = mesh.coordinate("pp")
    ends = stage in (0, sc.pp - 1)
    tied = (model.token_emb if stage == 0 else model.lm_head).weight if ends else None
    high = tied.detach().double().sum() if ends else torch.tensor(-torch.inf, dtype=torch.double)
    low = tied.detach().double().sum() if ends else torch.tensor(torch.inf, dtype=torch.double)
    C.all_reduce(high, mesh, "pp", "max")
    C.all_reduce(low, mesh, "pp", "min")
    checks.true("meta: the two ends hold different tied weights", bool(high == low))
    # a model initialized this way must still train: one step runs clean
    loss = run.step(0)
    run.sync_and_clip(None)
    checks.true("meta: loss is not finite", bool(torch.isfinite(loss)))


def check_bubble(mesh: Mesh, sc: Scenario) -> str:
    """
    measured idle fraction of this stage vs the schedule's (p-1)/(m+p-1).
    a wider model so compute dwarfs comm, and warmed up.
    """
    global CFG, SEQ
    CFG = {**CFG, "num_layers": 2 * sc.pp, "emb_dim": 256, "head_dim": 64, "ffn_dim": 1024}
    SEQ = 128
    run = Run(mesh, sc)
    for step in range(2):
        run.step(step)
        run.par.sync()
        run.model.zero_grad()
    run.pp.reset_stats()
    start = time.perf_counter()
    for step in range(2, 6):
        run.step(step)
        run.par.sync()
        run.model.zero_grad()
    # against wall time, not the stage's own waits: the last stage's idle
    # slots fall after its final backward, outside pp.step
    idle = 1 - run.pp.stats["compute"] / (time.perf_counter() - start)
    theory = (sc.pp - 1) / (sc.m + sc.pp - 1)
    return f"stage {mesh.coordinate('pp')}: idle {idle:.3f} (theory {theory:.3f})"


def _worker(rank: int, world_size: int, sc: Scenario, port: int, bubble: bool):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=60)
    )
    mesh = build_mesh({"pp": sc.pp, "dp_shard": sc.dp})
    checks = Checks()
    try:
        if bubble:
            msg = check_bubble(mesh, sc)
        else:
            check_stages(mesh, sc, checks)
            check_one_step(mesh, sc, checks, act_ckpt=False)
            check_one_step(mesh, sc, checks, act_ckpt=True)
            check_training(mesh, sc, checks)
            check_meta_init(mesh, sc, checks)
            msg = "PASS"
            if checks.errors:
                msg = f"{len(checks.errors)} mismatch(es): " + " | ".join(checks.errors[:4])
    except Exception as e:  # noqa: BLE001
        import traceback
        msg = f"{type(e).__name__}: {e} @ {traceback.format_exc().splitlines()[-3].strip()}"
        # printed here too: if a peer is now stuck waiting for this rank, the
        # gather below times out and the verdict is never shown
        print(f"  rank{rank}: {msg}", flush=True)
    verdicts = [None] * world_size
    dist.all_gather_object(verdicts, msg)
    dist.destroy_process_group()
    if bubble:
        if rank == 0:
            print("  " + " | ".join(verdicts), flush=True)
        return
    bad = {r: v for r, v in enumerate(verdicts) if v != "PASS"}
    if bad:
        if rank == 0:
            print("  " + " || ".join(f"rank{r}: {v}" for r, v in bad.items()), flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run only scenarios whose name contains this")
    parser.add_argument("--bubble", action="store_true", help="print the measured bubble instead")
    args = parser.parse_args()
    # an exact name wins over a substring match
    scenarios = [sc for sc in SCENARIOS if sc.name == args.only] or [
        sc for sc in SCENARIOS if args.only is None or args.only in sc.name
    ]
    assert scenarios, f"--only {args.only!r} matched no scenario"
    port = 29500 + os.getpid() % 200
    failed = []
    for sc in scenarios:
        port += 1
        try:
            mp.spawn(_worker, args=(sc.world, sc, port, args.bubble), nprocs=sc.world)
            print(f"[{sc.name}] {'done' if args.bubble else 'PASS'}", flush=True)
        except Exception as e:  # noqa: BLE001
            # a worker that died outside its checks (the verdict line is missing)
            print(f"[{sc.name}] FAIL ({str(e).strip().splitlines()[-1]})", flush=True)
            failed.append(sc.name)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
