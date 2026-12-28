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

a scenario is a mesh (pp x dp x cp x tp), the schedule (gpipe / 1f1b), the
number of microbatches per step, what runs on the dp axes (ddp or fsdp) and
the model. with tp, cp or fsdp on, each stage builds them over the modules
it holds, in the trainer's order (pp -> tp -> cp -> fsdp / ddp), and the
checks compare this rank's slice / shard of every grad and trained weight:

    tp      vocab / sequence parallel options. under sequence parallel the
            activations between stages are sharded along the sequence
    cp      the ring runs inside every stage; grads sync over dp x cp
    fsdp    a stage runs several forwards before their backwards, so the
            pipeline calls fsdp.prepare_backward() before each backward.
            `keep` turns reshard_after_forward off

models: qwen3 (tied embedding / head, shared by the two end stages), olmo3
and llama3 (untied: nothing shared; llama3 also tied), the looped qwen3 (the core is one block that costs
several, so stages are cut by cost) and the vlm (vision tower and projector
on stage 0; later stages get the spliced embeddings from the wire).
`doc` turns document masking on: every stage reads the ids, so each builds
the same mask and per-document positions for its own blocks.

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
from torchure.core.placement import Shard, padded_chunk
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.models.llama3.llama3 import Llama3
from torchure.models.looped.looped import LoopedCore, LoopedQwen3
from torchure.models.olmo3.olmo3 import Olmo3
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.models.vlm.vlm import Qwen3VL
from torchure.parallelism.context_parallel import CP
from torchure.parallelism.data_parallel import DDP
from torchure.parallelism.fsdp2 import FSDP
from torchure.parallelism.pipeline_parallel import PP, stage_blocks
from torchure.parallelism.tensor_parallel import TP

CFG = {
    "num_layers": 5,   # not a multiple of the stage counts: stages are uneven
    "num_heads": 4,
    "num_kv_heads": 2,
    "emb_dim": 32,
    "head_dim": 8,
    "ffn_dim": 64,
    "vocab_size": 64,
}
# blocks [prelude, core, coda, coda] costing [1, 4, 1, 1]
LOOPED_CFG = {
    **{k: v for k, v in CFG.items() if k != "num_layers"},
    "prelude_layers": 1, "core_layers": 2, "num_loops": 2, "coda_layers": 2,
}
# the sliding layers see 4 of the 12 positions; untied head
OLMO_CFG = {**CFG, "sliding_window": 4}
LLAMA_CFG = {k: v for k, v in CFG.items() if k != "head_dim"}
VISION = {
    "image_size": 16, "patch_size": 4, "emb_dim": 24, "num_layers": 2,
    "num_heads": 2, "ffn_dim": 48,
}
IMAGE_TOKEN = CFG["vocab_size"] - 1
VLM_CFG = {**CFG, "image_token_id": IMAGE_TOKEN, "vision": VISION, "pixel_shuffle": 2}
IMAGE_TOKENS = (VISION["image_size"] // VISION["patch_size"] // VLM_CFG["pixel_shuffle"]) ** 2
SEQ = 12
MICRO = 2          # sequences per dp rank per microbatch
STEPS = 3
MAX_NORM = 0.5     # small enough that clipping is active
# the default 1e-8 lets adam blow fp rounding in a near-zero grad up to ~lr, and
# which cpu runs the test then decides whether it passes (notes/CI_ROUNDING.md)
ADAM_EPS = 5e-4
IGNORE = -100
EOS = 0            # ends a document (doc scenarios)


@dataclass(frozen=True)
class Scenario:
    pp: int
    schedule: str = "1f1b"
    m: int = 4
    dp: int = 1
    model: str = "qwen3"
    doc: bool = False
    tp: int = 1
    cp: int = 1
    fsdp: bool = False
    vocab: bool = False
    sp: bool = False
    # fsdp: reshard_after_forward off (units stay gathered from forward to backward)
    keep: bool = False
    # tp: sequence parallel shards the batch dim instead of the sequence, and
    # the comm/compute overlap mode (parallelism/tp_overlap.py)
    batch_sp: bool = False
    overlap: str = "none"
    # cp: "zigzag" | "contiguous"; None = the engine's default
    layout: str | None = None

    @property
    def world(self) -> int:
        return self.pp * self.dp * self.cp * self.tp

    @property
    def name(self) -> str:
        dp = f" x {'fsdp' if self.fsdp else 'ddp'} dp={self.dp}" if self.dp > 1 else ""
        mesh = dp + (f" x cp={self.cp}" if self.cp > 1 else "") + (
            f" x tp={self.tp}" if self.tp > 1 else ""
        )
        opts = "".join(f" + {o}" for o, on in (
            ("vocab", self.vocab), ("sp", self.sp), ("batch sp", self.batch_sp),
            (f"overlap={self.overlap}", self.overlap != "none"),
            (f"{self.layout} cp", self.layout is not None),
            ("keep gathered", self.keep), ("doc mask", self.doc),
        ) if on)
        model = "" if self.model == "qwen3" else f"{self.model} "
        return f"{model}{self.schedule} pp={self.pp} m={self.m}{mesh}{opts}"

    @property
    def plain(self) -> bool:
        """pp over ddp alone."""
        return self.tp == 1 and self.cp == 1 and not self.fsdp

    @property
    def tied(self) -> bool:
        """whether the embedding and the head are one weight."""
        return self.model not in ("olmo3", "llama3")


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
    Scenario(2, "1f1b", model="olmo3"),
    Scenario(3, "gpipe", m=3, model="olmo3"),
    Scenario(2, "1f1b", model="llama3"),
    Scenario(3, "1f1b", m=2, model="llama3 tied"),
    Scenario(2, "1f1b", model="looped"),
    Scenario(3, "1f1b", m=2, model="looped"),
    Scenario(2, "1f1b", doc=True),
    Scenario(3, "gpipe", m=3, doc=True, model="olmo3"),
    Scenario(2, "1f1b", model="vlm"),
    Scenario(2, "gpipe", dp=2, model="vlm"),
    # x tensor parallel
    Scenario(2, "1f1b", tp=2),
    Scenario(2, "1f1b", tp=2, vocab=True, sp=True),
    Scenario(3, "gpipe", m=3, tp=2, vocab=True, sp=True),
    Scenario(2, "1f1b", dp=2, tp=2, sp=True),
    Scenario(2, "1f1b", tp=2, vocab=True, sp=True, model="llama3"),
    Scenario(2, "1f1b", tp=2, vocab=True, model="llama3 tied"),
    # x context parallel
    Scenario(2, "1f1b", cp=2),
    Scenario(3, "gpipe", m=3, cp=2),
    Scenario(2, "1f1b", dp=2, cp=2, doc=True),
    Scenario(2, "1f1b", cp=2, model="olmo3"),
    # x fsdp. 3 shards divide none of the dims: fsdp pads. pp=3 has a middle
    # stage whose root unit holds nothing
    Scenario(2, "1f1b", dp=2, fsdp=True),
    Scenario(2, "gpipe", dp=2, fsdp=True),
    Scenario(2, "1f1b", m=1, dp=2, fsdp=True),
    Scenario(2, "gpipe", dp=3, fsdp=True),
    Scenario(3, "1f1b", m=2, dp=2, fsdp=True),
    Scenario(2, "gpipe", dp=2, fsdp=True, keep=True),
    Scenario(2, "1f1b", dp=2, fsdp=True, keep=True),
    Scenario(2, "1f1b", dp=2, fsdp=True, model="olmo3"),
    # together
    Scenario(2, "1f1b", dp=2, fsdp=True, tp=2, vocab=True, sp=True),
    Scenario(2, "gpipe", dp=2, fsdp=True, cp=2),
    Scenario(2, "1f1b", cp=2, tp=2, vocab=True, sp=True),
    # the options the trainer can turn on under pp that change what crosses
    # the wire or when a collective runs: sp along the batch (the wire is
    # sharded along dim 0), the fused overlap ops (ring p2p on the tp group
    # between the pipeline's own p2p, and under fsdp between its prefetch
    # gathers), a contiguous cp split, kept-gathered units with cp or tp
    Scenario(2, "1f1b", tp=2, vocab=True, sp=True, batch_sp=True),
    Scenario(2, "gpipe", tp=2, sp=True, batch_sp=True, overlap="backward"),
    Scenario(2, "1f1b", tp=2, vocab=True, sp=True, overlap="collective_matmul"),
    Scenario(2, "1f1b", dp=2, fsdp=True, tp=2, vocab=True, sp=True, overlap="collective_matmul"),
    Scenario(2, "1f1b", dp=2, fsdp=True, tp=2, sp=True, batch_sp=True, keep=True),
    Scenario(2, "1f1b", cp=2, layout="contiguous"),
    # (m=3, not 2: with dp=2 and m=2 this data's third training step has a
    # grad norm of 17, where rounding alone moves the norm by 1e-3 relative)
    Scenario(3, "1f1b", m=3, dp=2, fsdp=True, cp=2, keep=True),
    # the whole mesh, 16 ranks
    Scenario(2, "1f1b", dp=2, fsdp=True, cp=2, tp=2, vocab=True, sp=True, doc=True),
]


def new_model(sc: Scenario) -> nn.Module:
    if sc.model == "olmo3":
        return Olmo3(**OLMO_CFG)
    if sc.model == "llama3":
        return Llama3(**LLAMA_CFG)
    if sc.model == "llama3 tied":
        return Llama3(**LLAMA_CFG, tie_embeddings=True)
    if sc.model == "looped":
        return LoopedQwen3(**LOOPED_CFG)
    if sc.model == "vlm":
        return Qwen3VL(**VLM_CFG)
    return Qwen3(**CFG)


def build_full(sc: Scenario, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    model = new_model(sc)
    if sc.doc:
        model.doc_mask_eos = EOS
    model.init_weights()
    # init leaves norm weights at exactly 1; move them so their grads matter
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    return model


def batch(step: int, micro: int, sc: Scenario) -> dict[str, torch.Tensor]:
    """the global batch of one microbatch: ids (dp * MICRO, SEQ), and a vlm's one image per row."""
    g = torch.Generator().manual_seed(1000 + 10 * step + micro)
    rows = sc.dp * MICRO
    if sc.model != "vlm":
        ids = torch.randint(1, CFG["vocab_size"], (rows, SEQ), generator=g)
        ids[torch.rand(ids.shape, generator=g) < 0.2] = EOS
        return {"input_ids": ids}
    ids = torch.randint(0, IMAGE_TOKEN, (rows, SEQ), generator=g)
    ids[:, 1:1 + IMAGE_TOKENS] = IMAGE_TOKEN
    size = VISION["image_size"]
    return {"input_ids": ids, "pixel_values": torch.rand(rows, 3, size, size, generator=g) * 2 - 1}


def shifted(ids: torch.Tensor) -> torch.Tensor:
    labels = torch.full_like(ids, IGNORE)
    labels[:, :-1] = ids[:, 1:]
    return labels


def mean_ce(hidden, weight, labels, vocab_axis=None) -> torch.Tensor:
    """mean cross entropy over the non-ignored (already shifted) labels."""
    if vocab_axis is not None:
        # the fused vocab-parallel loss: no full logits anywhere. a chunk size
        # that doesn't divide the rows, so the last chunk is short
        return fused_linear_cross_entropy(hidden, weight, labels, IGNORE, 7, vocab_axis=vocab_axis)
    logits = hidden @ weight.t()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def ref_name(name: str, sc: Scenario) -> str:
    """a stage's param name in the full model (a tied weight is listed under the embedding)."""
    return "token_emb.weight" if name == "lm_head.weight" and sc.tied else name


class Run:
    """a model under one scenario's parallelism, on this rank."""

    def __init__(self, mesh: Mesh, sc: Scenario, seed: int = 0, meta: bool = False):
        self.mesh, self.sc = mesh, sc
        cpu = torch.device("cpu")
        if meta:
            assert sc.plain, "the meta build is checked for pp over ddp only"
            with torch.device("meta"):
                self.model = new_model(sc)
            if sc.doc:
                self.model.doc_mask_eos = EOS
        else:
            self.model = build_full(sc, seed)
        # the trainer's order: pp keeps this stage's layers, tp cuts features,
        # cp hooks attention, fsdp shards what is left (or ddp replicates it)
        self.pp = PP(
            mesh, self.model, **self.model.pp_plan(), schedule=sc.schedule,
            wire_shape=self.wire_shape,
        )
        if meta:
            materialize(self.model, cpu)
            torch.manual_seed(100 + dist.get_rank())
            self.model.init_weights()
            self.pp.finish_init()
        self.tp = None
        if sc.tp > 1:
            plan = self.model.tp_plan(sc.tp, vocab_parallel=sc.vocab)
            # a stage holds only some of the modules
            plan = {
                role: [m for m in modules if not isinstance(m, nn.Identity)]
                for role, modules in plan.items()
            }
            self.tp = TP(
                mesh, **plan, sequence_parallel=sc.sp, seq_dim=0 if sc.batch_sp else 1,
                overlap=sc.overlap,
            )
        self.cp = None
        if sc.cp > 1:
            self.cp = CP(
                mesh, **self.model.cp_plan(), doc_eos=EOS if sc.doc else None, layout=sc.layout,
            )
            # a cp rank sees part of a row: the ring masks by document instead
            self.model.doc_mask_eos = None
        # cp ranks are data parallel over tokens: grads sync over them too
        self.sync_axis = "dp_cp" if sc.cp > 1 else "dp"
        if sc.fsdp:
            self.par = FSDP(
                self.model, mesh,
                [b for b in self.model.blocks if not isinstance(b, nn.Identity)],
                replicate_dim="dp_replicate_cp" if sc.cp > 1 else None,
                reshard_after_forward=not sc.keep,
            )
        else:
            self.par = DDP(self.model, mesh, dim=self.sync_axis)

    def wire_shape(self, batch_seq: tuple[int, int]) -> tuple[int, int]:
        """(batch, seq) of the residual stream between stages: cp and sequence parallel shard it."""
        batch, seq = batch_seq
        seq //= self.sc.cp
        if self.sc.tp > 1 and self.sc.sp:
            if self.sc.batch_sp:
                batch //= self.sc.tp
            else:
                seq //= self.sc.tp
        return batch, seq

    def compute(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        ids = b["input_ids"]
        extra = {k: v for k, v in b.items() if k != "input_ids"}
        local = ids
        if self.cp is not None:
            self.cp.set_documents(ids)
            local = self.cp.local(ids)
        hidden = self.model(local, return_final_hidden=True, **extra)
        if not self.pp.is_last:
            return hidden
        # what ARObjective does
        if self.tp is not None:
            hidden = self.tp.head_input(hidden)
        labels = shifted(ids)
        if self.cp is not None:
            labels = self.cp.local(labels)
        loss = mean_ce(
            hidden, self.model.lm_head.weight, labels,
            self.tp.vocab_axis if self.tp is not None else None,
        )
        if self.cp is not None:
            loss = loss * self.cp.loss_scale((labels != IGNORE).sum())
        return loss / self.sc.m

    def step(self, step: int) -> torch.Tensor:
        """one step's forwards and backwards; returns the full-batch loss (a collective)."""
        micro = iter(range(self.sc.m))
        coord = self.mesh.coordinate("dp")

        def next_batch():
            full = batch(step, next(micro), self.sc)
            return {k: v.narrow(0, coord * MICRO, MICRO) for k, v in full.items()}

        def sync_on():
            self.par.requires_sync = True

        def before_backward(b):
            # what a forward left behind for its backward, put back: this
            # backward comes after later microbatches' forwards
            if self.sc.fsdp:
                self.par.prepare_backward()
            if self.cp is not None:
                self.cp.set_documents(b["input_ids"])

        self.par.requires_sync = False
        loss = self.pp.step(
            next_batch, self.compute, self.sc.m, before_last_backward=sync_on,
            before_backward=before_backward,
        )
        # only the last stage has it
        C.all_reduce(loss, self.mesh, "pp", "sum")
        if self.mesh.size(self.sync_axis) > 1:
            C.all_reduce(loss, self.mesh, self.sync_axis, "avg")
        return loss

    def shard_dims_of(self, param) -> tuple[str, ...]:
        dims = self.par.shard_dims + self.pp.shard_dims_of(param)
        return dims + (self.tp.shard_dims_of(param) if self.tp is not None else ())

    def sync_and_clip(self, max_norm):
        self.par.sync()
        self.pp.sync()
        if self.tp is not None:
            self.tp.sync()
        return clip_grad_norm(
            self.model.parameters(), self.mesh, max_norm,
            shard_dims_of=self.shard_dims_of,
            counts=self.pp.counts,
        )

    def local(self, ref: torch.Tensor, param) -> torch.Tensor:
        """this rank's piece of a full tensor laid out like `param`: tp's slice, then fsdp's shard."""
        dim = self.tp.shard_dim_of(param) if self.tp is not None else None
        if dim is not None:
            ref = Shard(dim).local_slice(ref, self.mesh.size("tp"), self.mesh.coordinate("tp"))
        if self.par.shard_dim_of(param) is not None:
            length, start, valid = padded_chunk(
                ref.shape[0], self.mesh.size("dp_shard"), self.mesh.coordinate("dp_shard")
            )
            out = ref.new_zeros((length, *ref.shape[1:]))
            out[:valid] = ref[start:start + valid]
            ref = out
        return ref


def ref_step(ref: nn.Module, step: int, sc: Scenario) -> torch.Tensor:
    total = 0.0
    for micro in range(sc.m):
        full = batch(step, micro, sc)
        ids = full.pop("input_ids")
        hidden = ref(ids, return_final_hidden=True, **full)
        loss = mean_ce(hidden, ref.lm_head.weight, shifted(ids)) / sc.m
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


def min_max_cost(costs: list[float], stages: int) -> float:
    """brute force: the cheapest possible most-expensive stage over every contiguous cut."""
    if stages == 1:
        return sum(costs)
    return min(
        max(sum(costs[:cut]), min_max_cost(costs[cut:], stages - 1))
        for cut in range(1, len(costs) - stages + 2)
    )


def check_stages(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    full_model = build_full(sc)
    num_blocks = len(full_model.blocks)
    costs = full_model.pp_plan().get("costs")
    stages = [stage_blocks(num_blocks, sc.pp, s, costs) for s in range(sc.pp)]
    held = [i for blocks in stages for i in blocks]
    assert held == list(range(num_blocks)), f"blocks lost or duplicated: {held}"
    if costs is None:
        sizes = [len(blocks) for blocks in stages]
        assert max(sizes) - min(sizes) <= 1, f"unbalanced stages {sizes}"
    else:
        # by cost: no other contiguous cut has a cheaper most-expensive stage
        worst = max(sum(costs[i] for i in blocks) for blocks in stages)
        assert worst == min_max_cost(costs, sc.pp), f"stages {stages} of costs {costs}"

    run = Run(mesh, sc)
    stage = mesh.coordinate("pp")
    mine = [i for i, b in enumerate(run.model.blocks) if not isinstance(b, nn.Identity)]
    checks.true(f"stage {stage} holds blocks {mine}", mine == list(run.pp.block_range))
    names = {name for name, _ in run.model.named_parameters()}
    first, last = stage == 0, stage == sc.pp - 1
    checks.true("embedding off stage 0", ("token_emb.weight" in names) == first)
    checks.true("head off the last stage", ("lm_head.weight" in names) == last)
    checks.true("final norm off the last stage", ("norm.weight" in names) == last)
    full = dict(full_model.named_parameters())
    checks.true(
        "a stage holds a param the full model doesn't", {ref_name(n, sc) for n in names} <= set(full)
    )
    if sc.model == "vlm":
        vision = any(n.startswith(("vision.", "projector.")) for n in names)
        checks.true("vision tower / projector off stage 0", vision == first)
    if sc.model == "looped":
        core = any(isinstance(b, LoopedCore) for b in run.model.blocks)
        checks.true("looped core on two stages or none", core == (1 in run.pp.block_range))


def check_one_step(mesh: Mesh, sc: Scenario, checks: Checks, act_ckpt: bool) -> None:
    tag = "act-ckpt " if act_ckpt else ""
    run = Run(mesh, sc)
    run.model.activation_checkpointing = act_ckpt
    ref = build_full(sc)
    ref_loss = ref_step(ref, 0, sc)
    ref_grads = {name: p.grad for name, p in ref.named_parameters()}

    loss = run.step(0)
    run.sync_and_clip(None)
    checks.close(f"{tag}loss", loss, ref_loss, atol=1e-5)
    for name, p in run.model.named_parameters():
        checks.close(
            f"{tag}grad {name}", p.grad, run.local(ref_grads[ref_name(name, sc)], p), atol=1e-5
        )


def check_training(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    ref = build_full(sc)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.1, eps=ADAM_EPS)
    ref_losses, ref_norms = [], []
    for step in range(STEPS):
        ref_losses.append(float(ref_step(ref, step, sc)))
        ref_norms.append(float(torch.nn.utils.clip_grad_norm_(ref.parameters(), MAX_NORM)))
        ref_opt.step()
        ref_opt.zero_grad()

    run = Run(mesh, sc)
    optimizer = torch.optim.AdamW(run.model.parameters(), lr=1e-2, weight_decay=0.1, eps=ADAM_EPS)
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
            f"trained {name}", p.data, run.local(trained[ref_name(name, sc)].data, p),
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
    ends = sc.tied and stage in (0, sc.pp - 1)
    tied = (model.token_emb if stage == 0 else model.lm_head).weight if ends else None
    high = tied.detach().double().sum() if ends else torch.tensor(-torch.inf, dtype=torch.double)
    low = tied.detach().double().sum() if ends else torch.tensor(torch.inf, dtype=torch.double)
    C.all_reduce(high, mesh, "pp", "max")
    C.all_reduce(low, mesh, "pp", "min")
    if sc.tied:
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
        "gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    # the trainer's mesh, with its derived dp / dp_cp / dp_replicate_cp axes
    mesh = build_mesh({"pp": sc.pp, "dp_shard": sc.dp, "cp": sc.cp, "tp": sc.tp})
    checks = Checks()
    try:
        if bubble:
            msg = check_bubble(mesh, sc)
        else:
            check_stages(mesh, sc, checks)
            check_one_step(mesh, sc, checks, act_ckpt=False)
            check_one_step(mesh, sc, checks, act_ckpt=True)
            check_training(mesh, sc, checks)
            if sc.plain:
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
