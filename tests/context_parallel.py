"""
equivalence tests for torchure/parallelism/context_parallel.py.

run (gloo/cpu, no gpus needed):
    uv run tests/context_parallel.py
    uv run tests/context_parallel.py --only "ddp dp=1 x cp=2"   # scenarios by name

the invariant: context parallel changes where the math runs, never the math.
a cp run must match one process holding the full model on full sequences --
same hidden states at this rank's tokens, same loss, and the same grads and
trained weights (this rank's slice of them under fsdp / tp). every rank
rebuilds the single-process reference locally (same seed, same deterministic
batch), so nothing is gathered for the comparison.

a scenario is a mesh (dp x cp x tp), what runs on the dp axes (ddp or fsdp;
both sync grads over dp x cp), causal or bidirectional attention, tp's
vocab / sequence parallel options, and the model: qwen3, the looped qwen3
(the ring runs once per loop of the shared core), olmo3 (sliding-window
layers, where the ring applies the window on global positions; untied head)
or llama3 (no qk-norm, untied head).
`doc` turns document masking on: the reference uses the model's own doc mask
(models/layers.py), the cp run the ring's, with documents found on the full
row.

checks, per scenario:
    hidden        the final hidden state at this rank's tokens, with grad and
                  under no_grad (the ring runs without a backward)
    loss, grads   one backward of the fused loss; the dp x cp average of the
                  ranks' scaled losses is the full-batch mean
    act ckpt      the same with activation checkpointing on, where the ring
                  runs again inside backward
    training      3 adamw steps of 2 accumulated microbatches with clipping:
                  per-step loss, clipped global norm and trained weights

the last scenario is the roadmap's golden 3d test: fsdp dp_shard=2 x cp=2 x
tp=2 on 8 ranks reproducing the single-process loss curve.
"""

import argparse
import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchure.core import collective as C
from torchure.core.grad_helper import clip_grad_norm
from torchure.core.mesh import Mesh, build_mesh
from torchure.core.placement import Shard, padded_chunk
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.models.llama3.llama3 import Llama3
from torchure.models.looped.looped import LoopedQwen3
from torchure.models.olmo3.olmo3 import Olmo3
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.parallelism.context_parallel import CP, seq_index
from torchure.parallelism.data_parallel import DDP
from torchure.parallelism.fsdp2 import FSDP
from torchure.parallelism.tensor_parallel import TP

CFG = {
    "num_layers": 2,
    "num_heads": 8,
    "num_kv_heads": 4,
    "emb_dim": 32,
    "head_dim": 8,
    "ffn_dim": 64,
    "vocab_size": 64,
}
# the core's 1 layer runs twice
LOOPED_CFG = {
    **{k: v for k, v in CFG.items() if k != "num_layers"},
    "prelude_layers": 1, "core_layers": 1, "num_loops": 2, "coda_layers": 1,
}
# layers 1-3 slide over 4 positions (a rank's zigzag chunk holds 4, so the
# window reaches into other ranks' chunks), layer 4 attends to everything
OLMO_CFG = {**CFG, "num_layers": 4, "sliding_window": 4}
# no qk-norm (nothing shared under tp), untied head
LLAMA_CFG = {k: v for k, v in CFG.items() if k != "head_dim"}
SEQ = 16
MICRO = 2          # sequences per dp rank per microbatch
ACCUM = 2
STEPS = 3
MAX_NORM = 0.5     # small enough that clipping is active
# the default 1e-8 lets adam blow fp rounding in a near-zero grad up to ~lr, and
# which cpu runs the test then decides whether it passes (notes/CI_ROUNDING.md)
ADAM_EPS = 5e-4
IGNORE = -100
# ends a document (doc scenarios). every batch has some, at random places, so
# documents straddle the chunks different ranks hold
EOS = 0


@dataclass(frozen=True)
class Scenario:
    dp: int
    cp: int
    tp: int = 1
    fsdp: bool = False
    causal: bool = True
    vocab: bool = False
    sp: bool = False
    model: str = "qwen3"
    doc: bool = False

    @property
    def world(self) -> int:
        return self.dp * self.cp * self.tp

    @property
    def name(self) -> str:
        opts = [o for o, on in (
            ("bidirectional", not self.causal), ("vocab", self.vocab), ("sp", self.sp),
            ("doc mask", self.doc),
        ) if on]
        mesh = f"dp={self.dp} x cp={self.cp}" + (f" x tp={self.tp}" if self.tp > 1 else "")
        model = "" if self.model == "qwen3" else f"{self.model} "
        return (
            f"{model}{'fsdp' if self.fsdp else 'ddp'} {mesh}"
            + (f" + {' + '.join(opts)}" if opts else "")
        )


SCENARIOS = [
    Scenario(1, 2),
    Scenario(1, 4),
    Scenario(1, 2, causal=False),
    Scenario(2, 2),
    Scenario(2, 2, fsdp=True),
    # 3 shards divide none of the dims: fsdp pads
    Scenario(3, 2, fsdp=True),
    Scenario(1, 2, tp=2, vocab=True, sp=True),
    Scenario(1, 2, tp=2),
    Scenario(1, 2, model="looped"),
    Scenario(1, 2, model="olmo3"),
    Scenario(1, 4, model="olmo3"),
    Scenario(2, 2, fsdp=True, model="olmo3"),
    Scenario(1, 2, tp=2, vocab=True, sp=True, model="olmo3"),
    Scenario(1, 2, model="llama3"),
    Scenario(2, 2, tp=2, fsdp=True, vocab=True, sp=True, doc=True, model="llama3"),
    Scenario(1, 2, doc=True),
    Scenario(1, 4, doc=True),
    Scenario(2, 2, fsdp=True, doc=True),
    Scenario(1, 2, tp=2, vocab=True, sp=True, doc=True),
    # documents x sliding windows
    Scenario(1, 2, doc=True, model="olmo3"),
    # the golden 3d test
    Scenario(2, 2, tp=2, fsdp=True, vocab=True, sp=True),
]


def build_full(sc: Scenario, seed: int = 0) -> Qwen3 | Olmo3:
    torch.manual_seed(seed)
    if sc.model == "olmo3":
        assert sc.causal, "olmo3 is causal only"
        model = Olmo3(**OLMO_CFG)
    elif sc.model == "llama3":
        assert sc.causal, "llama3 is causal only"
        model = Llama3(**LLAMA_CFG)
    elif sc.model == "looped":
        model = LoopedQwen3(**LOOPED_CFG, causal=sc.causal)
    else:
        model = Qwen3(**CFG, causal=sc.causal)
    model.init_weights()
    # init leaves norm weights at exactly 1; move them so their grads matter
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 1:
                p.add_(torch.randn_like(p) * 0.1)
    return model


def build_ref(sc: Scenario, seed: int = 0) -> Qwen3 | Olmo3:
    """the single-process reference: the full model, with its own doc mask."""
    model = build_full(sc, seed)
    if sc.doc:
        model.doc_mask_eos = EOS
    return model


class Run:
    """a model under one scenario's parallelism, on this rank."""

    def __init__(self, mesh: Mesh, sc: Scenario, seed: int = 0):
        self.mesh, self.sc = mesh, sc
        self.model = build_full(sc, seed)
        self.tp = None
        if sc.tp > 1:
            self.tp = TP(
                mesh, **self.model.tp_plan(sc.tp, vocab_parallel=sc.vocab),
                sequence_parallel=sc.sp,
            )
        self.cp = CP(mesh, **self.model.cp_plan(), doc_eos=EOS if sc.doc else None)
        if sc.fsdp:
            self.par = FSDP(
                self.model, mesh, self.model.blocks, replicate_dim="dp_replicate_cp"
            )
        else:
            self.par = DDP(self.model, mesh, dim="dp_cp")

    def hidden(self, rows: torch.Tensor) -> torch.Tensor:
        """final hidden state at this rank's tokens of `rows` (full sequences)."""
        self.cp.set_documents(rows)
        hidden = self.model(self.cp.local(rows), return_final_hidden=True)
        return self.tp.head_input(hidden) if self.tp is not None else hidden

    def loss(self, rows: torch.Tensor) -> torch.Tensor:
        """what ARObjective does under cp: this rank's share of the mean loss."""
        labels = self.cp.local(shifted(rows))
        loss = mean_ce(
            self.hidden(rows), self.model.lm_head.weight, labels,
            self.tp.vocab_axis if self.tp is not None else None,
        )
        return loss * self.cp.loss_scale((labels != IGNORE).sum())

    def shard_dims_of(self, param) -> tuple[str, ...]:
        return self.par.shard_dims + (self.tp.shard_dims_of(param) if self.tp else ())

    def sync_and_clip(self, max_norm):
        self.par.sync()
        if self.tp is not None:
            self.tp.sync()
        return clip_grad_norm(
            self.model.parameters(), self.mesh, max_norm, shard_dims_of=self.shard_dims_of
        )

    def local(self, ref: torch.Tensor, param) -> torch.Tensor:
        """this rank's piece of a full tensor laid out like `param`."""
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

    def mean_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """collective: the full-batch loss from every rank's scaled share."""
        return C.all_reduce(loss.detach().clone(), self.mesh, "dp_cp", "avg")


def batch(step: int, micro: int, dp: int) -> torch.Tensor:
    """the global batch of one microbatch: (dp * MICRO, SEQ)."""
    g = torch.Generator().manual_seed(1000 + 10 * step + micro)
    ids = torch.randint(1, CFG["vocab_size"], (dp * MICRO, SEQ), generator=g)
    ids[torch.rand(ids.shape, generator=g) < 0.2] = EOS
    return ids


def my_rows(ids: torch.Tensor, mesh: Mesh) -> torch.Tensor:
    return ids.narrow(0, mesh.coordinate("dp") * MICRO, MICRO)


def shifted(ids: torch.Tensor) -> torch.Tensor:
    labels = torch.full_like(ids, IGNORE)
    labels[:, :-1] = ids[:, 1:]
    return labels


def mean_ce(hidden, weight, labels, vocab_axis=None) -> torch.Tensor:
    """mean cross entropy over the non-ignored labels, from the final hidden state."""
    if vocab_axis is not None:
        # the fused vocab-parallel loss: no full logits anywhere. a chunk size
        # that doesn't divide the rows, so the last chunk is short
        return fused_linear_cross_entropy(hidden, weight, labels, IGNORE, 7, vocab_axis=vocab_axis)
    # (the unsharded fused loss is cuda-only)
    logits = hidden @ weight.t()
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def ref_loss(ref: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    return mean_ce(ref(ids, return_final_hidden=True), ref.lm_head.weight, shifted(ids))


class Checks:
    def __init__(self):
        self.errors: list[str] = []

    def close(self, label, got, expected, rtol=1e-4, atol=1e-6):
        if tuple(got.shape) != tuple(expected.shape):
            self.errors.append(f"{label}: shape {tuple(got.shape)} != {tuple(expected.shape)}")
        elif not torch.allclose(got, expected, rtol=rtol, atol=atol):
            self.errors.append(f"{label}: max abs diff {(got - expected).abs().max():.3e}")


def check_layout(sc: Scenario) -> None:
    for layout in ("zigzag", "contiguous"):
        held = torch.cat([seq_index(SEQ, sc.cp, c, layout) for c in range(sc.cp)])
        assert sorted(held.tolist()) == list(range(SEQ)), f"{layout}: tokens lost or duplicated"
    if sc.cp > 1:
        # zigzag's point: under a causal mask every rank attends to the same
        # number of (query, key) pairs, up to the diagonal
        work = [int(seq_index(SEQ, sc.cp, c, "zigzag").sum()) for c in range(sc.cp)]
        assert len(set(work)) == 1, f"zigzag is unbalanced: {work}"


def check_one_step(mesh: Mesh, sc: Scenario, checks: Checks, act_ckpt: bool) -> None:
    tag = "act-ckpt " if act_ckpt else ""
    run = Run(mesh, sc)
    run.model.activation_checkpointing = act_ckpt
    assert run.cp.layout == ("zigzag" if sc.causal else "contiguous")
    ref = build_ref(sc)

    ids = batch(0, 0, sc.dp)
    rows = my_rows(ids, mesh)
    index = run.cp.index(SEQ // sc.cp, ids.device)
    ref_hidden = ref(ids, return_final_hidden=True)
    expected = my_rows(ref_hidden.detach(), mesh)[:, index]
    full_loss = ref_loss(ref, ids)
    full_loss.backward()

    # one forward per backward: fsdp records unit order on the first one
    loss = run.loss(rows)
    loss.backward()
    run.sync_and_clip(None)
    checks.close(f"{tag}loss", run.mean_loss(loss), full_loss.detach(), atol=1e-5)
    for (name, p), (_, p_ref) in zip(
        run.model.named_parameters(), ref.named_parameters(), strict=True
    ):
        checks.close(f"{tag}grad {name}", p.grad, run.local(p_ref.grad, p), atol=1e-5)
    run.model.zero_grad()

    with torch.no_grad():
        checks.close(f"{tag}no_grad hidden", run.hidden(rows), expected, atol=1e-5)
    if not sc.fsdp:
        checks.close(f"{tag}hidden", run.hidden(rows).detach(), expected, atol=1e-5)


def train(
    model, optimizer, sc: Scenario, run: Run | None, peak: dict[str, torch.Tensor] | None = None
) -> tuple[list[float], list[float]]:
    """
    STEPS optimizer steps of ACCUM microbatches; (losses, pre-clip grad norms).
    `peak` collects each param's largest |grad| over the steps, elementwise.
    """
    losses, norms = [], []
    for step in range(STEPS):
        total = 0.0
        for micro in range(ACCUM):
            ids = batch(step, micro, sc.dp)
            if run is None:
                loss = ref_loss(model, ids) / ACCUM
            else:
                run.par.requires_sync = micro == ACCUM - 1
                loss = run.loss(my_rows(ids, run.mesh)) / ACCUM
            loss.backward()
            total += float(loss.detach() if run is None else run.mean_loss(loss))
        if run is None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
        else:
            norm = run.sync_and_clip(MAX_NORM)
        losses.append(total)
        norms.append(float(norm))
        if peak is not None:
            for name, p in model.named_parameters():
                peak[name] = torch.maximum(peak.get(name, torch.zeros_like(p)), p.grad.abs())
        optimizer.step()
        optimizer.zero_grad()
    return losses, norms


def check_training(mesh: Mesh, sc: Scenario, checks: Checks) -> None:
    ref = build_ref(sc)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.1, eps=ADAM_EPS)
    peak: dict[str, torch.Tensor] = {}
    ref_losses, ref_norms = train(ref, ref_opt, sc, None, peak)

    run = Run(mesh, sc)
    # built after sharding, so adam's moments are allocated sharded
    optimizer = torch.optim.AdamW(run.model.parameters(), lr=1e-2, weight_decay=0.1, eps=ADAM_EPS)
    losses, norms = train(run.model, optimizer, sc, run)

    assert max(ref_norms) > MAX_NORM, "clipping never engaged; the test would prove less"
    # the loss curve; later steps inherit adam's amplified fp noise
    checks.close("losses", torch.tensor(losses), torch.tensor(ref_losses), rtol=1e-3)
    checks.close("grad norms", torch.tensor(norms), torch.tensor(ref_norms), rtol=1e-3)
    for (name, p), (_, p_ref) in zip(
        run.model.named_parameters(), ref.named_parameters(), strict=True
    ):
        # loose: adam divides by sqrt(v), so fp noise in a near-zero grad
        # moves a weight by a visible fraction of lr. a wrong grad moves it by
        # ~lr per step (1e-2), and the grads themselves are checked tightly above.
        # an element whose grad never rose above noise is left out: its first
        # adam update is lr * sign(grad), and there fp noise picks the sign
        # (seen on an untied embedding row first touched in the last step)
        live = run.local(peak[name], p) > 1e-4
        zero = torch.zeros_like(p.data)
        checks.close(
            f"trained {name}", torch.where(live, p.data, zero),
            torch.where(live, run.local(p_ref.data, p), zero), rtol=1e-3, atol=1e-3,
        )


def _worker(rank: int, world_size: int, sc: Scenario, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    # the trainer's mesh, with its derived dp / dp_cp / dp_replicate_cp axes
    mesh = build_mesh({"dp_shard": sc.dp, "cp": sc.cp, "tp": sc.tp})
    checks = Checks()
    try:
        check_layout(sc)
        check_one_step(mesh, sc, checks, act_ckpt=False)
        check_one_step(mesh, sc, checks, act_ckpt=True)
        check_training(mesh, sc, checks)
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
    bad = {r: v for r, v in enumerate(verdicts) if v != "PASS"}
    if bad:
        if rank == 0:
            print("  " + " || ".join(f"rank{r}: {v}" for r, v in bad.items()), flush=True)
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run only scenarios whose name contains this")
    only = parser.parse_args().only
    # an exact name wins over a substring match
    scenarios = [sc for sc in SCENARIOS if sc.name == only] or [
        sc for sc in SCENARIOS if only is None or only in sc.name
    ]
    assert scenarios, f"--only {only!r} matched no scenario"
    port = 29300 + os.getpid() % 200
    failed = []
    for sc in scenarios:
        port += 1
        try:
            mp.spawn(_worker, args=(sc.world, sc, port), nprocs=sc.world)
            print(f"[{sc.name}] PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            # a worker that died outside its checks (the verdict line is missing)
            print(f"[{sc.name}] FAIL ({str(e).strip().splitlines()[-1]})", flush=True)
            failed.append(sc.name)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
