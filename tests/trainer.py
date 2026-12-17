"""
the Trainer, end to end, on cpu: the same `torchure.train.train` entrypoint a
gpu run uses, launched as one process per rank over gloo. without cuda the
trainer runs fp32 with no autocast, so runs are comparable across layouts.

run (no gpus, no network):
    uv run tests/trainer.py
    uv run tests/trainer.py --only golden     # scenarios by name

what the engine-level suites (tests/{fsdp2,tensor_parallel,context_parallel,
pipeline_parallel}.py) can't see is the trainer's own wiring: build order,
meta init, which axis grads sync and losses average over, the objective's cp
/ tp hooks, the dataloader keyed by dp coordinate, and checkpoints resharding
from one layout onto another.

the reference is a ddp run on 2 ranks: 8 steps of 2 accumulated microbatches
with clipping, a checkpoint every 2 steps. a layout with the same 2 data
ranks reads the same batches (one with 4, as under fsdp x ep, gets a 4-rank
ddp reference), and:

    resharded   resumes the reference's step-2 checkpoint on its own mesh
                (resharding weights and adam state, restoring the dataloader)
                and must log the reference's losses for steps 3..8
    scratch     the layout also trains from its own (meta, per-shard) init:
                finite losses that go down. its init differs from the
                reference's by design, so the curves are not compared

the golden layout is the roadmap's 3d test through the trainer: fsdp
dp_shard=2 x cp=2 x tp=2 on 8 ranks, with activation checkpointing,
reproducing the 2-rank ddp loss curve.

`doc_mask` layouts are compared against a second reference, ddp with
doc_mask on (the model's own mask): under cp the ring does the masking.

every run also evaluates a held-out file every 4 steps (`eval`): a
resharded layout must report the reference's val losses, and a
reference without eval must log the same training losses as the one with it
(an eval leaves the training stream alone). the same pair is run for the
masked diffusion objective on ddp x cp, whose loss draws noise: its evals
seed the rng and put it back.

a mix of two sources logs each source's loss (`loss/<name>`): weighted by
the mix they must add up to the step's loss, also for masked diffusion, and
a layout with cp, tp or pp resuming the ddp mix run must log the same ones.

pipeline parallel checkpoints hold one set of files per stage. a pp layout
resumes the (stage-less) reference like any other, and two more ways:

    same pp     its own step-4 checkpoint, onto the same stages: steps 5..8
                of its uninterrupted run
    pp -> ddp   that checkpoint onto the reference's mesh, no stages: the
                same steps again
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from torchure.train.sync_wandb import points

STEPS = 8
SAVE = 2
RESUME = 2
VOCAB = 64
STEP_LINE = re.compile(r"^step=(\d+) \|\| loss=([\d.]+)")
SOURCE_LOSS = re.compile(r"loss/(\w+)=([\d.]+)")
EVAL_LINE = re.compile(r"^eval step=(\d+) \|\| val_loss=([\d.]+)")
EVAL_EVERY = 4
# losses are logged to 4 decimals; fp32 on cpu, so layouts differ by rounding
# in the reductions only. a wrong sync or a wrong shard moves the loss by
# far more than this within a step or two at lr 1e-2
TOL = 2e-3


@dataclass(frozen=True)
class Scenario:
    name: str
    mesh: dict = field(hash=False)
    overrides: dict = field(default_factory=dict, hash=False)
    # document masking, in this run and in the reference it is compared with
    doc_mask: bool = False
    # "qwen3", "llama3", "kimi" or "inkling" (the moe models, for expert parallel);
    # the reference too
    model: str = "qwen3"

    @property
    def world(self) -> int:
        world = 1
        for size in self.mesh.values():
            world *= size
        return world


FSDP = {"parallelism": "fsdp", "fsdp": {"param_dtype": "float32"}}
LLAMA = {
    "name": "llama3",
    "config": {
        "num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 32, "ffn_dim": 64,
        "vocab_size": VOCAB,
    },
}
KIMI = {
    "name": "kimi_k31",
    "config": {
        "num_layers": 4, "emb_dim": 32, "num_heads": 4, "head_dim": 8,
        "qk_nope_dim": 8, "qk_rope_dim": 8, "v_head_dim": 8,
        "q_lora_rank": 16, "kv_lora_rank": 8, "vocab_size": VOCAB,
        "latent_dim": 16, "moe_dim": 16, "num_experts": 8,
        "experts_per_token": 2, "num_shared_experts": 1, "shared_dim": 16,
        "dense_dim": 64, "attn_res_block_size": 2, "router_bias_rate": 0.01,
    },
}
# 3 blocks of 2 layers (sliding, full), the middle one looped twice. a tight
# softcap, so a loss path that skipped it would not reproduce the reference
INKLING = {
    "name": "inkling2_mini",
    "config": {
        "num_layers": 6, "emb_dim": 32, "num_heads": 4, "num_kv_heads": 2, "head_dim": 8,
        "vocab_size": VOCAB, "block_size": 2, "loop_start": 2, "loop_end": 4, "num_passes": 2,
        "gate_rank": 4, "sliding_window": 8, "rel_dim": 4, "rel_extent": 16,
        "num_experts": 8, "experts_per_token": 2, "expert_dim": 16,
        "logit_softcap": 1.0, "router_bias_rate": 0.01,
    },
}
SCENARIOS = [
    Scenario("fsdp dp_shard=2", {"dp_shard": 2}, FSDP),
    Scenario("ddp dp=2 x tp=2", {"dp": 2, "tp": 2}),
    Scenario("fsdp dp_shard=2 x tp=2", {"dp_shard": 2, "tp": 2}, FSDP),
    Scenario("ddp dp=2 x cp=2", {"dp": 2, "cp": 2}),
    Scenario("fsdp dp_shard=2 x cp=2", {"dp_shard": 2, "cp": 2}, FSDP),
    Scenario(
        "golden: fsdp dp_shard=2 x cp=2 x tp=2 + activation checkpointing",
        {"dp_shard": 2, "cp": 2, "tp": 2}, {**FSDP, "activation_checkpointing": True},
    ),
    Scenario("ddp dp=2 x cp=2 + doc_mask", {"dp": 2, "cp": 2}, doc_mask=True),
    Scenario(
        "fsdp dp_shard=2 x cp=2 x tp=2 + doc_mask",
        {"dp_shard": 2, "cp": 2, "tp": 2}, FSDP, doc_mask=True,
    ),
    Scenario("pp=2 x ddp dp=2 (1f1b)", {"pp": 2, "dp": 2}),
    Scenario("pp=2 x ddp dp=2 + doc_mask", {"pp": 2, "dp": 2}, doc_mask=True),
    Scenario("pp=2 x ddp dp=2 (gpipe)", {"pp": 2, "dp": 2}, {"pp": {"schedule": "gpipe"}}),
    Scenario("pp=2 x ddp dp=2 x tp=2", {"pp": 2, "dp": 2, "tp": 2}),
    Scenario("pp=2 x ddp dp=2 x tp=2, sp along batch (gpipe)", {"pp": 2, "dp": 2, "tp": 2},
             {"pp": {"schedule": "gpipe"}, "tp": {"sp_dim": "batch"}}),
    Scenario("pp=2 x ddp dp=2 x tp=2, no vocab / sequence parallel", {"pp": 2, "dp": 2, "tp": 2},
             {"tp": {"vocab_parallel": False, "sequence_parallel": False}}),
    Scenario("pp=2 x ddp dp=2 x cp=2", {"pp": 2, "dp": 2, "cp": 2}),
    # the ring is re-run in backward, after later microbatches' forwards
    Scenario("pp=2 x ddp dp=2 x cp=2 + doc_mask + activation checkpointing",
             {"pp": 2, "dp": 2, "cp": 2}, {"activation_checkpointing": True}, doc_mask=True),
    Scenario("pp=2 x fsdp dp_shard=2 (1f1b)", {"pp": 2, "dp_shard": 2}, FSDP),
    Scenario("pp=2 x fsdp dp_shard=2 (gpipe) + activation checkpointing", {"pp": 2, "dp_shard": 2},
             {**FSDP, "pp": {"schedule": "gpipe"}, "activation_checkpointing": True}),
    Scenario("pp=2 x fsdp dp_shard=2, reshard_after_forward off", {"pp": 2, "dp_shard": 2},
             {"parallelism": "fsdp", "fsdp": {"param_dtype": "float32", "reshard_after_forward": False}}),
    Scenario("pp=3 x fsdp dp_shard=2 (a stage with no root params)", {"pp": 3, "dp_shard": 2},
             FSDP),
    Scenario("pp=2 x fsdp dp_shard=2 x tp=2", {"pp": 2, "dp_shard": 2, "tp": 2}, FSDP),
    # no qk-norm, untied head; its own ddp reference
    Scenario("llama3: fsdp dp_shard=2 x tp=2", {"dp_shard": 2, "tp": 2}, FSDP, model="llama3"),
    Scenario("llama3: pp=2 x ddp dp=2 x cp=2 + doc_mask", {"pp": 2, "dp": 2, "cp": 2},
             doc_mask=True, model="llama3"),
    # the moe model: its own ddp reference. ep ranks are data ranks
    Scenario("kimi: ddp ep=2", {"ep": 2}, model="kimi"),
    Scenario("kimi: ddp tp=2 x ep=2", {"tp": 2, "ep": 2}, model="kimi"),
    # 4 data ranks: against a 4-rank ddp reference
    Scenario("kimi: fsdp dp_shard=2 x ep=2", {"dp_shard": 2, "ep": 2}, FSDP, model="kimi"),
    Scenario("kimi: fsdp dp_shard=2 x tp=2 x ep=2", {"dp_shard": 2, "tp": 2, "ep": 2}, FSDP,
             model="kimi"),
    # the looped moe model: its core is one fsdp unit that runs twice, and
    # the fused loss (vocab-parallel under tp) applies its logit softcap
    Scenario("inkling: fsdp dp_shard=2 + activation checkpointing", {"dp_shard": 2},
             {**FSDP, "activation_checkpointing": True}, model="inkling"),
    Scenario("inkling: ddp tp=2 x ep=2", {"tp": 2, "ep": 2}, model="inkling"),
    Scenario("inkling: fsdp dp_shard=2 x ep=2", {"dp_shard": 2, "ep": 2}, FSDP, model="inkling"),
    # 16 ranks
    Scenario("pp=2 x fsdp dp_shard=2 x cp=2 x tp=2 + doc_mask",
             {"pp": 2, "dp_shard": 2, "cp": 2, "tp": 2}, FSDP, doc_mask=True),
    Scenario("pp=2 x ddp dp=2 x cp=2 x tp=2", {"pp": 2, "dp": 2, "cp": 2, "tp": 2}),
]


def write_inputs(tmp: str) -> dict:
    """a jsonl corpus and a word-level tokenizer on disk; returns the base config."""
    rng = random.Random(0)
    words = [f"w{i}" for i in range(VOCAB - 3)]
    tok = Tokenizer(models.WordLevel(
        {w: i for i, w in enumerate(["[UNK]", *words])}, unk_token="[UNK]"
    ))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|endoftext|>", "<|fim_pad|>"])
    assert tok.get_vocab_size() == VOCAB
    tok_path = os.path.join(tmp, "tokenizer.json")
    tok.save(tok_path)

    data, held_out = os.path.join(tmp, "data.jsonl"), os.path.join(tmp, "held_out.jsonl")
    for path, docs in ((data, 3000), (held_out, 300)):
        with open(path, "w") as f:
            for _ in range(docs):
                # a first-order pattern, so there is something to learn
                start = rng.randrange(len(words))
                text = " ".join(
                    words[(start + 3 * i + rng.choice((0, 0, 0, 1))) % len(words)]
                    for i in range(rng.randint(6, 40))
                )
                f.write(json.dumps({"text": text}) + "\n")
    return {
        "run_name": "run",
        "model": {
            "name": "qwen3_dense",
            "config": {
                "num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 32,
                "head_dim": 8, "ffn_dim": 64, "vocab_size": VOCAB,
            },
        },
        "compile": False,
        "log_every": 1,
        "optimizer": {
            "name": "adamw",
            "config": {"lr": 1e-2, "weight_decay": 0.1},
            "max_norm": 0.5,
            "scheduler": {"type": "wsd", "warmup_ratio": 0.1, "decay_ratio": 0.1, "total_steps": STEPS},
        },
        "objective": {"name": "AR", "config": {"ce_chunk_size": 48}},
        "data": {
            "source": data, "tokenizer": tok_path, "eos_token": "<|endoftext|>",
            "pad_token": "<|fim_pad|>", "global_batch_size": 8, "micro_batch_size": 2,
            "seq_len": 32, "fetch_threads": 1,
        },
        "checkpointing": {"save_steps": SAVE, "async_save": False},
        "eval": {"every": EVAL_EVERY, "batches": 3, "source": held_out},
    }


def run(
    tmp: str, name: str, config: dict, world: int, port: int, *, device: str = "cpu",
) -> tuple[dict[int, float], dict[int, float]]:
    """one training job of `world` ranks; ({step: loss}, {step: val loss}) as rank 0 logged them."""
    path = os.path.join(tmp, f"{name}.json")
    with open(path, "w") as f:
        json.dump(config, f)
    env = {
        **os.environ, "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port),
        "WORLD_SIZE": str(world), "LOCAL_RANK": "0", "TOKENIZERS_PARALLELISM": "false",
        # cpu on a gpu box too: this test is about the fp32 cpu path
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "") if device == "cuda" else "",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    cmd = [sys.executable, "-m", "torchure.train.train", "--config", path,
           "--backend", "nccl" if device == "cuda" else "gloo"]
    logs = [os.path.join(tmp, f"{name}.rank{rank}.log") for rank in range(world)]
    procs = [
        subprocess.Popen(
            cmd, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank) if device == "cuda" else "0"},
            text=True,
            stdout=open(logs[rank], "w"), stderr=subprocess.STDOUT,
        )
        for rank in range(world)
    ]
    try:
        codes = [p.wait(timeout=600) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    if codes != [0] * world:
        bad = next(rank for rank, code in enumerate(codes) if code != 0)
        with open(logs[bad]) as f:
            tail = "".join(f.readlines()[-12:])
        raise AssertionError(f"ranks exited with {codes}; rank {bad}'s log ends:\n{tail}")
    losses, evals = {}, {}
    with open(logs[0]) as f:
        for line in f:
            if m := STEP_LINE.match(line):
                losses[int(m.group(1))] = float(m.group(2))
            elif m := EVAL_LINE.match(line):
                evals[int(m.group(1))] = float(m.group(2))
    return losses, evals


def source_losses(tmp: str, name: str) -> dict[int, dict[str, float]]:
    """{step: {source: loss}} as rank 0 of run `name` logged them."""
    out = {}
    with open(os.path.join(tmp, f"{name}.rank0.log")) as f:
        for line in f:
            if m := STEP_LINE.match(line):
                out[int(m.group(1))] = {k: float(v) for k, v in SOURCE_LOSS.findall(line)}
    return out


def check_mix(base: dict, tmp: str, port: int) -> str:
    """per-source losses of a 2-source mix (see the module docstring)."""
    rng = random.Random(1)
    # a second source with another pattern, so the two losses differ
    code = os.path.join(tmp, "code.jsonl")
    with open(code, "w") as f:
        for _ in range(3000):
            start = rng.randrange(VOCAB - 3)
            text = " ".join(f"w{(start + 7 * i) % 8}" for i in range(rng.randint(6, 40)))
            f.write(json.dumps({"text": text}) + "\n")
    mix = os.path.join(tmp, "mix.py")
    with open(mix, "w") as f:
        f.write(
            f"SOURCES = {{'web': {base['data']['source']!r}, 'code': {code!r}}}\n"
            "def weights(step, total_steps):\n    return {'web': 0.75, 'code': 0.25}\n"
        )
    data = {**base["data"], "source": None, "mix": mix}

    def launch(name: str, world: int, port: int, **config) -> tuple[dict, dict]:
        ckpt = config.pop("checkpointing", {"dir": os.path.join(tmp, f"{name}_ckpt")})
        losses, _ = run(tmp, name, {
            **base, "data": data, "eval": {"every": None}, **config,
            "checkpointing": {**base["checkpointing"], **ckpt},
        }, world, port)
        by_source = source_losses(tmp, name)
        for step, loss in losses.items():
            assert sorted(by_source[step]) == ["code", "web"], f"{name} step {step}: {by_source[step]}"
            total = 0.75 * by_source[step]["web"] + 0.25 * by_source[step]["code"]
            # every row has the same number of targets and 6 of 8 rows are web
            assert abs(total - loss) <= 2e-4, (
                f"{name} step {step}: source losses {by_source[step]} don't add up to {loss}"
            )
        return losses, by_source

    _, reference = launch("mix_reference", 2, port, mesh={"dp": 2})
    last = reference[STEPS]
    assert abs(last["web"] - last["code"]) > 0.1, f"the sources' losses don't differ: {last}"
    ref_ckpt = os.path.join(tmp, "mix_reference_ckpt", "run", str(RESUME))
    for i, (name, mesh, extra) in enumerate((
        ("mix_fsdp_cp_tp", {"dp_shard": 2, "cp": 2, "tp": 2}, FSDP),
        ("mix_pp_ddp", {"pp": 2, "dp": 2}, {}),
    )):
        world = 1
        for size in mesh.values():
            world *= size
        root = os.path.join(tmp, f"{name}_ckpt")
        shutil.copytree(ref_ckpt, os.path.join(root, "run", str(RESUME)))
        _, resumed = launch(name, world, port + 1 + i, mesh=mesh, **extra,
                            checkpointing={"dir": root, "resume": RESUME})
        for step in range(RESUME + 1, STEPS + 1):
            for source, loss in reference[step].items():
                assert abs(resumed[step][source] - loss) <= TOL, (
                    f"{name} step {step}: {resumed[step]} vs the ddp run's {reference[step]}"
                )
    launch(
        "mix_diffusion", 4, port + 3, mesh={"dp": 2, "cp": 2},
        model={**base["model"], "config": {**base["model"]["config"], "causal": False}},
        objective={"name": "masked_diffusion", "config": {"mask_token_id": 0, "ce_chunk_size": 48}},
    )
    return f"web {reference[1]['web']:.3f} -> {last['web']:.3f}, code {reference[1]['code']:.3f} -> {last['code']:.3f}"


def with_model(base: dict, model: str) -> dict:
    if model == "qwen3":
        return base
    return {**base, "model": {"kimi": KIMI, "llama3": LLAMA, "inkling": INKLING}[model]}


def data_ranks(mesh: dict) -> int:
    """ranks that read their own data: the dp axes, and ep."""
    return (
        mesh.get("dp", 1) * mesh.get("dp_shard", 1) * mesh.get("dp_replicate", 1)
        * mesh.get("ep", 1)
    )


def worst(a: dict[int, float], b: dict[int, float], steps: range) -> float:
    return max(abs(a[s] - b[s]) for s in steps)


def check(
    sc: Scenario, base: dict, reference: dict[int, float], ref_evals: dict[int, float],
    ref_ckpt: str, tmp: str, port: int,
):
    tag = re.sub(r"\W+", "_", sc.name)
    config = {**with_model(base, sc.model), **sc.overrides, "mesh": sc.mesh, "doc_mask": sc.doc_mask}
    rest = range(RESUME + 1, STEPS + 1)
    eval_steps = [s for s in rest if s % EVAL_EVERY == 0]

    # from this layout's own init
    root = os.path.join(tmp, f"{tag}_ckpt")
    config["checkpointing"] = {**base["checkpointing"], "dir": root}
    scratch, scratch_evals = run(tmp, f"{tag}_scratch", config, sc.world, port)
    assert sorted(scratch_evals) == [4, 8], f"evals at steps {sorted(scratch_evals)}"
    assert scratch_evals[8] < scratch_evals[4], f"val loss didn't go down: {scratch_evals}"
    assert sorted(scratch) == list(range(1, STEPS + 1)), f"logged steps {sorted(scratch)}"
    assert all(loss == loss and loss < 20 for loss in scratch.values()), f"losses {scratch}"
    assert scratch[STEPS] < scratch[1] - 0.05, f"the loss didn't go down: {scratch}"
    detail = f"from scratch {scratch[1]:.3f} -> {scratch[STEPS]:.3f}"

    # the reference's checkpoint, onto this mesh
    resharded_root = os.path.join(tmp, f"{tag}_resharded")
    shutil.copytree(
        os.path.join(ref_ckpt, str(RESUME)), os.path.join(resharded_root, "run", str(RESUME))
    )
    config["checkpointing"] = {**base["checkpointing"], "dir": resharded_root, "resume": RESUME}
    resumed, evals = run(tmp, f"{tag}_resharded", config, sc.world, port + 1)
    assert sorted(resumed) == list(rest), f"the resumed run logged steps {sorted(resumed)}"
    diff = worst(resumed, reference, rest)
    assert diff <= TOL, (
        f"resumed on {sc.mesh}, the reference's loss curve is off by {diff:.4f}: "
        f"{resumed} vs {reference}"
    )
    assert sorted(evals) == eval_steps, f"the resumed run evaluated at {sorted(evals)}"
    eval_diff = worst(evals, ref_evals, eval_steps)
    assert eval_diff <= TOL, (
        f"resumed on {sc.mesh}, the reference's val loss is off by {eval_diff:.4f}: "
        f"{evals} vs {ref_evals}"
    )
    detail += (
        f"; resharded from ddp step {RESUME}: max loss diff {diff:.4f}, "
        f"val loss diff {eval_diff:.4f}"
    )

    if "pp" in sc.mesh:
        # its own step-4 checkpoint: onto the same stages, and onto no stages
        later = range(2 * SAVE + 1, STEPS + 1)
        for step in os.listdir(os.path.join(root, "run")):
            if step.isdigit() and int(step) > 2 * SAVE:
                shutil.rmtree(os.path.join(root, "run", step))
        back_root = os.path.join(tmp, f"{tag}_back")
        shutil.copytree(root, back_root)
        for name, mesh, world, ckpt_root in (
            ("same pp", sc.mesh, sc.world, root), ("pp -> ddp", {"dp": 2}, 2, back_root),
        ):
            again = {
                **config, "mesh": mesh,
                "checkpointing": {**base["checkpointing"], "dir": ckpt_root, "resume": 2 * SAVE},
            }
            if name == "pp -> ddp":
                # the reference's settings, with this scenario's data ranks
                again = {**with_model(base, sc.model), "doc_mask": sc.doc_mask,
                         "mesh": {"dp": data_ranks(sc.mesh)},
                         "checkpointing": again["checkpointing"]}
                world = data_ranks(sc.mesh)
            port += 2
            resumed, _ = run(tmp, f"{tag}_{name.replace(' ', '_').replace('->', 'to')}", again, world, port)
            assert sorted(resumed) == list(later), f"{name}: logged steps {sorted(resumed)}"
            diff = worst(resumed, scratch, later)
            assert diff <= TOL, f"{name} from step {2 * SAVE}, off by {diff:.4f}: {resumed} vs {scratch}"
            detail += f"; {name} from its step {2 * SAVE}: {diff:.4f}"
    return detail


def check_replay(base: dict, tmp: str, port: int) -> None:
    """Resume 1 -> 2 data ranks with a held batch crossing a 17-row epoch."""
    root = Path(tmp) / "replay"
    config = {
        **base, "mesh": {"dp": 1}, "run_name": "original",
        "data": {**base["data"], "replay": {"tokens": 17 * 32, "cache_dir": str(root),
                                            "validation_tokens": 256, "split_seed": 71}},
        "eval": {"every": 4, "tokens": 143, "sources": {
            "other": {"path": base["eval"]["source"], "tokens": 79, "seed": 11},
        }},
        "checkpointing": {**base["checkpointing"], "dir": str(root)},
    }
    reference, _ = run(tmp, "replay_reference", config, 1, port)
    shutil.copytree(root / "original" / str(RESUME), root / "elastic" / str(RESUME))
    resumed, _ = run(tmp, "replay_elastic", {
        **config, "mesh": {"dp": 2}, "run_name": "elastic",
        "checkpointing": {**config["checkpointing"], "resume": RESUME},
    }, 2, port + 1)
    assert sorted(resumed) == list(range(RESUME + 1, STEPS + 1))
    assert worst(resumed, reference, resumed) <= TOL, (resumed, reference)
    def evaluations(name):
        attempt = next((root / name / "attempts").iterdir())
        validation = json.loads((attempt / "manifest.json").read_text())["validation"]
        assert validation["heldout"]["data"]["eval_tokens"] == 143
        assert validation["other"]["data"]["eval_tokens"] == 79
        logs = [json.loads(line) for line in (attempt / "metrics.jsonl").read_text().splitlines()]
        return {log["step"]: log for log in logs if log["event"] == "eval"}

    one, two = evaluations("original"), evaluations("elastic")
    assert one.keys() == two.keys() == {4, 8}
    for step, metrics in two.items():
        for key in ("eval/heldout/loss", "eval/other/loss", "gap/heldout"):
            assert abs(metrics[key] - one[step][key]) <= TOL
        assert abs(metrics["eval/heldout/loss"] - resumed[step] - metrics["gap/heldout"]) <= TOL
    print("[replay] elastic resume matches uninterrupted training", flush=True)


def check_experiments(base: dict, tmp: str, port: int, device: str = "cpu") -> None:
    """Named eval leaves training unchanged; launch records survive resume/forks."""
    root = Path(tmp) / "experiments"
    launch = partial(run, device=device)
    config = {
        **base, "mesh": {"dp": 2},
        "checkpointing": {**base["checkpointing"], "dir": str(root)},
    }
    reference, evals = launch(tmp, "experiment_reference", config, 2, port)
    named = {
        **config, "run_name": "named", "log_every": 3,
        "eval": {"every": EVAL_EVERY, "batches": base["eval"]["batches"],
                 "sources": {"web": base["eval"]["source"], "code": base["eval"]["source"]}},
    }
    losses, named_evals = launch(tmp, "experiment_named", named, 2, port + 1)
    assert worst(named_evals, evals, evals) <= TOL
    attempts = list((root / "named" / "attempts").iterdir())
    assert len(attempts) == 1
    manifest = json.loads((attempts[0] / "manifest.json").read_text())
    assert manifest["config"]["eval"]["sources"] == named["eval"]["sources"]
    assert manifest["tokenizer_sha256"] and manifest["code"]["source_sha256"]
    assert set(manifest["validation"]) == {"web", "code"}
    metrics = [json.loads(line) for line in (attempts[0] / "metrics.jsonl").read_text().splitlines()]
    assert len([m for m in metrics if m["event"] == "train"]) == STEPS
    with (attempts[0] / "metrics.jsonl").open() as f:
        history = list(points(f, follow=False))
    assert [step for step, _ in history] == list(range(1, STEPS + 1))
    assert len(losses) < len(history)  # console windows vs individual optimizer steps
    for step, row in history:
        assert abs(row["train/loss"] - reference[step]) <= TOL
        assert row["train/tokens"] == step * 8 * 32 and row["train/grad_norm"] > 0
        assert ("eval/web/loss" in row) == (step in evals)
    assert metrics[-1]["event"] == "end" and metrics[-1]["wall_seconds"] > 0
    for item in (m for m in metrics if m["event"] == "eval"):
        assert item["eval/web/loss"] == item["eval/code/loss"]
    # Resume an older checkpoint in a fresh directory, as required by immutability.
    resumed_root = root / "resumed"
    resumed_root.mkdir()
    shutil.copytree(root / "named" / str(RESUME), resumed_root / str(RESUME))
    resumed, _ = launch(tmp, "experiment_resumed", {
        **named, "run_name": "resumed", "log_every": 1,
        "checkpointing": {**named["checkpointing"], "resume": RESUME},
    }, 2, port + 2)
    assert sorted(resumed) == list(range(RESUME + 1, STEPS + 1))
    assert worst(resumed, reference, resumed) <= TOL
    parent = json.loads(next((resumed_root / "attempts").glob("*/manifest.json")).read_text())["parent"]
    assert parent["step"] == RESUME and parent["attempt"] == manifest["attempt"]
    # A fork starts at step 0 with a fresh schedule, despite using trained weights.
    fork, _ = launch(tmp, "experiment_fork", {
        **config, "run_name": "fork",
        "init_from": {"checkpoint": str(root / "run"), "step": STEPS},
    }, 2, port + 3)
    assert sorted(fork) == list(range(1, STEPS + 1)) and fork[1] < reference[1]
    fork_record = json.loads(next((root / "fork" / "attempts").glob("*/manifest.json")).read_text())
    assert fork_record["parent"]["kind"] == "weights"
    # A scheduler object must never receive another class's state.
    changed = {
        **config, "run_name": "resumed",
        "checkpointing": {**config["checkpointing"], "resume": RESUME},
        "optimizer": {**config["optimizer"], "scheduler": {
            "type": "cosine", "total_steps": STEPS, "warmup_ratio": 0.1, "min_lr_ratio": 0.1,
        }},
    }
    try:
        launch(tmp, "experiment_bad_scheduler", changed, 2, port + 4)
    except AssertionError as e:
        assert "cannot resume wsd scheduler state into cosine" in str(e), e
    else:
        raise AssertionError("accepted changed scheduler class")
    print("[experiments] named eval, records, exact resume, weight initialization, scheduler guard PASS",
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run only scenarios whose name contains this")
    parser.add_argument("--keep", action="store_true", help="keep the temp dir (logs, checkpoints)")
    parser.add_argument("--experiments-only", action="store_true", help="run experiment lifecycle checks")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--port-base", type=int, default=29700 + os.getpid() % 200,
                        help="first rendezvous port, for concurrent test suites")
    args = parser.parse_args()
    if args.device == "cuda" and not args.experiments_only:
        parser.error("--device cuda currently requires --experiments-only")
    if args.device == "cuda":
        import torch
        if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() < 2:
            parser.error("select two idle GPUs with CUDA_VISIBLE_DEVICES")
    scenarios = [sc for sc in SCENARIOS if args.only is None or args.only in sc.name]
    assert scenarios, f"--only {args.only!r} matched no scenario"

    tmp = tempfile.mkdtemp(prefix="torchure_trainer_")
    port = args.port_base
    failed = []
    try:
        base = write_inputs(tmp)
        if args.device == "cpu":
            check_replay(base, tmp, port)
            port += 2
        check_experiments(base, tmp, port, args.device)
        port += 8
        if args.experiments_only:
            return
        # (losses, val losses, checkpoint dir) of the ddp reference, per
        # (model, doc_mask)
        references = {}
        wanted = {("qwen3", False, 2)} | {
            (sc.model, sc.doc_mask, data_ranks(sc.mesh)) for sc in scenarios
        }
        for model, doc_mask, ranks in sorted(wanted):
            name = f"reference_{model}_dp{ranks}" + ("_doc_mask" if doc_mask else "")
            ref_root = os.path.join(tmp, f"{name}_ckpt")
            ref_config = {
                **with_model(base, model), "mesh": {"dp": ranks}, "doc_mask": doc_mask,
                "checkpointing": {**base["checkpointing"], "dir": ref_root},
            }
            port += 1
            reference, ref_evals = run(tmp, name, ref_config, ranks, port)
            assert sorted(reference) == list(range(1, STEPS + 1)), f"logged steps {sorted(reference)}"
            assert reference[STEPS] < reference[1] - 0.05, f"the reference didn't learn: {reference}"
            assert sorted(ref_evals) == [4, 8], f"the reference evaluated at {sorted(ref_evals)}"
            references[model, doc_mask, ranks] = (reference, ref_evals, os.path.join(ref_root, "run"))
            print(
                f"[reference: {model} ddp dp={ranks}{' + doc_mask' if doc_mask else ''}] "
                f"loss {reference[1]:.3f} -> {reference[STEPS]:.3f}", flush=True,
            )
        if ("qwen3", True, 2) in references:
            a, b = references["qwen3", False, 2][0], references["qwen3", True, 2][0]
            assert worst(a, b, range(1, STEPS + 1)) > 5 * TOL, (
                "doc_mask doesn't change the reference's losses: the corpus has no "
                f"documents inside a row, so the doc_mask layouts would prove nothing ({a} vs {b})"
            )

        # single process, same global batch: not the same batches (the loader
        # splits blocks by dp rank), so only that it trains
        single, _ = run(tmp, "single", {**base, "mesh": {"dp": 1},
                                        "checkpointing": {**base["checkpointing"],
                                                          "dir": os.path.join(tmp, "single_ckpt")}},
                        1, port + 1)
        assert single[STEPS] < single[1] - 0.05, f"single process didn't learn: {single}"
        print(f"[single process] loss {single[1]:.3f} -> {single[STEPS]:.3f}", flush=True)

        # the evals must not move training: same losses with eval off
        port += 2
        plain, none = run(tmp, "no_eval", {
            **base, "mesh": {"dp": 2}, "eval": {"every": None},
            "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, "no_eval_ckpt")},
        }, 2, port)
        reference, ref_evals, _ = references["qwen3", False, 2]
        assert not none, f"eval off, but it logged {none}"
        assert plain == reference, f"eval changed the training losses: {plain} vs {reference}"
        print(f"[eval every {EVAL_EVERY}] val loss {ref_evals[4]:.3f} -> {ref_evals[8]:.3f}; "
              "training losses identical with eval off", flush=True)

        # masked diffusion draws noise for every loss: training must not see
        # the evals' draws, and both evals must use the same noise
        diffusion = {
            **base, "mesh": {"dp": 2, "cp": 2},
            "model": {**base["model"], "config": {**base["model"]["config"], "causal": False}},
            # [UNK] stands in for the mask token
            "objective": {"name": "masked_diffusion", "config": {"mask_token_id": 0, "ce_chunk_size": 48}},
        }
        curves = []
        for name, every in (("diffusion_eval", EVAL_EVERY), ("diffusion_no_eval", None)):
            port += 2
            curves.append(run(tmp, name, {
                **diffusion, "eval": {**base["eval"], "every": every},
                "checkpointing": {**base["checkpointing"], "dir": os.path.join(tmp, f"{name}_ckpt")},
            }, 4, port))
        (with_eval, evals), (without, _) = curves
        assert sorted(evals) == [4, 8] and evals[8] < evals[4], f"diffusion val losses {evals}"
        assert with_eval == without, f"eval moved the diffusion training stream: {with_eval} vs {without}"
        print(f"[masked diffusion, ddp dp=2 x cp=2] val nll bound {evals[4]:.3f} -> {evals[8]:.3f}; "
              "training losses identical with eval off", flush=True)

        port += 2
        detail = check_mix(base, tmp, port)
        port += 4
        print(f"[mix of 2 sources: loss per source] {detail}; adds up to the step's loss "
              "(ddp, masked diffusion x cp), same on fsdp x cp x tp and pp x ddp", flush=True)

        for sc in scenarios:
            port += 8
            try:
                detail = check(sc, base, *references[sc.model, sc.doc_mask, data_ranks(sc.mesh)], tmp, port)
                print(f"[{sc.name}] PASS ({detail})", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[{sc.name}] FAIL: {type(e).__name__}: {e}", flush=True)
                failed.append(sc.name)
    finally:
        if args.keep or failed:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
