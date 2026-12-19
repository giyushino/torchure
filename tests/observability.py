"""
the trainer's observability, end to end on cpu (D8 / E6 of the 2027 roadmap):

run (no gpus, no network; about 2 minutes):
    uv run tests/observability.py
    uv run tests/observability.py --only nan      # cases by name

    flops       FLOPs/token by the README's formula: its own numbers (574,029,824
                params, 28 layers, 16 x 128 heads, seq 4096 -> 4.854 GFLOP/token,
                242.8k tok/s on 4 x 835 TFLOP/s -> 35.3% MFU); a looped model counts
                applications; nothing for doc-masked / bidirectional / windowed /
                moe / vlm / dit models
    phases      PhaseTimer: laps add up to wall time
    dry-run     `--dry-run` under torchrun (2 ranks ddp, with an eval source) and
                launched by hand (fsdp dp_shard=2 x tp=2; pp=2 x dp=2): exit 0,
                the report's counts, per-rank memory that follows the sharding,
                and no checkpoint directory. a bad data path fails it
    metrics     a 2-rank run logs per-phase time that adds up to the step time,
                every rank's loader wait, and MFU = the formula applied to the
                logged tok/s (`perf.peak_tflops`); no spike is flagged
    nan         a nan loss injected on rank 1 at step 7 (2 ranks, save every 2,
                log every 5): both ranks exit 3 at step 8's stop check, the
                message names step 7 and rank 1, checkpoints 2, 4, 6 exist and 8
                does not, and a resume from 6 trains on with finite losses. the
                `--steps` benchmark loop stops too
    spike       a 3x loss for five steps: a warning and `train/loss_spike`, the
                run finishes with exit 0
    tp-drift    tp=2: `tp/replica_drift` is logged as 0.0 at every save; a
                replicated param nudged on one rank shows up as a nonzero metric
                and a warning at the next save, and is 0.0 again after the resync

the injections come from tests/fixtures/hooked_train.py, which wraps the real
entrypoint; the trainer has no test hooks of its own.
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

HOOKED = str(Path(__file__).parent / "fixtures" / "hooked_train.py")
STEP_LINE = re.compile(r"^step=(\d+) \|\| loss=([\d.]+)")
NONFINITE_EXIT = 3


def write_inputs(tmp: str) -> dict:
    """a jsonl corpus, a held-out file and a word-level tokenizer; returns the base config."""
    rng = random.Random(0)
    # 21 words + [UNK] + 2 specials: a vocab of 24, which tp=2 can split
    words = "the of and to in a is that it was for on are as with his they at be this by".split()
    tok = Tokenizer(models.WordLevel(
        {w: i for i, w in enumerate(["[UNK]", *words])}, unk_token="[UNK]"
    ))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|endoftext|>", "<|fim_pad|>"])
    tokenizer = os.path.join(tmp, "tokenizer.json")
    tok.save(tokenizer)
    data, held_out = os.path.join(tmp, "data.jsonl"), os.path.join(tmp, "held_out.jsonl")
    for path, docs in ((data, 4000), (held_out, 300)):
        with open(path, "w") as f:
            for _ in range(docs):
                text = " ".join(rng.choice(words) for _ in range(rng.randint(40, 200)))
                f.write(json.dumps({"text": text}) + "\n")
    return {
        "run_name": "run",
        "model": {
            "name": "qwen3_dense",
            "config": {
                "num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
                "head_dim": 16, "vocab_size": tok.get_vocab_size(),
            },
        },
        "mesh": {"dp": 2},
        "compile": False,
        "log_every": 5,
        "optimizer": {
            "name": "adamw",
            "config": {"lr": 1e-3},
            "max_norm": 1.0,
            "scheduler": {"type": "wsd", "warmup_ratio": 0.1, "decay_ratio": 0.1, "total_steps": 20},
        },
        "objective": {"name": "AR", "config": {}},
        "data": {
            "source": data, "tokenizer": tokenizer, "eos_token": "<|endoftext|>",
            "pad_token": "<|fim_pad|>", "global_batch_size": 8, "micro_batch_size": 2,
            "seq_len": 64, "fetch_threads": 1,
        },
        "checkpointing": {"save_steps": 10, "async_save": False},
        "eval": {"every": None, "batches": 2, "source": held_out},
    }


class Runner:
    def __init__(self, tmp: str, port: int):
        self.tmp = tmp
        self.port = port

    def run(self, name: str, config: dict, *, hooks: dict | None = None, args: tuple = (),
            torchrun: bool = False) -> tuple[list[int], list[str]]:
        """
        one job of the config's mesh; (exit code per rank, output per rank).
        `torchrun`: under torch.distributed.run, one code and one output.
        """
        config = {**config, "run_name": name, "checkpointing": {
            "dir": os.path.join(self.tmp, "ckpt"), **config["checkpointing"],
        }}
        world = math.prod(config["mesh"].values())
        path = os.path.join(self.tmp, f"{name}.json")
        with open(path, "w") as f:
            json.dump(config, f)
        self.port += 1
        env = {
            **os.environ, "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1",
            "TORCHURE_TEST_HOOKS": json.dumps(hooks or {}),
        }
        tail = [HOOKED, "--config", path, *args]
        if torchrun:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", str(world),
                   "--master-port", str(self.port), *tail]
            done = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=300)
            return [done.returncode], [done.stdout]
        env |= {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(self.port),
                "WORLD_SIZE": str(world), "LOCAL_RANK": "0"}
        logs = [os.path.join(self.tmp, f"{name}.rank{rank}.log") for rank in range(world)]
        procs = [
            subprocess.Popen(
                [sys.executable, *tail, "--backend", "gloo"], env={**env, "RANK": str(rank)},
                stdout=open(logs[rank], "w"), stderr=subprocess.STDOUT,
            )
            for rank in range(world)
        ]
        try:
            codes = [p.wait(timeout=300) for p in procs]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
        return codes, [Path(log).read_text() for log in logs]

    def ok(self, name: str, config: dict, **kwargs) -> list[str]:
        codes, outputs = self.run(name, config, **kwargs)
        assert not any(codes), f"{name}: ranks exited with {codes}:\n" + "\n".join(
            "\n".join(out.splitlines()[-12:]) for out in outputs
        )
        return outputs

    def metrics(self, name: str) -> list[dict]:
        """the events of run `name`'s newest attempt."""
        attempts = sorted((Path(self.tmp) / "ckpt" / name / "attempts").iterdir(),
                          key=lambda p: p.stat().st_mtime)
        return [json.loads(line) for line in (attempts[-1] / "metrics.jsonl").read_text().splitlines()]

    def checkpoints(self, name: str) -> list[int]:
        root = Path(self.tmp) / "ckpt" / name
        return sorted(int(p.name) for p in root.iterdir() if p.name.isdigit())


def steps_of(output: str) -> dict[int, float]:
    return {int(m.group(1)): float(m.group(2))
            for line in output.splitlines() if (m := STEP_LINE.match(line))}


def check_flops(base: dict, runner: Runner) -> str:
    from torchure.profiling.flops import count_params, flops_per_token, meta_model, mfu

    def config(name: str, model: dict, **top) -> dict:
        return {"model": {"name": name, "config": model}, "objective": {"name": "AR"},
                "doc_mask": False, "data": {"seq_len": 4096}, **top}

    qwen = {"num_layers": 28, "num_heads": 16, "num_kv_heads": 8, "emb_dim": 1024,
            "head_dim": 128, "vocab_size": 151_936, "ffn_dim": 2816}
    readme = config("qwen3_dense", qwen)
    whole = meta_model(readme)
    assert count_params(whole) == 574_029_824, count_params(whole)
    flops, _ = flops_per_token(readme, whole)
    assert flops == 6 * 574_029_824 + 6 * 28 * 16 * 128 * 4097 and f"{flops / 1e9:.3f}" == "4.854"
    # the README's torchtitan table: 242.8k tok/s on 4 x 835 TFLOP/s
    assert f"{mfu(242_800, flops, 4, 835):.1f}" == "35.3"
    # torchtitan's 0.6B (ffn 3072) and the 4B rows
    wide, _ = flops_per_token(config("qwen3_dense", {**qwen, "ffn_dim": 3072}))
    assert f"{wide / 1e9:.3f}" == "4.986", wide

    # looped: prelude 1, core 2 x 3 loops, coda 1 == the same 8 layers unrolled
    small = {"num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "head_dim": 16, "vocab_size": 100}
    looped, how = flops_per_token(config("looped_qwen3", {
        **small, "prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1,
    }))
    unrolled, _ = flops_per_token(config("qwen3_dense", {**small, "num_layers": 8}))
    assert looped == unrolled and "8 layers" in how, (looped, unrolled, how)
    # an untied head: the embedding table is a lookup, not counted
    llama = {"num_layers": 2, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "ffn_dim": 128,
             "vocab_size": 100}
    untied, _ = flops_per_token(config("llama3", llama))
    tied, _ = flops_per_token(config("llama3", {**llama, "tie_embeddings": True}))
    assert untied == tied, (untied, tied)

    # where the formula doesn't hold: nothing, with the reason
    refused = {
        "doc_mask": config("qwen3_dense", {**small, "num_layers": 2}, doc_mask=True),
        "bidirectional": config("qwen3_dense", {**small, "num_layers": 2, "causal": False}),
        "diffusion": config("qwen3_dense", {**small, "num_layers": 2},
                            objective={"name": "MD"}),
    }
    from torchure.models.builder import MODEL_REGISTRY
    for name in MODEL_REGISTRY:
        if name not in ("qwen3_dense", "looped_qwen3", "llama3"):
            flops, why = flops_per_token(config(name, {}), model=object.__new__(MODEL_REGISTRY[name]))
            assert flops is None and name in why, (name, flops, why)
    for what, cfg in refused.items():
        flops, why = flops_per_token(cfg)
        assert flops is None and why, (what, flops)
    return "README numbers reproduced (4.854 / 4.986 GFLOP/token, 35.3% MFU); looped == unrolled"


def check_phases(base: dict, runner: Runner) -> str:
    from torchure.profiling.phases import PhaseTimer

    timer = PhaseTimer()
    t0 = time.perf_counter()
    timer.start()
    for _ in range(3):
        time.sleep(0.01)
        timer.lap("a")
        time.sleep(0.02)
        timer.lap("b")
    wall = time.perf_counter() - t0
    totals = timer.flush()
    assert set(totals) == {"a", "b"} and totals["b"] > totals["a"] >= 0.03, totals
    assert abs(sum(totals.values()) - wall) < 5e-3, (totals, wall)
    assert timer.flush() == {}
    return "laps add up to wall time"


def report(output: str) -> dict[str, str]:
    """the `dry run: <key>   <value>` lines."""
    return {m.group(1).strip(): m.group(2) for line in output.splitlines()
            if (m := re.match(r"(?:\[\w+\]:\s*)?dry run: (\S[^:]*?)(?:\s{2,}|: )(.*)", line))}


def stored(output: str) -> dict[int, int]:
    return {int(r): int(n.replace(",", "")) for r, n in
            re.findall(r"dry run:\s+rank (\d+): ([\d,]+) params stored", output)}


def check_dry_run(base: dict, runner: Runner) -> str:
    from torchure.profiling.flops import count_params, meta_model

    params = count_params(meta_model(base))
    ckpt = Path(runner.tmp) / "ckpt"

    # under torchrun, with an eval source
    (out,) = runner.ok("dry_ddp", {**base, "eval": {**base["eval"], "every": 5}},
                       args=("--dry-run",), torchrun=True)
    lines = report(out)
    assert lines["parameters"] == f"{params:,}", lines
    assert lines["tokens per step"] == "512" and lines["total tokens"].startswith("10,240 over 20")
    assert lines["accumulation steps"].startswith("2 microbatches"), lines
    assert "6 x 2 layers x 4 heads x 16 head_dim x (64 + 1)" in lines["flops per token"], lines
    assert "default: 4 rows per rank" in lines["eval"], lines
    assert stored(out) == {0: params, 1: params}, out
    assert "dry run: ok" in out and not STEP_LINE.search(out)

    # sharded layouts, launched by hand: fsdp splits rows, tp splits features
    outs = runner.ok("dry_fsdp_tp", {
        **base, "mesh": {"dp_shard": 2, "tp": 2}, "parallelism": "fsdp",
        "perf": {"peak_tflops": 835},
    }, args=("--dry-run",))
    per_rank = stored(outs[0])
    assert sorted(per_rank) == [0, 1, 2, 3] and len(set(per_rank.values())) == 1, per_rank
    # a quarter each, plus what tp replicates and fsdp pads
    assert params / 4 <= per_rank[0] < params / 3, (per_rank, params)
    assert "tok/s at 100% MFU (4 x 835 TFLOP/s)" in report(outs[0])["throughput"], outs[0]
    assert all("dry run" not in out for out in outs[1:]), "only rank 0 reports"

    outs = runner.ok("dry_pp", {**base, "mesh": {"pp": 2, "dp": 2}}, args=("--dry-run",))
    per_rank = stored(outs[0])
    # each stage holds its layers; the tied embedding / head weight is on both ends
    assert len(per_rank) == 4 and params < sum(per_rank.values()) / 2 < 2 * params, per_rank

    assert not ckpt.exists(), f"a dry run wrote {list(ckpt.rglob('*'))}"

    codes, outs = runner.run("dry_bad", {
        **base, "data": {**base["data"], "source": os.path.join(runner.tmp, "missing.jsonl")},
    }, args=("--dry-run",))
    assert all(codes), f"a missing data source passed the dry run: {codes}"
    assert not ckpt.exists()
    return "torchrun ddp + eval, fsdp x tp, pp x dp report and exit 0; nothing written; bad source fails"


def check_metrics(base: dict, runner: Runner) -> str:
    from torchure.profiling.flops import flops_per_token, mfu

    outs = runner.ok("metrics", {**base, "perf": {"peak_tflops": 0.001}})
    flops, _ = flops_per_token({**base, "doc_mask": False})
    events = runner.metrics("metrics")
    assert "startup/build_model" in events[0] and events[0]["perf/flops_per_token"] == flops
    windows = [e for e in events if e["event"] == "train" and "perf/tps" in e]
    assert [w["step"] for w in windows] == [5, 10, 15, 20], [w["step"] for w in windows]
    for w in windows:
        phases = {k: v for k, v in w.items() if k.startswith("time/")}
        assert {"time/data", "time/forward_backward", "time/grad_sync", "time/optimizer",
                "time/stop_check"} <= set(phases), phases
        assert all(v >= 0 for v in phases.values())
        # every rank's loader wait, per step
        assert w["data_wait/rank0"] >= 0 and w["data_wait/rank1"] >= 0, w
        assert w["data_wait/worst_rank"] in (0, 1) and w["data_wait/worst"] >= 0
        # rank 0's is the prefetcher's own clock inside the `data` phase
        assert w["data_wait/rank0"] <= w["time/data"] + 1e-6, w
        expected = mfu(w["perf/tps"], flops, 2, 0.001)
        assert abs(w["perf/mfu"] - expected) <= 1e-9 * expected, (w["perf/mfu"], expected)
        assert abs(w["perf/tflops"] - w["perf/tps"] * flops / 1e12) < 1e-12
        assert "train/loss_spike" not in w
    # steps 6..10: nothing but steps before its log, so the phases are the step time
    w = windows[1]
    train = sum(v for k, v in w.items() if k.startswith("time/") and k != "time/logging")
    assert abs(train - w["perf/step_time"]) < 0.25 * w["perf/step_time"] + 2e-3, (train, w)
    assert re.search(r"^step=20 .* \|\| mfu=[\d.]+%$", outs[0], re.M), outs[0][-400:]
    assert "WARNING" not in outs[0]
    return "phase times, per-rank loader wait and MFU logged at every log point"


def check_nan(base: dict, runner: Runner) -> str:
    config = {**base, "checkpointing": {**base["checkpointing"], "save_steps": 2, "resume": "auto"}}
    codes, outs = runner.run("nan", config, hooks={"nan": {"rank": 1, "step": 7}})
    assert codes == [NONFINITE_EXIT] * 2, f"ranks exited with {codes}:\n{outs[0][-800:]}\n{outs[1][-800:]}"
    abort = [line for line in outs[0].splitlines() if line.startswith("ABORT")]
    assert len(abort) == 1, outs[0][-800:]
    assert "non-finite loss on rank 1 and global grad norm at step 7" in abort[0], abort
    assert "stopped every rank at step 8" in abort[0] and "newest checkpoint is step 6" in abort[0]
    assert "rank 1: non-finite loss at step 7" in outs[1], outs[1][-400:]
    # nothing from the window with the bad step was logged, and no save holds it
    assert sorted(steps_of(outs[0])) == [2, 4, 5, 6], steps_of(outs[0])
    assert runner.checkpoints("nan") == [2, 4, 6], runner.checkpoints("nan")
    events = runner.metrics("nan")
    assert events[-1]["event"] == "abort" and events[-1]["first_bad_step"] == 7, events[-1]
    # rank 0's own loss went nan a step later, from the poisoned weights
    assert events[-1]["bad_loss_ranks"] == {"0": 8, "1": 7}, events[-1]
    assert events[-1]["bad_grad_norm_step"] == 7
    assert all(math.isfinite(e["train/loss"]) for e in events if e["event"] == "train")

    # the newest checkpoint is clean: resuming it (no injection) trains on
    outs = runner.ok("nan", config)
    losses = steps_of(outs[0])
    assert sorted(losses) == [8, 10, 12, 14, 15, 16, 18, 20] and all(math.isfinite(v) for v in losses.values()), losses

    # the benchmark loop has no vote: the reduced values stop every rank
    codes, outs = runner.run("nan_bench", base, hooks={"nan": {"rank": 1, "step": 3}},
                             args=("--steps", "10"))
    assert codes == [NONFINITE_EXIT] * 2, f"benchmark ranks exited with {codes}:\n{outs[0][-800:]}"
    assert "ABORT: non-finite loss or grad norm (as reduced over the ranks) at step 3" in outs[0]
    return "nan on rank 1 at step 7: both ranks exit 3 at step 8, checkpoint 8 not written, resume from 6 ok"


def check_spike(base: dict, runner: Runner) -> str:
    config = {**base, "optimizer": {**base["optimizer"], "scheduler": {
        **base["optimizer"]["scheduler"], "total_steps": 45,
    }}}
    outs = runner.ok("spike", config, hooks={"spike": {"from": 31, "to": 35, "factor": 3.0}})
    warnings = [line for line in outs[0].splitlines() if line.startswith("WARNING: loss spike")]
    assert len(warnings) == 1 and "at step 35" in warnings[0], outs[0][-600:]
    flagged = {e["step"]: e["train/loss_spike"] for e in runner.metrics("spike")
               if "train/loss_spike" in e}
    assert list(flagged) == [35] and 2.5 < flagged[35] < 3.5, flagged
    assert sorted(steps_of(outs[0]))[-1] == 45
    # off: no warning
    outs = runner.ok("spike_off", {**config, "monitor": {"spike_factor": None}},
                     hooks={"spike": {"from": 31, "to": 35, "factor": 3.0}})
    assert "WARNING" not in outs[0]
    return f"3x loss over steps 31-35 flagged at step 35 (ratio {flagged[35]:.2f}); run finished"


def check_tp_drift(base: dict, runner: Runner) -> str:
    config = {**base, "mesh": {"tp": 2},
              "data": {**base["data"], "global_batch_size": 2},
              "checkpointing": {**base["checkpointing"], "save_steps": 5}}

    def drift(name: str) -> dict[int, float]:
        return {e["step"]: e["tp/replica_drift"] for e in runner.metrics(name)
                if "tp/replica_drift" in e}

    outs = runner.ok("tp_clean", config)
    assert drift("tp_clean") == {5: 0.0, 10: 0.0, 15: 0.0, 20: 0.0}, drift("tp_clean")
    assert "WARNING" not in outs[0]

    outs = runner.ok("tp_drift", config, hooks={"drift": {"rank": 1, "step": 7, "delta": 1e-3}})
    seen = drift("tp_drift")
    assert seen[5] == 0.0 and seen[15] == 0.0 and seen[20] == 0.0, seen
    # adam moves the nudged weight on, so only the order of magnitude is known
    assert 1e-4 < seen[10] < 1e-2, seen
    warnings = [line for line in outs[0].splitlines() if line.startswith("WARNING: tp replica drift")]
    assert len(warnings) == 1 and "at step 10" in warnings[0], outs[0][-600:]
    assert "tp replicas had drifted" in outs[1], outs[1][-400:]
    return f"0.0 at every clean save; a 1e-3 nudge on rank 1 logged as {seen[10]:.2e} and warned"


CASES = {
    "flops": check_flops,
    "phases": check_phases,
    "dry-run": check_dry_run,
    "metrics": check_metrics,
    "nan": check_nan,
    "spike": check_spike,
    "tp-drift": check_tp_drift,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(CASES), help="cases to run (default all)")
    args = parser.parse_args()
    tmp = tempfile.mkdtemp(prefix="torchure_observability_")
    try:
        base = write_inputs(tmp)
        runner = Runner(tmp, 30400 + os.getpid() % 400)
        for name in args.only or CASES:
            print(f"[{name}: {CASES[name](base, runner)}] PASS", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
