"""config validation before any workers, model or data are built."""

import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

from torchure.config import (
    DOCS,
    REFUSED,
    ConfigError,
    derive,
    load_config,
    main,
    reference,
    required_world_size,
    undocumented,
    validate,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/examples/qwen3_dense_climbmix.json"
CONFIGS = sorted((ROOT / "configs").rglob("*.json"))


def check_split_dimension():
    config = load_config(str(BASE))
    config["mesh"] = {"tp": 2}
    config["tp"]["sp_dim"] = "batch"
    config["data"]["seq_len"] = 15
    validate(config, 2)
    config["data"]["micro_batch_size"] = 1
    try:
        validate(config, 2)
    except ConfigError as e:
        assert "micro_batch_size" in str(e)
    else:
        raise AssertionError("can't shard one row over two ranks")
    config["tp"]["sequence_parallel"] = False
    validate(config, 2)


def check_model_axes():
    for name in ("kimi_k31_4b_climbmix", "inkling2_mini_2b_climbmix"):
        cfg = load_config(str(BASE.with_name(name + ".json")))
        cfg["mesh"] = {"tp": 2}
        cfg["data"]["seq_len"] = 15
        validate(cfg, 2)  # vocab-only tp never splits the sequence
    for name, axis in (("qwen3_dense_climbmix", "ep"), ("qwen3_vl_coco", "tp"),
                       ("inkling2_mini_2b_climbmix", "cp"), ("qwen3_dit_coco", "pp")):
        cfg = load_config(str(BASE.with_name(name + ".json")))
        cfg["mesh"] = {axis: 2}
        try:
            validate(cfg, 2)
        except ConfigError as e:
            assert cfg["model"]["name"] in str(e) and axis in str(e), e
        else:
            raise AssertionError(f"{name} can't use {axis}")


def _refusal(cfg: dict, world_size: int) -> str:
    try:
        validate(cfg, world_size)
    except ConfigError as e:
        return str(e)
    raise AssertionError(f"accepted mesh {cfg['mesh']} with {cfg['objective']['name']}")


def check_refused_compositions():
    """cp+ep, pp+ep and pp with a non-AR objective say they are unsupported, and why."""
    from torchure.models.builder import MODEL_REGISTRY

    assert all("unsupported" in message and "yet" not in message for _, message in REFUSED.values())
    cfg = load_config(str(BASE.with_name("qwen3_diffusion_climbmix.json")))
    cfg["mesh"] = {"pp": 2}
    message = _refusal(cfg, 2)
    assert message == REFUSED["pp+objective"][1].format(name="masked_diffusion"), message
    assert "'masked_diffusion'" in message and "stage 0" in message
    cfg["objective"]["name"] = "AR"
    validate(cfg, 2)

    lora_cfg = load_config(str(BASE))
    lora_cfg["mesh"] = {"tp": 2}
    lora_cfg["lora"]["enabled"] = True
    assert _refusal(lora_cfg, 2) == REFUSED["lora+tp"][1]

    # no model declares both axes of the other two, so the model check comes
    # first; lend kimi the axes to reach the rule itself
    kimi = MODEL_REGISTRY["kimi_k31"]
    cfg = load_config(str(BASE.with_name("kimi_k31_4b_climbmix.json")))
    for axis, rule in (("cp", "cp+ep"), ("pp", "pp+ep")):
        cfg["mesh"] = {axis: 2, "ep": 2}
        assert "does not support" in _refusal(cfg, 4)
        axes = kimi.parallel_axes
        kimi.parallel_axes = axes | {axis}
        try:
            assert _refusal(cfg, 4) == REFUSED[rule][1]
        finally:
            kimi.parallel_axes = axes


def check_every_config():
    """every file under configs/ loads, validates at its mesh's world size, and uses documented keys only."""
    assert len(CONFIGS) > 30 and {p.parent.name for p in CONFIGS} == {"examples", "experiments"}, (
        "configs live in configs/examples/ and configs/experiments/"
    )
    names = [p.name for p in CONFIGS]
    assert len(set(names)) == len(names), "config file names must be unique across configs/ (bases are found by name)"
    page = (ROOT / "docs/config.md").read_text()
    cwd = os.getcwd()
    # from another directory: a relative data.mix must not depend on the cwd
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for path in CONFIGS:
                try:
                    config = load_config(str(path))
                    validate(config, required_world_size(config))
                except Exception as e:
                    raise AssertionError(f"{path.relative_to(ROOT)}: {e}") from e
                derived = derive(config)
                assert derived["world_size"] == required_world_size(config)
                # merged, so the free-form blocks are checked against the right class
                missing = undocumented(config)
                assert not missing, f"{path.relative_to(ROOT)}: not in the config reference: {missing}"
                # and each name the file itself writes is on the page: a row, or a block of rows
                for key in _key_names(json.loads(path.read_text())):
                    assert any(form in page for form in (f"`{key}`", f".{key}`", f"`{key}.")), (
                        f"{path.name}: `{key}` is not in docs/config.md"
                    )
        finally:
            os.chdir(cwd)
    examples = [p for p in CONFIGS if p.parent.name == "examples"]
    for path in examples:
        base = json.loads(path.read_text()).get("base")
        assert base is None or (path.parent / base).is_file(), f"{path.name}: an example's base is an example"


def _key_names(block: dict, where: str = ""):
    """the key names of a raw config, without the names of eval.sources (those are the user's)."""
    for key, value in block.items():
        if key == "base":
            continue
        if where != "eval.sources.":
            yield key
        if isinstance(value, dict):
            yield from _key_names(value, f"{where}{key}.")


def check_reference():
    """docs/config.md is what the generator prints, and has a row for every schema key."""
    page = (ROOT / "docs/config.md").read_text()
    assert page == reference(), (
        "docs/config.md is stale: run `python -m torchure.config reference > docs/config.md`"
    )
    for key in DOCS:
        assert f"| `{key}` |" in page, key
    assert "### Compositions that are refused" in page
    for _, message in REFUSED.values():
        assert message.format(name="<name>") in page
    # a key the reference lacks is reported, wherever it sits
    config = load_config(str(BASE))
    config["model"]["config"]["bogus"] = 1
    config["data"]["source"] = {"path": "x", "nope": 1}
    config["data"]["replay"] = {"tokens": 1, "what": 2}
    config["mesh"]["zz"] = 2
    config["optimizer"]["scheduler"]["huh"] = 1
    config["novel"] = 1
    assert sorted(undocumented(config)) == [
        "data.replay.what", "data.source.nope", "mesh.zz", "model.config.bogus", "novel",
        "optimizer.scheduler.huh",
    ], undocumented(config)


def check_base_lookup():
    """a base or config that is not where its path says is found by name one directory down or across."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "configs"
        (root / "examples").mkdir(parents=True)
        (root / "experiments").mkdir()
        (root / "examples/a.json").write_text(json.dumps({"base": str(BASE), "run_name": "a"}))
        (root / "experiments/b.json").write_text(json.dumps({"base": "a.json", "seed": 2}))  # across
        (root / "c.json").write_text(json.dumps({"base": "b.json", "log_every": 3}))  # down
        config = load_config(str(root / "c.json"))
        assert (config["run_name"], config["seed"], config["log_every"]) == ("a", 2, 3)
        assert load_config(str(root / "a.json"))["run_name"] == "a"  # the pre-split path
        (root / "experiments/a.json").write_text(json.dumps({"base": str(BASE), "run_name": "other"}))
        assert load_config(str(root / "experiments/b.json"))["run_name"] == "other"  # beside it wins
        try:
            load_config(str(root / "a.json"))
        except ConfigError as e:
            assert "more than one" in str(e), e
        else:
            raise AssertionError("two a.json below configs/ is ambiguous")
        (root / "loop.json").write_text(json.dumps({"base": "loop.json"}))
        for name, error in (("loop.json", ConfigError), ("missing.json", FileNotFoundError)):
            try:
                load_config(str(root / name))
            except error:
                pass
            else:
                raise AssertionError(name)
    # the layout every command in the notes was written against
    old = load_config(str(ROOT / "configs/qwen3_dense_climbmix_ddp.json"))
    assert old == load_config(str(ROOT / "configs/examples/qwen3_dense_climbmix_ddp.json"))


def check_derived():
    """the numbers `resolve` prints are the ones trainer.py computes."""
    d = derive(load_config(str(BASE.with_name("qwen3_dense_climbmix_cp_h100.json"))))
    data = load_config(str(BASE.with_name("qwen3_dense_climbmix_cp_h100.json")))["data"]
    assert d["world_size"] == 4 and d["derived_axes"] == {"dp": 2, "dp_cp": 4, "dp_replicate_cp": 2}
    assert d["grad_sync_axis"] == "dp_cp" and d["cp_layout"] == "zigzag"
    assert d["grad_accumulation_steps"] == data["global_batch_size"] // (data["micro_batch_size"] * 2)
    assert d["tokens_per_step"] == data["seq_len"] * data["global_batch_size"]
    assert d["total_training_tokens"] == d["tokens_per_step"] * d["total_steps"]
    assert d["rank_local_batch_x_seq"] == [data["micro_batch_size"], data["seq_len"] // 2]

    config = load_config(str(BASE.with_name("kimi_k31_4b_climbmix_fsdp_ep.json")))
    d = derive(config)
    sizes = {"dp_replicate": 1, "dp_shard": 1, "ep": 1} | config["mesh"]
    sizes["dp_shard"] = sizes.pop("dp", sizes["dp_shard"])
    ranks = sizes["dp_replicate"] * sizes["dp_shard"] * sizes["ep"]
    # ep ranks read their own data
    assert sizes["ep"] > 1 and d["data_ranks"] == ranks == d["derived_axes"]["dp"]
    assert d["derived_axes"]["dp_expert"] == ranks // sizes["ep"]
    assert d["sequences_per_backward"] == config["data"]["micro_batch_size"] * ranks

    config = load_config(str(BASE.with_name("qwen3_dense_climbmix_pp_h100.json")))
    d = derive(config)
    m, p = d["grad_accumulation_steps"], config["mesh"]["pp"]
    assert d["pp_microbatches"] == m and abs(d["pp_bubble_fraction"] - (p - 1) / (m + p - 1)) < 1e-4
    # pp ranks share a batch
    assert d["data_ranks"] == d["world_size"] // p

    config = load_config(str(BASE))
    config["mesh"] = {"dp": 2, "tp": 2}
    config["data"] |= {"global_batch_size": 16, "micro_batch_size": 2, "seq_len": 64}
    config["optimizer"]["scheduler"] |= {"total_steps": 1000, "warmup_ratio": 0.001, "decay_ratio": 0.1}
    config["eval"] |= {"every": 100, "source": "held", "batches": 3}
    validate(config, 4)
    d = derive(config)
    assert (d["grad_accumulation_steps"], d["tokens_per_step"], d["total_training_tokens"]) == (4, 1024, 1024000)
    assert (d["warmup_steps"], d["decay_starts_at_step"]) == (1, 900)
    assert d["rank_local_batch_x_seq"] == [2, 32]
    assert d["eval_tokens_per_source"] == {"default": 3 * 2 * 2 * 64} and d["evaluations_in_run"] == 10


def check_cli():
    def run(*argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    ddp = str(BASE.with_name("qwen3_dense_climbmix_ddp.json"))
    code, out, _ = run("resolve", ddp, "--json")
    resolved = json.loads(out)
    assert code == 0 and resolved["config"] == load_config(ddp)
    assert resolved["derived"] == derive(load_config(ddp))
    assert [Path(f).name for f in resolved["files"]] == ["qwen3_dense_climbmix_ddp.json", BASE.name]
    code, out, _ = run("resolve", ddp)
    assert code == 0 and "grad_accumulation_steps" in out and "total_training_tokens" in out
    code, _, err = run("resolve", ddp, "--world-size", "3")
    assert code == 1 and "3 were launched" in err, err
    code, out, _ = run("validate", *map(str, CONFIGS))
    assert code == 0 and out.count("ok ") == len(CONFIGS)
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps({"base": str(BASE), "mesh": {"dp": 2}, "parallelism": "fsdp", "sed": 1}))
        code, out, err = run("validate", str(BASE), str(bad))
        assert code == 1 and "ok " in out and "did you mean 'seed'" in err, err
    code, out, _ = run("reference")
    assert code == 0 and out == reference()


def check_optimizer():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "optimizer.json"
        for override, key in (
            ({"name": "adamww"}, "adamww"),
            ({"config": {"weigth_decay": 0.2}}, "weigth_decay"),
            ({"config": {"params": []}}, "params"),
        ):
            path.write_text(json.dumps({"base": str(BASE), "optimizer": override}))
            try:
                load_config(str(path))
            except ConfigError as e:
                assert key in str(e), e
            else:
                raise AssertionError(f"accepted optimizer override {override}")


def check_counts():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "invalid.json"
        for key, value in (
            ("data.micro_batch_size", 0), ("data.global_batch_size", -2),
            ("data.seq_len", 0), ("log_every", False),
            ("data.shuffle_buffer_rows", -1), ("data.shuffle_buffer_rows", True),
            ("checkpointing.save_steps", 0), ("checkpointing.resume", True),
            ("checkpointing.keep_last_n", 1.5), ("optimizer.scheduler.total_steps", 0),
            ("mesh.tp", True), ("eval.batches", True),
        ):
            override = value
            for part in reversed(key.split(".")):
                override = {part: override}
            path.write_text(json.dumps({"base": str(BASE), **override}))
            try:
                load_config(str(path))
            except ConfigError as e:
                assert key in str(e), e
            else:
                raise AssertionError(f"accepted {key}={value}")


def check_experiment_options():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "experiment.json"
        for override in (
            {"eval": {"every": 5, "source": "a", "sources": {"b": "b"}}},
            {"eval": {"every": 5, "sources": {"bad/name": "b"}}},
            {"eval": {"every": 5, "sources": {"b": 42}}},
            {"init_from": {"checkpoint": "run", "hf": "hf://Qwen/Qwen3-0.6B"}},
            {"init_from": {"step": 4}},
            {"cp": {"flex": True}},
            {"data": {"replay": {"tokens": 10}}},
            {"data": {"replay": {"tokens": 5000, "subset_seed": -1}}},
            {"data": {"replay": {"tokens": 5000, "sample_blocks": 0}}},
            {"data": {"replay": {"tokens": 5000}, "shuffle_buffer_rows": 128}},
            {"data": {"replay": {"tokens": 5000, "validation_blocks": 4}}},
            {"data": {"replay": {"tokens": 5000, "shuffle_documents": 1}}},
            {"eval": {"tokens": 5000, "sources": {"web": {"path": "text", "block_mb": 0}}}},
            {"data": {"replay": {"tokens": 5000, "typo": 1}}},
            {"data": {"replay": {"tokens": 5000, "validation_tokens": 5000}},
             "eval": {"sources": {"heldout": "other"}}},
            {"eval": {"tokens": 0}},
            {"eval": {"sources": {"other": {"path": "text", "tokens": 2}}}},
            {"lora": {"enabled": "yes"}},
            {"lora": {"enabled": True, "r": 0}},
            {"lora": {"enabled": True, "alpha": -1}},
            {"lora": {"enabled": True, "dropout": 1.0}},
            {"lora": {"enabled": True, "targets": []}},
            {"lora": {"enabled": True, "base_dtype": "int8"}},
            {"lora": {"enabled": True, "save_base": False}},
        ):
            path.write_text(json.dumps({"base": str(BASE), **override}))
            try:
                load_config(str(path))
            except ConfigError:
                pass
            else:
                raise AssertionError(f"accepted {override}")
        path.write_text(json.dumps({
            "base": str(BASE), "eval": {"every": 5, "sources": {"web": "a", "code": {"path": "b"}}},
            "init_from": {"checkpoint": "run", "step": 0},
        }))
        assert load_config(str(path))["eval"]["sources"]["web"] == "a"
        path.write_text(json.dumps({
            "base": str(BASE), "model": {
                "name": "looped_qwen3",
                "config": {"prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1,
                           "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64,
                           "head_dim": 16, "vocab_size": 128},
            },
        }))
        assert "num_layers" not in load_config(str(path))["model"]["config"]


if __name__ == "__main__":
    check_split_dimension()
    check_counts()
    check_optimizer()
    check_model_axes()
    check_experiment_options()
    check_refused_compositions()
    check_every_config()
    check_reference()
    check_base_lookup()
    check_derived()
    check_cli()
