"""config validation before any workers, model or data are built."""

import json
import tempfile
from pathlib import Path

from torchure.config import ConfigError, load_config, validate

BASE = Path(__file__).resolve().parents[1] / "configs/qwen3_dense_climbmix.json"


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
