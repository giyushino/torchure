"""config validation before any workers, model or data are built."""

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


if __name__ == "__main__":
    check_split_dimension()
