import os
import time


def debug_time(func):
    """print how long `func` took, on rank 0 only."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        if os.environ.get("RANK", "0") == "0":
            print(f"{func.__name__} took {time.perf_counter() - t0} seconds to run")
        return result
    return wrapper


def load_tokenizer(name: str):
    """`data.tokenizer`: a hub repo[@revision], or a local tokenizer.json."""
    from tokenizers import Tokenizer

    if os.path.isfile(name):
        return Tokenizer.from_file(name)
    if "@" in name:
        from huggingface_hub import hf_hub_download
        repo, revision = name.rsplit("@", 1)
        return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=revision))
    return Tokenizer.from_pretrained(name)


def get_project_dir() -> str:
    """the repo root (the directory holding the `torchure` package)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def checkpoint_dir(config: dict) -> str:
    """
    where a run's checkpoints live: <checkpointing.dir>/<run_name>, with
    `checkpointing.dir` defaulting to <repo>/checkpoints. multi-node runs
    need it on a filesystem every node shares.
    """
    root = config.get("checkpointing", {}).get("dir") or os.path.join(
        get_project_dir(), "checkpoints"
    )
    return os.path.join(os.path.expanduser(root), config["run_name"])
