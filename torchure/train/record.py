"""One immutable launch manifest and append-only metrics stream per attempt."""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch


def code_identity() -> dict:
    root = Path(__file__).resolve().parents[2]
    source_hash = hashlib.sha256()
    for path in sorted((root / "torchure").rglob("*.py")):
        source_hash.update(str(path.relative_to(root)).encode() + b"\0")
        source_hash.update(path.read_bytes())
    try:
        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL
            )
        status = git("status", "--porcelain").decode()
        # Hash the tracked worktree without storing source text in the manifest.
        diff = git("diff", "HEAD", "--binary")
        return {
            "revision": git("rev-parse", "HEAD").decode().strip(),
            "dirty": bool(status),
            "status": status.splitlines(),
            "diff_sha256": hashlib.sha256(diff).hexdigest(),
            "source_sha256": source_hash.hexdigest(),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"revision": None, "source_sha256": source_hash.hexdigest()}


class RunRecord:
    def __init__(self, root: str, config: dict, loader, eval_manifests: dict,
                 parent: dict | None, started: float, *, step: int = 0,
                 start: dict | None = None):
        self.started = started
        self.id = uuid.uuid4().hex
        directory = Path(root) / "attempts" / self.id
        directory.mkdir(parents=True, exist_ok=False)
        self.metrics_path = directory / "metrics.jsonl"
        devices = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index, "name": props.name, "memory_bytes": props.total_memory,
                "uuid": str(props.uuid),
            })
        packages = {}
        for name in ("numpy", "tokenizers", "huggingface-hub", "pyarrow", "safetensors", "lm-eval"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        manifest = {
            "version": 1,
            "attempt": self.id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "start_step": step,
            "config": config,
            "parent": parent,
            "code": code_identity(),
            "software": {
                "python": platform.python_version(), "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "platform": platform.platform(), "packages": packages,
            },
            "devices": devices,
            "launch": {
                "argv": sys.argv,
                "cwd": os.getcwd(),
                "backend": (torch.distributed.get_backend()
                            if torch.distributed.is_initialized() else None),
                "environment": {key: os.environ[key] for key in (
                    "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "NCCL_P2P_LEVEL",
                    "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM", "TORCHINDUCTOR_COMPILE_THREADS",
                ) if key in os.environ},
            },
            "tokenizer_sha256": loader.tokenizer_fingerprint,
            "sources": loader.manifests,
            "mix_text": loader.mix_text,
            "validation": eval_manifests,
        }
        with (directory / "manifest.json").open("x") as f:
            json.dump(manifest, f, indent=2)
        self.log("start", step, {"startup_seconds": time.perf_counter() - started, **(start or {})})

    def log(self, event: str, step: int, metrics: dict) -> None:
        self.log_many([(event, step, time.perf_counter(), metrics)])

    def log_many(self, events: list[tuple[str, int, float, dict]]) -> None:
        lines = [
            json.dumps({"event": event, "step": step, "wall_seconds": timestamp - self.started,
                        **metrics}, allow_nan=False)
            for event, step, timestamp, metrics in events
        ]
        with self.metrics_path.open("a") as f:
            f.write("\n".join(lines) + "\n")
