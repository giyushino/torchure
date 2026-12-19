"""
an on-disk cache of source metadata that is the same for every rank and
every start: a hub repo's file listing, a token-shard index, parquet footers.
without it each of N ranks lists the repo and reads every footer at every
launch (coco: 182 range reads per rank; a whole-repo listing: one request
per 1000 files per rank).

an entry is keyed by an identity under which its content cannot change:

    hub        the url with its revision resolved to a commit sha
               (sources.pin_location resolves a moving branch before
               anything is opened, so a moved branch is a new key)
    local      each file's path, size and mtime_ns

plain http(s) has neither, so it is never cached. entries are written to a
temp file and renamed, under a per-key flock: when N ranks start at once one
fetches and the rest wait and read. a filesystem without working flock only
costs duplicate fetches, never a torn entry.

    TORCHURE_METADATA_CACHE   the directory (default ~/.cache/torchure/metadata);
                              "off" disables the cache
"""

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

DEFAULT = "~/.cache/torchure/metadata"
OFF = ("off", "0", "false", "none")


def cache_root(cache_dir: str | None = None) -> Path | None:
    """the cache directory: the argument, else the environment's, else the default."""
    value = cache_dir if cache_dir is not None else os.environ.get(
        "TORCHURE_METADATA_CACHE", DEFAULT)
    if not value or str(value).lower() in OFF:
        return None
    return Path(value).expanduser()


def cached(kind: str, identity: dict, build: Callable[[], bytes],
           cache_dir: str | None = None) -> bytes:
    """build()'s bytes, computed once per (kind, identity) across processes."""
    root = cache_root(cache_dir)
    if root is None:
        return build()
    key = hashlib.sha256(
        json.dumps({"kind": kind, "version": 1, **identity}, sort_keys=True).encode()
    ).hexdigest()
    path = root / f"{kind}-{key}.bin"
    try:
        return path.read_bytes()  # complete: entries only appear by rename
    except FileNotFoundError:
        pass
    try:
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / f"{kind}-{key}.lock").open("a")
    except OSError:
        return build()  # read-only home: run uncached
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return path.read_bytes()  # another rank built it while we waited
        except FileNotFoundError:
            pass
        data = build()
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, path)
        return data
