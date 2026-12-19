import hashlib
import itertools
import json
import random
import shutil
from compression import zstd
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

root = Path("starved/out")
root.mkdir(exist_ok=True)
tok = Tokenizer.from_file(
    hf_hub_download(
        "NousResearch/Llama-2-7b-hf",
        "tokenizer.json",
        revision="8efe6c9b93655b934e27bd9981e3ec13e55aee9d",
    )
)
assert tok.get_vocab_size() == 32000 and tok.token_to_id("</s>") == 2
seen = set()
manifest = {}


def collect(rows, size):
    result = np.empty(size, dtype=np.uint16)
    pos = 0
    for batch in itertools.batched(rows, 256, strict=False):
        for doc in tok.encode_batch_fast(list(batch), add_special_tokens=False):
            ids = np.asarray(doc.ids + [2], dtype=np.uint16)
            key = hashlib.sha256(ids).digest()
            if key in seen or len(ids) < 2:
                continue
            seen.add(key)
            n = min(len(ids), size - pos)
            result[pos : pos + n] = ids[:n]
            pos += n
            if pos == size:
                result[-1] = 2
                return result
    raise ValueError(f"Only found {pos} tokens")


def save(name, parts):
    data = np.concatenate(parts)
    np.save(root / name, data)
    manifest[name] = [len(data), hashlib.sha256(data).hexdigest()]
    print(name, manifest[name], flush=True)


repo = "mlfoundations/dclm-baseline-1.0"
rev = "a3b142c183aebe5af344955ae20836eb34dcf69b"
files = requests.get(
    f"https://huggingface.co/api/datasets/{repo}/revision/{rev}", timeout=60
).json()
shards = sorted(x["rfilename"] for x in files["siblings"] if x["rfilename"].endswith(".jsonl.zst"))
manifest["shards"] = random.Random(42).sample(shards, 6)
parts = []
for i, shard in enumerate(manifest["shards"]):
    print(shard, flush=True)
    with requests.get(
        f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{shard}", stream=True, timeout=120
    ) as r:
        r.raise_for_status()
        with zstd.open(r.raw, "rb") as f:
            data = collect(
                (json.loads(line)["text"] for line in f), 12_500_000 if i < 4 else 1_048_577
            )
    if i < 4:
        parts.append(data)
    else:
        save(["dev", "test"][i - 4], [data])
save("web", parts)

base = "https://huggingface.co/datasets/HuggingFaceTB/finemath/resolve/e92b25a616738fe95dc186b64dfb19f9c8525594"
for i, name in enumerate(["math", "math_test"]):
    with requests.get(
        f"{base}/finemath-4plus/train-{i:05d}-of-00064.parquet", stream=True, timeout=120
    ) as r:
        r.raise_for_status()
        with (root / f"{name}.parquet").open("wb") as f:
            shutil.copyfileobj(r.raw, f)
    batches = pq.ParquetFile(root / f"{name}.parquet").iter_batches(1024, columns=["text"])
    save(
        name,
        [
            collect(
                (s for b in batches for s in b.column(0).to_pylist()),
                10_000_000 if not i else 1_048_577,
            )
        ],
    )
(root / "manifest.json").write_text(json.dumps(manifest, indent=2))
