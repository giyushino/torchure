"""
train / eval text overlap estimates (torchure/dataloader/overlap.py) on
synthetic local files with planted duplicates. cpu only, no network.

    uv run tests/data_overlap.py
"""

import json
import os
import random
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
try:
    from compression import zstd  # stdlib from python 3.14
except ImportError:
    from backports import zstd  # same api, pypi backports.zstd

from torchure.dataloader.overlap import Shingler, main, normalize, text_hash

WORDS = [f"w{i}" for i in range(5000)]


def doc(rng: random.Random, n: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n))


def write_jsonl(path: str, texts: list[str], field: str = "text") -> None:
    with open(path, "w") as f:
        f.writelines(json.dumps({field: t, "id": i}) + "\n" for i, t in enumerate(texts))


def test_normalize() -> None:
    a = normalize("The  Quick, brown—fox!\n\nJumps_over ①")
    assert a == ["the", "quick", "brown", "fox", "jumps", "over", "1"], a
    assert text_hash(a) == text_hash(normalize("the quick brown fox jumps over 1"))
    sh = Shingler(3)
    assert len(sh.hashes(a)) == 5 and len(sh.hashes(a[:2])) == 1 and len(sh.hashes([])) == 0
    # a short doc is one shingle, and not the same one as a longer doc's first window
    assert sh.hashes(a[:2])[0] not in sh.hashes(a[:3])
    print("ok  normalize: case, punctuation, spacing and unicode forms fold together")


def main_test() -> None:
    rng = random.Random(0)
    evals = [doc(rng, rng.randint(40, 400)) for _ in range(300)]
    evals += ["tiny doc", "", evals[0]]  # shorter than a shingle, empty, a repeat within eval
    train = [doc(rng, rng.randint(40, 400)) for _ in range(3000)]
    # 20 exact copies, differing only in case / punctuation / spacing
    for i in range(20):
        train[rng.randrange(3000)] = evals[i].upper().replace(" ", ",  ")
    # 15 eval docs quoted whole inside a longer training page
    for i in range(20, 35):
        train[rng.randrange(1500) * 2 + 1] = doc(rng, 200) + " " + evals[i] + " " + doc(rng, 300)
    # 10 lightly edited: 1 word in 60 replaced (most 8-word shingles survive)
    for i in range(35, 45):
        words = evals[i].split()
        for j in range(0, len(words), 60):
            words[j] = "edited"
        train.append(" ".join(words))
    # 10 that share only the first third: below the default threshold
    for i in range(45, 55):
        words = evals[i].split()
        train.append(" ".join(words[:len(words) // 3]) + " " + doc(rng, 300))
    train.append("Tiny DOC!")
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(f"{tmp}/eval")
        os.makedirs(f"{tmp}/train")
        os.makedirs(f"{tmp}/zst")
        write_jsonl(f"{tmp}/eval/a.jsonl", evals)
        third = len(train) // 3
        for k in range(3):
            write_jsonl(f"{tmp}/train/{k}.jsonl", train[k * third:(k + 1) * third if k < 2 else None])
        common = ["--eval", f"{tmp}/eval", "--train", f"{tmp}/train", "--block-mb", "0.05"]
        full = main([*common, "--examples", "3", "--out", f"{tmp}/report.json"])
        assert full["eval_docs"] == 303 and full["train_docs_scanned"] == len(train)
        assert full["complete"] and full["train_blocks"] > 20
        # 20 planted, the short doc, and eval's own repeat of doc 0
        assert full["exact_duplicates"] == 22, full
        assert full["eval_docs_duplicating_another_eval_doc"] == 1
        # exact (22) + quoted whole (15) + lightly edited (10)
        assert full["near_duplicates_at_threshold"] == 47, full
        assert full["near_duplicates"]["0.95"] == 37 and full["near_duplicates"]["0.5"] == 47, full
        # the ten that share a third are covered in part, and nothing else is
        assert full["docs_with_any_shingle_covered"] == 57, full
        assert len(full["examples"]) == 3 and all(e["share"] >= 0.8 for e in full["examples"])
        with open(f"{tmp}/report.json") as f:
            assert json.load(f)["exact_duplicates"] == 22
        lower = main([*common, "--threshold", "0.15"])
        assert lower["near_duplicates_at_threshold"] == 57, lower

        # a sample of the blocks: a lower bound, and it says so
        part = main([*common, "--train-fraction", "0.3", "--seed", "1"])
        assert not part["complete"] and 0 < part["train_docs_scanned"] < len(train) // 2
        assert 0 < part["exact_duplicates"] < 22
        assert part["near_duplicates_at_threshold"] <= 47
        capped = main([*common, "--max-train-docs", "100", "--max-eval-docs", "50"])
        assert capped["train_docs_scanned"] == 100 and capped["eval_docs"] == 50
        assert not capped["complete"]

        # other raw kinds and field names, through the module's command line
        with open(f"{tmp}/zst/t.jsonl.zst", "wb") as f:
            f.write(zstd.compress("".join(
                json.dumps({"body": t}) + "\n" for t in train).encode()))
        pq.write_table(pa.table({"content": evals}), f"{tmp}/e.parquet", row_group_size=50)
        out = subprocess.run(
            [sys.executable, "-m", "torchure.dataloader.overlap", "--eval", f"{tmp}/e.parquet",
             "--eval-field", "content", "--train", f"{tmp}/zst", "--train-field", "body"],
            capture_output=True, text=True, check=True,
            env=os.environ | {"TORCHURE_METADATA_CACHE": "off"},
        )
        report = json.loads(out.stdout)
        assert report["exact_duplicates"] == 22 and report["near_duplicates_at_threshold"] == 47
        assert "exact duplicates" in out.stderr
    print("ok  overlap: planted exact, quoted and edited duplicates are counted; partial "
          "overlap is not; sampling reports a lower bound; jsonl, zst and parquet agree")


if __name__ == "__main__":
    os.environ.setdefault("TORCHURE_METADATA_CACHE", "off")
    test_normalize()
    main_test()
    print("all data overlap tests passed")
