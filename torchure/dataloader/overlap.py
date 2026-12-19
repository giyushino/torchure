"""
how much of an eval source's text also sits in a training source: exact
duplicates and near duplicates, by hashing normalized documents. it reads
raw text only (sources.py: jsonl, jsonl.zst/.gz, parquet; local, http or
hf://), never tokenizes, and streams the training side.

    uv run -m torchure.dataloader.overlap \\
        --eval /data/fineweb_edu_eval --train /data/climbmix \\
        --train-fraction 0.05 --out overlap.json

what it computes, per eval document:

  exact   its normalized text (unicode NFKC, lowercased, runs of anything
          but letters and digits collapsed to one space) hashes to the same
          64 bits as some training document's
  near    one training document holds at least --threshold of its shingles
          (windows of --shingle-words normalized words; a document shorter
          than that is one shingle). that is containment, not symmetric
          similarity: an eval page quoted whole inside a longer training page
          counts, which is what leaks
  covered the share of its shingles found anywhere in the scanned training
          text, in any mix of documents (boilerplate and quotes show up here)

memory is bounded by the eval side: each eval document keeps its
--sketch smallest shingle hashes (a bottom-k sample, so `near` and `covered`
are estimates with about 1/sqrt(sketch) error per document) and one text
hash, 12 bytes per kept shingle. training documents are hashed one block at
a time and dropped.

sampling: --train-fraction reads that share of the training source's blocks
(a seeded choice, spread over all files), --max-train-docs / --max-eval-docs
stop early. a sampled scan can only miss duplicates, so its counts are lower
bounds, and the report says how much was scanned.
"""

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from torchure.dataloader.shards import TokenSource
from torchure.dataloader.sources import RowConfig, open_source

_GAPS = re.compile(r"[\W_]+")
_PRIME = np.uint64(0x9E3779B97F4A7C15)
THRESHOLDS = (0.5, 0.8, 0.95)


class _NoTokenizer:
    """sources size their token dtype from a vocabulary; nothing here tokenizes."""

    def get_vocab_size(self) -> int:
        return 1


def normalize(text: str) -> list[str]:
    """the document's words: case, punctuation and spacing do not make a new document."""
    return _GAPS.sub(" ", unicodedata.normalize("NFKC", text).lower()).split()


def text_hash(words: list[str]) -> int:
    return int.from_bytes(hashlib.blake2b(" ".join(words).encode(), digest_size=8).digest(), "little")


class Shingler:
    def __init__(self, width: int):
        self.width = width
        self._words: dict[str, int] = {}

    def _word(self, word: str) -> int:
        h = self._words.get(word)
        if h is None:
            if len(self._words) >= 1 << 20:
                self._words.clear()  # bounded: a corpus has no end of rare words
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
            self._words[word] = h
        return h

    def hashes(self, words: list[str]) -> np.ndarray:
        """one 64-bit hash per window of `width` words (unique, sorted); a short doc is one window."""
        if not words:
            return np.empty(0, dtype=np.uint64)
        h = np.fromiter((self._word(w) for w in words), dtype=np.uint64, count=len(words))
        width = min(self.width, len(h))
        n = len(h) - width + 1
        acc = np.zeros(n, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for j in range(width):
                acc = acc * _PRIME + h[j:j + n]
            # a short doc's one window must not collide with a longer doc's window
            acc ^= np.uint64(width)
        return np.unique(acc)


def open_text(location: str, files: str | None, field: str, block_mb: float):
    spec = {"path": location, "text_field": field}
    if files:
        spec["files"] = files
    source = open_source(spec, RowConfig(1, _NoTokenizer(), 0), block_mb, 1)
    if isinstance(source, TokenSource):
        raise SystemExit(f"{location}: token shards hold no text to compare; point at the raw source")
    return source


def documents(source, fraction: float = 1.0, seed: int = 0, threads: int = 8):
    """the texts of a seeded `fraction` of the source's blocks, a few blocks in flight."""
    blocks = np.arange(len(source.blocks))
    if fraction < 1.0:
        keep = max(1, round(fraction * len(blocks)))
        blocks = np.sort(np.random.default_rng(seed).permutation(len(blocks))[:keep])
    field = source.field
    with ThreadPoolExecutor(threads) as pool:
        pending: deque = deque()
        todo = iter(blocks.tolist())
        try:
            while True:
                while len(pending) < 2 * threads:
                    index = next(todo, None)
                    if index is None:
                        break
                    pending.append(pool.submit(source.records, source.blocks[index]))
                if not pending:
                    return
                for text in pending.popleft().result()[field]:
                    if isinstance(text, str):
                        yield text
        finally:
            for future in pending:
                future.cancel()


class EvalIndex:
    """each eval document's text hash and its `sketch` smallest shingle hashes."""

    def __init__(self, texts, shingler: Shingler, sketch: int, max_docs: int | None = None):
        exact: dict[int, list[int]] = {}
        keys, owners, sizes = [], [], []
        for doc, text in enumerate(texts):
            if max_docs is not None and doc >= max_docs:
                break
            words = normalize(text)
            if words:  # a doc with no words matches nothing
                exact.setdefault(text_hash(words), []).append(doc)
            kept = shingler.hashes(words)[:sketch]  # sorted: the smallest are first
            keys.append(kept)
            owners.append(np.full(len(kept), doc, dtype=np.int32))
            sizes.append(len(kept))
        self.docs = len(sizes)
        self.exact = exact
        self.sizes = np.array(sizes, dtype=np.int64)
        keys = np.concatenate(keys) if keys else np.empty(0, dtype=np.uint64)
        owners = np.concatenate(owners) if owners else np.empty(0, dtype=np.int32)
        order = np.argsort(keys, kind="stable")
        self.keys, self.owners = keys[order], owners[order]
        # per kept shingle: seen anywhere in training. per doc: found exactly,
        # and the most of its shingles one training doc held
        self.seen = np.zeros(len(self.keys), dtype=bool)
        self.found = np.zeros(self.docs, dtype=bool)
        self.best = np.zeros(self.docs, dtype=np.float32)
        self.best_at = np.full(self.docs, -1, dtype=np.int64)

    def add(self, text: str, shingler: Shingler, number: int) -> bool:
        """
        score training document `number` against every eval document. True
        if it became some eval document's closest match.
        """
        words = normalize(text)
        if not words:
            return False
        for doc in self.exact.get(text_hash(words), ()):
            self.found[doc] = True
        hashes = shingler.hashes(words)
        lo = np.searchsorted(self.keys, hashes, side="left")
        hi = np.searchsorted(self.keys, hashes, side="right")
        hit = np.flatnonzero(hi > lo)
        if not len(hit):
            return False
        entries = np.concatenate([np.arange(lo[i], hi[i]) for i in hit])
        self.seen[entries] = True
        docs, counts = np.unique(self.owners[entries], return_counts=True)
        share = counts / self.sizes[docs]
        better = share > self.best[docs]
        self.best[docs[better]] = share[better]
        self.best_at[docs[better]] = number
        return bool(better.any())

    def report(self) -> dict:
        has = self.sizes > 0
        covered = np.zeros(self.docs)
        np.add.at(covered, self.owners, self.seen)
        covered = covered[has] / self.sizes[has]
        internal = sum(len(docs) - 1 for docs in self.exact.values())
        return {
            "eval_docs": self.docs,
            "eval_docs_duplicating_another_eval_doc": internal,
            "exact_duplicates": int(self.found.sum()),
            "near_duplicates": {str(t): int((self.best >= t).sum()) for t in THRESHOLDS},
            "mean_shingles_covered": round(float(covered.mean()), 4) if len(covered) else 0.0,
            "docs_with_any_shingle_covered": int((covered > 0).sum()),
        }


def measure(eval_source, train_source, *, shingle_words: int = 8, sketch: int = 128,
            threshold: float = 0.8, train_fraction: float = 1.0, seed: int = 0,
            max_eval_docs: int | None = None, max_train_docs: int | None = None,
            threads: int = 8, examples: int = 0) -> dict:
    shingler = Shingler(shingle_words)
    index = EvalIndex(documents(eval_source, threads=threads), shingler, sketch, max_eval_docs)
    scanned = 0
    kept: dict[int, str] = {}
    for text in documents(train_source, train_fraction, seed, threads):
        if max_train_docs is not None and scanned >= max_train_docs:
            break
        if index.add(text, shingler, scanned) and examples:
            kept[scanned] = text
            if len(kept) > 64 + 4 * examples:
                # bounded: keep only texts that are still someone's closest match
                kept = {n: t for n, t in kept.items() if n in set(index.best_at.tolist())}
        scanned += 1
    report = index.report()
    near = int((index.best >= threshold).sum())
    report |= {
        "train_docs_scanned": scanned,
        "train_blocks": len(train_source.blocks),
        "train_fraction": train_fraction,
        "complete": train_fraction >= 1.0 and (max_train_docs is None or scanned < max_train_docs),
        "shingle_words": shingle_words, "sketch": sketch, "threshold": threshold,
        "near_duplicates_at_threshold": near,
        "exact_fraction": round(report["exact_duplicates"] / max(1, index.docs), 6),
        "near_fraction": round(near / max(1, index.docs), 6),
    }
    if examples:
        worst = [d for d in np.argsort(-index.best)[:examples] if index.best[d] >= threshold]
        report["examples"] = [
            {"eval_doc": int(d), "share": round(float(index.best[d]), 3),
             "train_doc": int(index.best_at[d]),
             "train_text": kept.get(int(index.best_at[d]), "")[:200]}
            for d in worst
        ]
    return report


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for side in ("eval", "train"):
        p.add_argument(f"--{side}", required=True, help=f"the {side} source's location")
        p.add_argument(f"--{side}-files", default=None, help="glob over its files")
        p.add_argument(f"--{side}-field", default="text", help="its text column")
    p.add_argument("--shingle-words", type=int, default=8)
    p.add_argument("--sketch", type=int, default=128,
                   help="shingle hashes kept per eval document")
    p.add_argument("--threshold", type=float, default=0.8,
                   help="share of an eval document's shingles one training document must hold")
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="scan this share of the training source's blocks")
    p.add_argument("--max-eval-docs", type=int, default=None)
    p.add_argument("--max-train-docs", type=int, default=None)
    p.add_argument("--seed", type=int, default=0, help="which training blocks a fraction reads")
    p.add_argument("--block-mb", type=float, default=16)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--examples", type=int, default=0, help="show this many of the closest matches")
    p.add_argument("--out", default=None, help="also write the report json here")
    args = p.parse_args(argv)
    assert 0 < args.train_fraction <= 1 and 0 < args.threshold <= 1
    assert args.shingle_words >= 1 and args.sketch >= 1

    t0 = time.perf_counter()
    report = measure(
        open_text(args.eval, args.eval_files, args.eval_field, args.block_mb),
        open_text(args.train, args.train_files, args.train_field, args.block_mb),
        shingle_words=args.shingle_words, sketch=args.sketch, threshold=args.threshold,
        train_fraction=args.train_fraction, seed=args.seed, max_eval_docs=args.max_eval_docs,
        max_train_docs=args.max_train_docs, threads=args.threads, examples=args.examples,
    )
    report |= {"eval": args.eval, "train": args.train,
               "seconds": round(time.perf_counter() - t0, 1)}
    n = report["eval_docs"]
    scope = "the whole training source" if report["complete"] else (
        f"a sample ({report['train_docs_scanned']} docs; counts are lower bounds)")
    print(f"{n} eval docs against {scope}:", file=sys.stderr)
    print(f"  exact duplicates           {report['exact_duplicates']:>8} "
          f"({report['exact_fraction']:.2%})", file=sys.stderr)
    print(f"  near duplicates (>= {args.threshold:.2f})   {report['near_duplicates_at_threshold']:>8} "
          f"({report['near_fraction']:.2%})", file=sys.stderr)
    print(f"  mean shingles covered      {report['mean_shingles_covered']:>8.2%}", file=sys.stderr)
    print(json.dumps(report))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    main()
