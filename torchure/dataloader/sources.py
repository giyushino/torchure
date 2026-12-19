"""
raw-data sources for the mixture loader: jsonl and parquet files read by
byte range from local disk or over http, and tokenized as they arrive.
nothing is downloaded ahead of time or written to disk. pre-tokenized token
shards (shards.py) are the other kind, for data you tokenize once and reuse.

every source looks the same to mixture.py:

    source.blocks         block descriptors; a pure function of the files, so
                          identical on every rank
    source.fetch(block)   {key: array}, one row per leading index. runs on a
                          fetch thread, and must be deterministic (resume
                          refetches a block and expects the same rows)
    source.keys           fetch()'s keys
    source.eos_id
    source.window_blocks  a default blocks-per-window, or None for the loader's

kinds, picked from the files at the location:

    *.jsonl               a block is a ~block_mb byte range and owns the lines
                          that START in it: it reads from one byte before its
                          start (to see whether it starts on a line) and past
                          its end until its last line's newline. no index needed
    *.jsonl.zst / .gz     compressed streams don't seek: a block is a whole file
    *.parquet             a block is one row group, fetched with one range read
    index.json + *.bin    pre-tokenized token shards (shards.TokenSource)

text rows: a block's docs are tokenized (the same encode_batch call as
tokenize_shards.py), each followed by eos, concatenated and cut into seq_len
rows. the block's tail (< seq_len tokens) is dropped: ~0.1% of a 16MB block.

caption rows (the source sets image_field; parquet only): one image and one
caption per row, not packed with other rows:

    <|vision_start|> <|image_pad|> x num_image_tokens <|vision_end|> caption eos pad...

labels are ignore_index over the image span and the padding. images are
decoded and resized here, on the fetch threads. jpegs use PIL's draft mode
(downscale by 2/4/8 inside the decoder, before the bicubic resize): ~25%
faster, with pixels slightly different from a full-size decode.
pixel_values stay uint8 (3, S, S); the model normalizes them on the gpu.

conversation rows (the source sets messages_field): chat.py. the row
formatters themselves live in rows.py and chat.py; this file reads blocks.
"""

import fnmatch
import gzip
import hashlib
import io
import json
import os
import urllib.parse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from torchure.dataloader import shards
from torchure.dataloader.chat import FORMATS, ChatRows
from torchure.dataloader.manifest import cached
from torchure.dataloader.rows import CaptionRows, TextRows, tokenize
from torchure.dataloader.shards import Reader, TokenSource

TEXT_EXTS = (".jsonl", ".jsonl.zst", ".jsonl.gz", ".parquet")
CHAT_KEYS = {"format", "chat_template", "whole_conversations", "skip_invalid"}
SPEC_KEYS = {"path", "files", "text_field", "image_field", "window_blocks", "messages_field",
             *CHAT_KEYS}


@dataclass(frozen=True)
class SourceSpec:
    path: str
    # glob over file paths relative to `path`, e.g. "data/train-*.parquet"
    files: str | None = None
    text_field: str = "text"
    image_field: str | None = None
    # ChatML conversations: list of {role, content}; supervise assistant bodies/end markers.
    messages_field: str | None = None
    # blocks per shuffle window for this source; None = the source's default
    window_blocks: int | None = None
    # conversation options (chat.py): the dataset's message schema, a jinja chat
    # template ("tokenizer" or a path), never cutting a conversation across rows,
    # and dropping conversations that cannot be rendered instead of raising
    format: str | None = None
    chat_template: str | None = None
    whole_conversations: bool = False
    skip_invalid: bool = False


def parse_spec(spec: str | dict) -> SourceSpec:
    """a SOURCES value: a location string, or a dict with `path` and options."""
    if isinstance(spec, str):
        return SourceSpec(path=spec)
    assert isinstance(spec, dict) and "path" in spec, f"source {spec!r}: needs a `path`"
    unknown = set(spec) - SPEC_KEYS
    assert not unknown, f"source {spec['path']!r}: unknown keys {sorted(unknown)}"
    assert not (spec.get("messages_field") and spec.get("image_field")), (
        "messages_field and image_field cannot be combined"
    )
    chat = {key for key in CHAT_KEYS if spec.get(key)}
    assert not chat or spec.get("messages_field"), (
        f"source {spec['path']!r}: {sorted(chat)} need messages_field")
    assert spec.get("format") is None or spec["format"] in FORMATS, (
        f"source {spec['path']!r}: format {spec['format']!r} is not one of {sorted(FORMATS)}")
    return SourceSpec(**spec)


def spec_identity(spec: SourceSpec) -> dict:
    """asdict without unset conversation options: identities predate them."""
    return {key: value for key, value in asdict(spec).items() if key not in CHAT_KEYS or value}


@dataclass(frozen=True)
class Vision:
    """what a vlm needs from caption rows."""
    image_size: int
    num_image_tokens: int


@dataclass(frozen=True)
class RowConfig:
    """how a raw source turns docs into rows; shared by every source of a loader."""
    seq_len: int
    tokenizer: object  # tokenizers.Tokenizer
    eos_id: int
    pad_id: int | None = None
    ignore_index: int = -100
    vision: Vision | None = None


def _ext(path: str) -> str | None:
    return next((e for e in TEXT_EXTS if path.endswith(e)), None)


def list_files(reader: Reader, cache_dir: str | None = None) -> list[tuple[str, int]]:
    """(path relative to the location, size in bytes) of every file, sorted."""
    if reader.immutable():
        # a commit's tree never changes: one process lists, the rest read
        listing = cached("listing", {"base": reader.base},
                         lambda: json.dumps(_list_files(reader)).encode(), cache_dir)
        return [(path, size) for path, size in json.loads(listing)]
    return _list_files(reader)


def _list_files(reader: Reader) -> list[tuple[str, int]]:
    if not reader.http:
        out = []
        for root, dirs, names in os.walk(reader.base):
            dirs.sort()
            for name in names:
                full = os.path.join(root, name)
                out.append((os.path.relpath(full, reader.base), os.path.getsize(full)))
        return sorted(out)
    prefix = shards.HUB + "/datasets/"
    assert reader.base.startswith(prefix), (
        f"{reader.base}: can't list files over plain http. point at one file, a "
        "token-shard directory (index.json), or an hf://datasets/ location"
    )
    # .../datasets/<org>/<name>/resolve/<rev>[/<subdir>]
    org, name, _, rev, *sub = reader.base[len(prefix):].split("/")
    subdir = "/".join(sub)
    url = (f"{shards.HUB}/api/datasets/{org}/{name}/tree/{rev}/{subdir}"
           "?recursive=true").replace("//?", "/?")
    out = []
    while url:
        body, headers = reader.get(url)
        for entry in json.loads(body):
            if entry["type"] == "file":
                path = entry["path"]
                out.append((path[len(subdir) + 1:] if subdir else path, entry["size"]))
        # the hub pages listings: Link: <url>; rel="next"
        url = None
        for part in headers.get("Link", "").split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return sorted(out)


def pin_location(location: str) -> str:
    if location.startswith("hf://datasets/"):
        # Resolve moving branches once before listing or reading any files.
        # The resulting immutable URL is also part of the replay fingerprint.
        from huggingface_hub import HfApi
        org, name, *sub = location[len("hf://datasets/"):].split("/")
        name, _, revision = name.partition("@")
        revision = revision or "main"
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            revision = HfApi().dataset_info(f"{org}/{name}", revision=revision).sha
        location = f"hf://datasets/{org}/{name}@{revision}"
        if sub:
            location += "/" + "/".join(sub)
    return location


def _read_index(reader: Reader) -> bytes:
    """index.json's bytes; empty if the location has none."""
    try:
        return reader.read("index.json")
    except FileNotFoundError:
        return b""


def open_source(spec: str | dict, rows: RowConfig, block_mb: float, min_blocks: int,
                tokenizer_name: str | None = None, cache_dir: str | None = None):
    """
    the source at spec's location: token shards if it holds an index.json, else raw files.
    cache_dir: where shared startup metadata is kept (manifest.py); None = its default.
    """
    spec = parse_spec(spec)
    location = pin_location(spec.path)
    single = _ext(location)
    if single is not None:
        # one file: read it relative to its directory
        if location.startswith("hf://"):
            location, _, name = location.rpartition("/")
        else:
            parsed = urllib.parse.urlsplit(location)
            head, _, name = parsed.path.rpartition("/")
            location = urllib.parse.urlunsplit(parsed._replace(path=head)) if parsed.scheme \
                else (os.path.dirname(location) or ".")
        files = None
    reader = Reader(location)

    if single is None:
        index = None
        if reader.immutable():
            index = cached("index", {"base": reader.base}, lambda: _read_index(reader), cache_dir)
        elif reader.http:
            index = _read_index(reader)
        elif os.path.isfile(os.path.join(reader.base, "index.json")):
            index = reader.read("index.json")
        if index:
            assert spec.image_field is None, f"{spec.path}: token shards have no images"
            assert spec.messages_field is None, f"{spec.path}: token shards have no messages"
            src = TokenSource(location, rows.seq_len, block_mb, min_blocks=min_blocks,
                              index=index)
            assert tokenizer_name is None or src.tokenizer == tokenizer_name, (
                f"source {spec.path!r} was tokenized with {src.tokenizer!r}, "
                f"the config's tokenizer is {tokenizer_name!r}"
            )
            src.window_blocks = spec.window_blocks
            return src
        files = [(p, n) for p, n in list_files(reader, cache_dir) if _ext(p) is not None]
        if spec.files is not None:
            files = [(p, n) for p, n in files if fnmatch.fnmatch(p, spec.files)]
    else:
        files = [(name, reader.size(name))]
    assert files, f"{spec.path}: no {'/'.join(TEXT_EXTS)} files" + (
        f" matching {spec.files!r}" if spec.files else "")
    kinds = {_ext(p) for p, _ in files}
    assert len(kinds) == 1, f"{spec.path}: mixed file kinds {sorted(kinds)}; use `files` to pick"
    kind = kinds.pop()
    if spec.image_field is not None:
        assert kind == ".parquet", f"{spec.path}: image sources must be parquet"
        assert rows.vision is not None, (
            f"{spec.path} sets image_field, but the model has no vision tower"
        )
    cls = {".jsonl": JsonlSource, ".parquet": ParquetSource}.get(kind, CompressedJsonlSource)
    return cls(reader, files, spec, rows, block_mb, min_blocks, tokenizer_name, cache_dir)


def source_manifest(source) -> dict:
    """Describe row identity and block geometry without reading the corpus.

    Hub URLs are pinned by open_source. Local files include size and mtime;
    plain HTTP sources require immutable URLs/manifests for exact replay.
    This is a metadata fingerprint, not a checksum of every corpus byte.
    """
    files = []
    for path in source.files:
        item = {"path": path}
        if not source.reader.http:
            stat = os.stat(source.reader.local_path(path))
            item.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        files.append(item)
    description = {
        "kind": type(source).__name__,
        "location": source.reader.base if source.reader.http else os.path.abspath(source.reader.base),
        "files": files,
        "blocks": [asdict(block) for block in source.blocks],
        "seq_len": source.seq_len,
        "eos_id": source.eos_id,
    }
    if isinstance(source, TokenSource):
        description["index"] = source.index
    else:
        description.update(
            sizes=source.sizes, text_field=source.spec.text_field,
            image_field=source.spec.image_field, pad_id=source.rows.pad_id,
            messages_field=source.spec.messages_field,
            ignore_index=source.rows.ignore_index,
            vision=asdict(source.rows.vision) if source.rows.vision else None,
            **source.formatter.fingerprint(),
        )
    encoded = json.dumps(description, sort_keys=True, separators=(",", ":")).encode()
    # Keep file identity in launch manifests; avoid copying all block descriptors.
    return {
        "fingerprint": hashlib.sha256(encoded).hexdigest(),
        "location": description["location"],
        "kind": description["kind"],
        "files": files,
        "num_blocks": len(source.blocks),
    }


# raw sources


@dataclass(frozen=True)
class ByteRange:
    file: int
    start: int
    end: int


@dataclass(frozen=True)
class WholeFile:
    file: int


@dataclass(frozen=True)
class RowGroup:
    file: int
    group: int


class RawSource:
    """
    base of the raw kinds. a subclass sets self.blocks and implements
    records(block) -> {field: list}; this class turns the records into text
    rows or caption rows.
    """
    window_blocks: int | None = None

    def __init__(self, reader: Reader, files: list[tuple[str, int]], spec: SourceSpec,
                 rows: RowConfig, block_mb: float, min_blocks: int,
                 tokenizer_name: str | None = None, cache_dir: str | None = None):
        self.reader = reader
        self.cache_dir = cache_dir
        self.location = spec.path
        self.files = [p for p, _ in files]
        self.sizes = [n for _, n in files]
        self.spec = spec
        self.field = spec.messages_field or spec.text_field
        self.rows = rows
        self.seq_len = rows.seq_len
        self.eos_id = rows.eos_id
        if spec.window_blocks is not None:
            self.window_blocks = spec.window_blocks
        self.images = spec.image_field is not None
        vocab = rows.tokenizer.get_vocab_size()
        self.dtype = np.uint16 if vocab <= 2**16 else np.uint32
        if self.images:
            self.formatter = CaptionRows(rows, spec, self.dtype)
        elif spec.messages_field:
            self.formatter = ChatRows(rows, spec, self.dtype, tokenizer_name)
        else:
            self.formatter = TextRows(rows, spec, self.dtype)
        self.keys = self.formatter.keys
        self.blocks = self._make_blocks(block_mb, min_blocks)
        assert len(self.blocks) >= min_blocks, (
            f"{self.location}: {len(self.blocks)} blocks, fewer than the {min_blocks} "
            "dp ranks that each need one"
        )

    def _make_blocks(self, block_mb: float, min_blocks: int) -> list:
        raise NotImplementedError

    def _files_identity(self) -> dict | None:
        """
        what pins these files' bytes, for caching metadata read from them
        (manifest.py): a hub commit, or local size + mtime. None over plain
        http, where nothing does.
        """
        if self.reader.immutable():
            return {"base": self.reader.base, "files": list(zip(self.files, self.sizes, strict=True))}
        if self.reader.http:
            return None
        stats = [os.stat(self.reader.local_path(path)) for path in self.files]
        return {"base": os.path.abspath(self.reader.base),
                "files": [(path, st.st_size, st.st_mtime_ns)
                          for path, st in zip(self.files, stats, strict=True)]}

    def records(self, block) -> dict[str, list]:
        """the block's fields, in file order."""
        raise NotImplementedError

    def fetch(self, block) -> dict[str, np.ndarray]:
        return self.formatter.rows(self.records(block))

    def tokenize(self, texts: list[str]) -> np.ndarray:
        """docs -> one flat token array, each doc followed by eos."""
        return tokenize(self.rows.tokenizer, texts, self.eos_id, self.dtype)


class ByteRanges:
    """Index small replay ranges without allocating one object per corpus block."""

    def __init__(self, sizes, size):
        self.sizes, self.size = sizes, size
        self.ends = np.cumsum([(n + size - 1) // size for n in sizes]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, i):
        f = bisect_right(self.ends, i)
        start = (i - (self.ends[f - 1] if f else 0)) * self.size
        return ByteRange(f, start, min(start + self.size, self.sizes[f]))


class JsonlSource(RawSource):
    """byte-range blocks over uncompressed jsonl."""

    def _make_blocks(self, block_mb: float, min_blocks: int) -> list[ByteRange] | ByteRanges:
        size = max(4096, int(block_mb * 2**20))
        if min_blocks == 0:  # replay has no per-rank block requirement
            return ByteRanges(self.sizes, size)
        while True:
            blocks = [ByteRange(f, start, min(start + size, n))
                      for f, n in enumerate(self.sizes) for start in range(0, n, size)]
            if len(blocks) >= min_blocks or size == 4096:
                return blocks
            size = max(4096, size // 2)

    def lines(self, block: ByteRange) -> bytes:
        """the lines that start in [start, end), newline-terminated (bar a file's last)."""
        path, size = self.files[block.file], self.sizes[block.file]
        lo = max(0, block.start - 1)
        data = self.reader.read(path, lo, block.end - lo)
        if block.start > 0:
            # data[0] is the byte before the block: a line starts after the first newline
            cut = data.find(b"\n")
            if cut < 0:
                return b""  # inside one long line that an earlier block owns
            data = data[cut + 1:]
        if not data:
            return b""
        # finish the last line, which may run past the block
        pos, step, tail = block.end, 1 << 16, []
        while not data.endswith(b"\n") and not (tail and tail[-1].endswith(b"\n")) and pos < size:
            chunk = self.reader.read(path, pos, min(step, size - pos))
            cut = chunk.find(b"\n")
            tail.append(chunk if cut < 0 else chunk[:cut + 1])
            pos += len(chunk)
            step = min(step * 2, 1 << 24)
        return data + b"".join(tail)

    def records(self, block: ByteRange) -> dict[str, list]:
        field = self.field
        return {field: [json.loads(line)[field] for line in self.lines(block).splitlines()
                        if line.strip()]}


class CompressedJsonlSource(RawSource):
    """whole-file blocks over .jsonl.zst / .jsonl.gz."""
    # a whole compressed file is one block (tens of MB), so one per window
    window_blocks = 1

    def _make_blocks(self, block_mb: float, min_blocks: int) -> list[WholeFile]:
        return [WholeFile(f) for f in range(len(self.files))]

    def records(self, block: WholeFile) -> dict[str, list]:
        path = self.files[block.file]
        data = self.reader.read(path)
        if path.endswith(".zst"):
            try:
                from compression import zstd  # stdlib, python 3.14
            except ImportError:
                from backports import zstd
            data = zstd.decompress(data)
        else:
            data = gzip.decompress(data)
        field = self.field
        return {field: [json.loads(line)[field] for line in data.splitlines() if line.strip()]}


class _SpanFile(io.RawIOBase):
    """
    a read-only file of known size for pyarrow: reads inside a preloaded span
    come from memory, anything else is a range read.
    """

    def __init__(self, reader: Reader, path: str, size: int, spans: list[tuple[int, bytes]]):
        self.reader, self.path, self._size, self.spans = reader, path, size, spans
        self.pos = 0
        self.misses = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self._size}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self._size - self.pos)
        if n <= 0:
            return 0
        for start, data in self.spans:
            if start <= self.pos and self.pos + n <= start + len(data):
                buf[:n] = data[self.pos - start:self.pos - start + n]
                break
        else:
            self.misses += 1
            buf[:n] = self.reader.read(self.path, self.pos, n)
        self.pos += n
        return n


class ParquetSource(RawSource):
    """row-group blocks over parquet; each file's footer is read once, at startup."""

    def _make_blocks(self, block_mb: float, min_blocks: int) -> list[RowGroup]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        def footer(f: int) -> bytes:
            """the file's end: thrift metadata, its 4-byte length, the magic."""
            path, size = self.files[f], self.sizes[f]
            tail = self.reader.read(path, max(0, size - (1 << 16)), min(size, 1 << 16))
            need = int.from_bytes(tail[-8:-4], "little") + 8
            assert tail[-4:] == b"PAR1" and need <= size, f"{self.location}/{path}: not parquet"
            if need > len(tail):
                return self.reader.read(path, size - need, need)
            return tail[-need:]

        def footers() -> bytes:
            with ThreadPoolExecutor(32) as pool:
                tails = list(pool.map(footer, range(len(self.files))))
            head = json.dumps([len(t) for t in tails]).encode()
            return head + b"\n" + b"".join(tails)

        identity = self._files_identity()
        blob = footers() if identity is None else cached(
            "parquet-footers", identity, footers, self.cache_dir)
        head, _, body = blob.partition(b"\n")
        self.meta, end = [], 0
        for n in json.loads(head):
            # magic + footer is a parquet metadata-only file
            self.meta.append(pq.read_metadata(pa.BufferReader(b"PAR1" + body[end:end + n])))
            end += n
        self.fields = [self.field] + ([self.spec.image_field] if self.images else [])
        for path, meta in zip(self.files, self.meta, strict=True):
            names = set(meta.schema.to_arrow_schema().names)
            missing = [f for f in self.fields if f not in names]
            assert not missing, f"{self.location}/{path}: no column(s) {missing}; has {sorted(names)}"
        return [RowGroup(f, g) for f, meta in enumerate(self.meta)
                for g in range(meta.num_row_groups) if meta.row_group(g).num_rows > 0]

    def _span(self, block: RowGroup) -> tuple[int, int]:
        """byte range covering the row group's chunks of the fields we read."""
        rg = self.meta[block.file].row_group(block.group)
        lo, hi = None, 0
        for j in range(rg.num_columns):
            col = rg.column(j)
            if col.path_in_schema.split(".")[0] not in self.fields:
                continue
            start = col.data_page_offset
            if col.has_dictionary_page and col.dictionary_page_offset:
                start = min(start, col.dictionary_page_offset)
            lo = start if lo is None else min(lo, start)
            hi = max(hi, start + col.total_compressed_size)
        return lo, hi

    def records(self, block: RowGroup) -> dict[str, list]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        path, size = self.files[block.file], self.sizes[block.file]
        lo, hi = self._span(block)
        f = _SpanFile(self.reader, path, size, [(lo, self.reader.read(path, lo, hi - lo))])
        table = pq.ParquetFile(f, metadata=self.meta[block.file]).read_row_group(
            block.group, columns=self.fields
        )
        out = {self.field: table.column(self.field).to_pylist()}
        if self.images:
            col = table.column(self.spec.image_field).combine_chunks()
            # hf's Image feature is a struct {bytes, path}; a plain binary column also works
            if pa.types.is_struct(col.type):
                col = col.field("bytes")
            out[self.spec.image_field] = col.to_pylist()
        return out
