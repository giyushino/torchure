"""
row formatters: turn a block's records into training rows. a raw source
(sources.py) reads files and blocks; its formatter decides what a row is.

    formatter.keys           the arrays rows() returns
    formatter.rows(records)  {key: array}, one row per leading index
    formatter.fingerprint()  extra replay-manifest entries; {} keeps old fingerprints

text rows are below, caption rows too; conversations are in chat.py.
"""

import io

import numpy as np


def tokenize(tokenizer, texts: list[str], eos_id: int, dtype) -> np.ndarray:
    """docs -> one flat token array, each doc followed by eos."""
    encodings = tokenizer.encode_batch(texts)
    lengths = np.fromiter((len(e) + 1 for e in encodings), np.int64, len(encodings))
    flat = np.empty(int(lengths.sum()), dtype=dtype)
    end = 0
    for enc, n in zip(encodings, lengths, strict=True):
        flat[end:end + n - 1] = enc.ids
        end += n
        flat[end - 1] = eos_id
    return flat


class TextRows:
    """docs, each followed by eos, concatenated and cut into seq_len rows."""
    keys = ("input_ids",)

    def __init__(self, rows, spec, dtype):
        self.cfg, self.field, self.dtype = rows, spec.text_field, dtype

    def fingerprint(self) -> dict:
        return {}

    def pack(self, texts: list[str]) -> np.ndarray:
        flat = tokenize(self.cfg.tokenizer, texts, self.cfg.eos_id, self.dtype)
        n = len(flat) // self.cfg.seq_len
        return flat[:n * self.cfg.seq_len].reshape(n, self.cfg.seq_len)

    def rows(self, records: dict[str, list]) -> dict[str, np.ndarray]:
        return {"input_ids": self.pack(records[self.field])}


class CaptionRows:
    """one image and one caption per row, not packed with other rows."""
    keys = ("input_ids", "labels", "pixel_values")

    def __init__(self, rows, spec, dtype):
        self.cfg, self.text_field, self.image_field = rows, spec.text_field, spec.image_field
        tok = rows.tokenizer

        def token(text: str) -> int:
            id_ = tok.token_to_id(text)
            assert id_ is not None, f"{text!r} not in the tokenizer vocab"
            return id_

        assert rows.pad_id is not None, "caption rows need a pad token"
        self.prefix = [token("<|vision_start|>"),
                       *[token("<|image_pad|>")] * rows.vision.num_image_tokens,
                       token("<|vision_end|>")]
        assert rows.seq_len > len(self.prefix), (
            f"seq_len {rows.seq_len} leaves no room for a caption after "
            f"{len(self.prefix)} image tokens"
        )

    def fingerprint(self) -> dict:
        return {}

    def rows(self, records: dict[str, list]) -> dict[str, np.ndarray]:
        from PIL import Image

        captions, images = records[self.text_field], records[self.image_field]
        rows = self.cfg
        n, L, P = len(captions), rows.seq_len, len(self.prefix)
        ids = np.full((n, L), rows.pad_id, dtype=np.int32)
        labels = np.full((n, L), rows.ignore_index, dtype=np.int32)
        encodings = rows.tokenizer.encode_batch(captions, add_special_tokens=False)
        for i, enc in enumerate(encodings):
            seq = (self.prefix + enc.ids + [rows.eos_id])[:L]
            ids[i, :len(seq)] = seq
            labels[i, P:len(seq)] = seq[P:]
        S = rows.vision.image_size
        pixels = np.empty((n, 3, S, S), dtype=np.uint8)
        for i, data in enumerate(images):
            image = Image.open(io.BytesIO(data))
            image.draft("RGB", (S, S))  # jpeg only; a no-op otherwise
            image = image.convert("RGB").resize((S, S), Image.Resampling.BICUBIC)
            pixels[i] = np.asarray(image).transpose(2, 0, 1)
        return {"input_ids": ids, "labels": labels, "pixel_values": pixels}
