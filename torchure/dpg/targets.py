"""
differentiable target metrics J(theta_M) for dataset policy gradients.

all targets follow the higher-is-better convention from the paper:
  - val_language_modeling : negative cross-entropy on a validation token batch
  - l2_norm               : negative L2 norm of lm_head.weight
  - sixseven              : match the 6x7 '67' binary pattern in lm_head delta
  - weight_pattern        : match an arbitrary 2D +/-1 pattern (.npy or tensor)
                            in lm_head delta (e.g. the paper's QR code target)

each target takes `(params, buffers, model[, batch])` and returns either a
differentiable scalar tensor or `(scalar, extra_metrics_dict)`.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torchure.dpg.metagrad import lm_head_param_key, weighted_lm_loss
from torchure.dpg.optim import ParamDict

# the 6x7 binary target from the paper's `67` experiments
TARGET_67 = torch.tensor(
    [
        [1, 1, 1, 1, -1, -1, -1],
        [-1, -1, -1, 1, 1, 1, -1],
        [-1, 1, 1, 1, 1, 1, -1],
        [-1, -1, -1, 1, 1, 1, -1],
        [-1, 1, -1, 1, 1, 1, -1],
        [-1, -1, -1, 1, 1, 1, 1],
    ],
    dtype=torch.float32,
)


class ValLMTarget:
    """negative validation cross-entropy loss (higher = lower perplexity)."""

    def __init__(
        self,
        pad_token_id: int | None = None,
        *,
        ignore_index: int = -100,
        normalize_by_valid: bool = False,
    ):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.normalize_by_valid = normalize_by_valid

    def __call__(
        self,
        params: ParamDict,
        buffers: dict[str, torch.Tensor],
        model: nn.Module,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        device = next(iter(params.values())).device
        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        loss = weighted_lm_loss(
            model,
            params,
            buffers,
            ids,
            labels,
            weights=None,
            pad_token_id=self.pad_token_id,
            ignore_index=self.ignore_index,
            normalize_by_valid=self.normalize_by_valid,
            reduce=True,
        )
        return -loss


class L2NormTarget:
    """negative L2 norm of lm_head.weight (higher = smaller norm)."""

    def __call__(
        self,
        params: ParamDict,
        buffers: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del buffers
        key = lm_head_param_key(model, params)
        norm = torch.linalg.vector_norm(params[key])
        return -norm, {"lm_head_norm": float(norm.detach().item())}


class WeightPatternTarget:
    """
    encode a 2D +/-1 pattern into a slice of `lm_head.weight - init_lm_head`.

    maximizes `-mean(log(1 + exp(-strength * S * delta)))`, matching the
    paper's `sixseven` and `rick_roll` (QR code) targets.
    """

    def __init__(
        self,
        pattern: torch.Tensor,
        init_lm_head: torch.Tensor,
        *,
        row: int = 0,
        col: int = 0,
        strength: float = 20.0,
    ):
        assert pattern.ndim == 2, f"expected 2D pattern, got shape {tuple(pattern.shape)}"
        self.pattern = pattern.detach().to(torch.float32)
        self.init_lm_head = init_lm_head.detach().to(torch.float32)
        self.row = row
        self.col = col
        self.strength = strength

    def __call__(
        self,
        params: ParamDict,
        buffers: dict[str, torch.Tensor],
        model: nn.Module,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        del buffers
        key = lm_head_param_key(model, params)
        w = params[key]
        h, width = self.pattern.shape
        r = max(0, min(self.row, w.shape[0] - h))
        c = max(0, min(self.col, w.shape[1] - width))

        patch = w[r : r + h, c : c + width]
        init_patch = self.init_lm_head[r : r + h, c : c + width].to(
            device=w.device, dtype=w.dtype
        )
        sign_target = self.pattern.to(device=w.device, dtype=w.dtype)

        diff = patch - init_patch
        # softplus(-strength * S * diff) == log(1 + exp(-strength * S * diff)), stable
        loss = torch.nn.functional.softplus(-self.strength * sign_target * diff).mean()
        with torch.no_grad():
            acc = float((torch.sign(diff) == sign_target).float().mean().item())
        return -loss, {"pixel_accuracy": acc}


def make_val_batches(
    sequences: list[list[int]],
    seq_len: int,
    microbatch_size: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> list[dict[str, torch.Tensor]]:
    """pack tokenized validation sequences into fixed-length (input_ids, labels) batches."""
    assert sequences, "validation sequences must be non-empty"
    all_ids: list[list[int]] = []
    all_labels: list[list[int]] = []
    for toks in sequences:
        # shift next-token labels: input = toks[:-1], label = toks[1:]
        if len(toks) < 2:
            ids = [pad_token_id] * seq_len
            lbl = [ignore_index] * seq_len
        else:
            inp = toks[:seq_len]
            lab = toks[1 : seq_len + 1]
            if len(lab) < len(inp):
                lab = lab + [ignore_index] * (len(inp) - len(lab))
            pad_n = seq_len - len(inp)
            ids = inp + [pad_token_id] * pad_n
            lbl = lab + [ignore_index] * pad_n
        all_ids.append(ids)
        all_labels.append(lbl)

    ids_t = torch.tensor(all_ids, dtype=torch.long)
    lbl_t = torch.tensor(all_labels, dtype=torch.long)
    batches = []
    for i in range(0, len(sequences), microbatch_size):
        batches.append({
            "input_ids": ids_t[i : i + microbatch_size],
            "labels": lbl_t[i : i + microbatch_size],
        })
    return batches


def load_pattern(pattern_path: str | Path) -> torch.Tensor:
    arr = np.load(pattern_path)
    t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
    # map {0, 1} masks to {-1, +1} if needed
    if t.min().item() >= 0.0:
        t = t * 2.0 - 1.0
    return t


def build_target(
    target_cfg: dict,
    model: nn.Module,
    init_params: ParamDict,
    tokenizer=None,
    pad_token_id: int | None = None,
) -> tuple[ValLMTarget | L2NormTarget | WeightPatternTarget, list[dict[str, torch.Tensor]] | None]:
    """build `(target_fn, target_batches)` from a config's `target` section."""
    kind = target_cfg["type"]
    if kind == "l2_norm":
        return L2NormTarget(), None
    if kind == "sixseven":
        key = lm_head_param_key(model, init_params)
        return (
            WeightPatternTarget(
                TARGET_67,
                init_params[key],
                row=int(target_cfg.get("row", 0)),
                col=int(target_cfg.get("col", 0)),
                strength=float(target_cfg.get("strength", 20.0)),
            ),
            None,
        )
    if kind == "weight_pattern":
        key = lm_head_param_key(model, init_params)
        pattern = load_pattern(target_cfg["pattern_path"])
        return (
            WeightPatternTarget(
                pattern,
                init_params[key],
                row=int(target_cfg.get("row", 0)),
                col=int(target_cfg.get("col", 0)),
                strength=float(target_cfg.get("strength", 20.0)),
            ),
            None,
        )
    if kind == "val_language_modeling":
        seq_len = int(target_cfg.get("seq_len", 128))
        mb = int(target_cfg.get("microbatch_size", 8))
        max_examples = target_cfg.get("max_examples")
        pad_id = 0 if pad_token_id is None else pad_token_id
        assert tokenizer is not None, "val_language_modeling target requires a tokenizer"

        if target_cfg.get("source") is not None:
            # stream from any torchure source (hf://datasets/..., jsonl.zst, parquet, token shards)
            from torchure.dataloader.sources import RowConfig, open_source

            eos_id = int(target_cfg.get("eos_token_id", pad_id))
            if isinstance(target_cfg.get("eos_token"), str):
                tid = tokenizer.token_to_id(target_cfg["eos_token"])
                assert tid is not None, f"eos_token {target_cfg['eos_token']!r} not in vocab"
                eos_id = int(tid)
            src = open_source(
                target_cfg["source"],
                RowConfig(seq_len=seq_len + 1, tokenizer=tokenizer, eos_id=eos_id),
                block_mb=float(target_cfg.get("block_mb", 2.0)),
                min_blocks=1,
            )
            block_idx = int(target_cfg.get("block_index", -1))
            rows = src.fetch(src.blocks[block_idx])["input_ids"]
            n_take = len(rows) if max_examples is None else min(len(rows), int(max_examples))
            tok_t = torch.from_numpy(rows[:n_take].astype(np.int64, copy=False))
            ids_t, lbl_t = tok_t[:, :-1].contiguous(), tok_t[:, 1:].contiguous()
            batches = [
                {"input_ids": ids_t[i : i + mb], "labels": lbl_t[i : i + mb]}
                for i in range(0, n_take, mb)
            ]
            return ValLMTarget(pad_token_id=pad_token_id), batches

        from torchure.dpg.prompts import load_text_lines

        texts = load_text_lines(
            target_cfg["data_path"],
            text_field=target_cfg.get("text_field", "text"),
            max_rows=max_examples,
        )
        seqs = [tokenizer.encode(t, add_special_tokens=False).ids for t in texts]
        if target_cfg.get("pack", False):
            # as the trainer's eval sees text: documents joined by eos, cut into
            # full rows (the final partial row dropped). one-doc-per-row padding
            # instead keeps only each document's first seq_len tokens
            eos_tok = target_cfg.get("eos_token")
            assert isinstance(eos_tok, str), "target.pack needs target.eos_token"
            eos_id = tokenizer.token_to_id(eos_tok)
            assert eos_id is not None, f"eos_token {eos_tok!r} not in vocab"
            stream = [t for seq in seqs for t in (*seq, eos_id)]
            rows = len(stream) // (seq_len + 1)
            assert rows > 0, "target.pack: fewer tokens than one row"
            tok_t = torch.tensor(stream[: rows * (seq_len + 1)], dtype=torch.long).view(rows, seq_len + 1)
            ids_t, lbl_t = tok_t[:, :-1].contiguous(), tok_t[:, 1:].contiguous()
            batches = [
                {"input_ids": ids_t[i : i + mb], "labels": lbl_t[i : i + mb]}
                for i in range(0, rows, mb)
            ]
        else:
            batches = make_val_batches(seqs, seq_len=seq_len, microbatch_size=mb, pad_token_id=pad_id)
        return ValLMTarget(pad_token_id=pad_token_id), batches

    raise ValueError(
        f"unknown target type {kind!r}; expected one of "
        "'l2_norm', 'sixseven', 'weight_pattern', 'val_language_modeling'"
    )
