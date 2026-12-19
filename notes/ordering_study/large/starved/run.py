import argparse
import copy
import json
import math
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.models.llama3.llama3 import Llama3

ROOT = Path("starved/out")
SEQ = 4096
MICRO = 8
BATCH = 16
# Millions of unique tokens, epochs, peak LR, peak WD, epochs per q0 cycle.
RUNS = {
    "base50": (50, 1, 0.003, 0.1, 0),
    "base25": (25, 1, 0.003, 0.1, 0),
    "repeat50": (50, 8, 0.001, 0.1, 0),
    "repeat25": (25, 8, 0.001, 0.1, 0),
    "reg25": (25, 16, 0.003, 1.6, 0),
    "reg50": (50, 16, 0.003, 1.6, 0),
    "chain25": (25, 16, 0.001, 0.8, 4),
}


def windows(data, seed):
    # Shuffle whole documents, then pack. EOS before the first doc lets
    # every real token serve as a target, including the first one.
    ends = np.flatnonzero(data == 2) + 1
    assert ends[-1] == len(data)
    docs = np.split(data, ends[:-1])
    np.random.default_rng(seed).shuffle(docs)
    count = math.ceil(len(data) / SEQ)
    stream = np.full(count * SEQ + 1, 2, dtype=np.int32)
    np.concatenate(docs, out=stream[1 : len(data) + 1])
    x = torch.from_numpy(stream[:-1]).view(count, SEQ)
    y = torch.from_numpy(stream[1:].astype(np.int64))
    y[len(data) :] = -100
    return x, y.view(count, SEQ)


def save(model, path):
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)


def loss(model, x, y, teacher=None):
    with torch.autocast("cuda", torch.bfloat16):
        h = model(x, return_final_hidden=True)
        if teacher is None:
            return fused_linear_cross_entropy(h, model.lm_head.weight, y, chunk_size=4096)
        with torch.no_grad():
            target = teacher(x, return_final_hidden=True)
        # Chunk the soft targets so no whole-batch FP32 logits are needed.
        total = 0
        for a, b, labels in zip(h, target, y, strict=True):
            logits = model.lm_head(a).float()
            probs = (teacher.lm_head(b).float() / 1.2).softmax(-1)
            soft = F.cross_entropy(logits / 1.2, probs, reduction="none")
            hard = F.cross_entropy(logits, labels, reduction="sum")
            total = total + 0.55 * hard + 0.45 * 1.2**2 * (soft * (labels != -100)).sum()
        return total / (y != -100).sum()


@torch.no_grad()
def evaluate(model, split):
    data = torch.tensor(np.load(ROOT / f"{split}.npy"), device="cuda", dtype=torch.long)
    scores = []
    for batch in data.unfold(0, SEQ + 1, SEQ).split(MICRO):
        scores.append(loss(model, batch[:, :-1], batch[:, 1:]))
    return torch.stack(scores).mean().item()


def nearest(target, seed):
    reference = json.loads((ROOT / f"{target}-{seed}/result.json").read_text())["dev"]
    candidates = []
    directory = ROOT / f"reg25-{seed}"
    rows = (directory / "events.jsonl").read_text().splitlines()
    for row in map(json.loads, rows):
        if row.get("stage") == "dev":
            path = directory / f"epoch{row['epoch']}.pt"
            if path.exists():
                candidates.append(
                    (abs(row["dev"] - reference), "reg25", row["epoch"], row["dev"], path)
                )
    return min(candidates)


class EventLog:
    def __init__(self, folder, name, seed, flush_steps):
        if flush_steps < 1:
            raise ValueError("flush_steps must be positive")
        self.path = folder / "events.jsonl"
        self.name = name
        self.seed = seed
        self.flush_steps = flush_steps
        self.rows = []
        self.scalars = []

    def __call__(self, **row):
        is_step = "loss" in row
        if is_step:
            self.scalars.extend((row.pop("loss").detach(), row.pop("grad_norm").detach()))
        self.rows.append(dict(run=self.name, seed=self.seed, time=time.time(), **row))
        if is_step and len(self.rows) < self.flush_steps:
            return
        # Evaluation and checkpoint events always flush prior steps in order.
        self.flush()

    def flush(self):
        if not self.rows:
            return
        if self.scalars:
            pairs = torch.stack(self.scalars).view(-1, 2).cpu().tolist()
            for row, (loss, norm) in zip(self.rows[: len(pairs)], pairs, strict=True):
                row.update(loss=loss, grad_norm=norm)
        lines = "\n".join(json.dumps(row, allow_nan=False) for row in self.rows)
        with self.path.open("a") as f:
            print(lines, file=f)
        self.rows.clear()
        self.scalars.clear()
        print(lines, flush=True)

    def close(self):
        self.flush()


def train(name, seed, flush_steps=50):
    folder = ROOT / f"{name}-{seed}"
    folder.mkdir(exist_ok=True)
    if (folder / "result.json").exists():
        return
    with closing(EventLog(folder, name, seed, flush_steps)) as log:
        run_experiment(name, seed, folder, log)


def run_experiment(name, seed, folder, log):
    matched = name.startswith("match-")
    if matched:
        gap, source, epoch, dev, checkpoint = nearest(name.removeprefix("match-"), seed)
        (folder / "best.pt").unlink(missing_ok=True)
        (folder / "best.pt").hardlink_to(checkpoint)
    else:
        source = name
    size, epochs, peak, decay, cycle = RUNS[source]

    torch.manual_seed(seed)
    with torch.device("cuda"):
        model = Llama3(
            num_layers=18,
            num_heads=16,
            num_kv_heads=16,
            emb_dim=1024,
            ffn_dim=2816,
            vocab_size=32000,
            rope_base=10000,
        )
        model.init_weights()
    log(params=sum(p.numel() for p in model.parameters()), config=RUNS[source], source=source)
    teacher = copy.deepcopy(model).requires_grad_(False) if cycle and not matched else None
    for net in [model, teacher]:
        if net is not None:
            for block in net.blocks:
                block.compile(dynamic=False)

    def measure(tokens):
        metrics = {
            "tokens": tokens,
            "web": evaluate(model, "test"),
            "math": evaluate(model, "math_test"),
        }
        log(stage="transfer", **metrics)
        return metrics

    def fit(data, passes, lr, wd, period=0, post=False):
        steps = math.ceil(len(data) / (SEQ * BATCH))
        horizon = steps * (period or passes)
        warmup = max(1, round(0.01 * horizon))
        opt = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.95), fused=True)
        best = math.inf
        for epoch in range(passes):
            if period and epoch and epoch % period == 0:
                teacher.load_state_dict(model.state_dict())
            mentor = teacher if period and epoch >= period else None
            x, y = windows(data, (9000 if post else seed) + epoch)
            x, y = x.cuda(), y.cuda()
            seen = 0
            for j, ids in enumerate(torch.arange(len(x)).tensor_split(steps)):
                step = epoch * steps + j
                if period:
                    frac = (step % horizon) / (horizon - 1)
                    scale = (1 - 0.92 * frac) * min(1, (step + 1) / warmup)
                    weight = wd * (0.7 + 0.3 * frac)
                else:
                    frac = max(0, step + 1 - warmup) / (horizon - warmup)
                    scale = min(1, (step + 1) / warmup) * (1 + math.cos(math.pi * frac)) / 2
                    weight = wd
                opt.param_groups[0].update(lr=lr * scale, weight_decay=weight)
                opt.zero_grad(set_to_none=True)
                start, end = seen, seen + len(ids)
                seen = end
                n = min(len(data), end * SEQ) - start * SEQ
                step_loss = 0
                for i in range(start, end, MICRO):
                    stop = min(i + MICRO, end)
                    valid = min(len(data), stop * SEQ) - i * SEQ
                    obj = loss(model, x[i:stop], y[i:stop], mentor) * (valid / n)
                    obj.backward()
                    step_loss = step_loss + obj.detach()
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                log(
                    stage="cpt" if post else "pretrain",
                    epoch=epoch + 1,
                    step=step + 1,
                    loss=step_loss,
                    lr=lr * scale,
                    grad_norm=norm,
                )
                if post and j + 1 in {steps // 4, steps // 2, steps}:
                    curve.append(measure(min(end * SEQ, len(data))))
            if not post:
                dev = evaluate(model, "dev")
                log(stage="dev", epoch=epoch + 1, dev=dev)
                if dev < best:
                    best, selected = dev, epoch + 1
                    save(model, folder / "best.pt")
                    if name in ("reg25", "chain25"):
                        snapshot = folder / f"epoch{selected}.pt"
                        snapshot.unlink(missing_ok=True)
                        snapshot.hardlink_to(folder / "best.pt")
        if not post:
            return best, selected

    if not matched:
        dev, epoch = fit(np.load(ROOT / "web.npy")[: size * 1_000_000], epochs, peak, decay, cycle)
    model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
    curve = [measure(0)]
    fit(np.load(ROOT / "math.npy"), 1, 0.0003, 0, post=True)
    save(model, folder / "post.pt")
    result = {"run": name, "seed": seed, "dev": dev, "selected_epoch": epoch, "curve": curve}
    if matched:
        result.update(source=source, abs_dev_gap=gap)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    log(stage="done", selected_epoch=epoch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", choices=[*RUNS, "match-base50", "match-repeat50"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--flush-steps", type=int, default=50, help="Steps per metric transfer/write"
    )
    args = parser.parse_args()
    for run in args.runs:
        train(run, args.seed, args.flush_steps)
        torch.cuda.empty_cache()
