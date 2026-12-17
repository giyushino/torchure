"""Backfill or follow a Torchure attempt without running W&B in the trainer."""

import argparse
import json
import time
from pathlib import Path

try:
    import wandb
except ImportError:
    wandb = None


def points(stream, follow):
    """Merge train and eval at the same step, including older eval-first records."""
    step, metrics = None, {}
    while True:
        pos = stream.tell()
        line = stream.readline()
        if not line.endswith("\n"):
            if not follow:
                break
            stream.seek(pos)
            time.sleep(1)
            continue
        row = json.loads(line)
        event = row.pop("event")
        if event == "end":
            break
        if event not in ("train", "eval"):
            continue
        current = row.pop("step")
        if step is not None and current != step:
            yield step, metrics
            metrics = {}
        step = current
        metrics.update(row)
    if step is not None:
        yield step, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path, help="directory containing manifest.json and metrics.jsonl")
    parser.add_argument("--follow", action="store_true", help="wait for new events until end")
    args = parser.parse_args()
    if wandb is None:
        parser.error("install the wandb extra to sync metrics")

    manifest = json.loads((args.attempt / "manifest.json").read_text())
    config = manifest["config"]
    opts = config["wandb"]
    with (args.attempt / "metrics.jsonl").open() as stream, wandb.init(
        project=opts["project"], entity=opts["entity"], config=config,
        id=manifest["attempt"], name=config["run_name"], resume="allow",
        settings=wandb.Settings(x_disable_stats=True, console="off", disable_code=True),
    ) as run:
        for step, metrics in points(stream, args.follow):
            if step >= run.starting_step:
                run.log(metrics, step=step, commit=True)


if __name__ == "__main__":
    main()
