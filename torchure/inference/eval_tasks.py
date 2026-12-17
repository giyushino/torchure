"""Optional lm-evaluation-harness entrypoint for a local HF export."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="local directory written by export --format hf")
    parser.add_argument("--tasks", default="hellaswag,piqa,arc_easy")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="example count per task, for smoke checks only")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.num_fewshot < 0 or args.limit is not None and args.limit < 1:
        parser.error("--num-fewshot must be nonnegative and --limit must be positive")
    model = Path(args.model).resolve()
    if not (model / "config.json").is_file():
        parser.error("--model must be a local HF export")
    output = Path(args.out)
    if output.exists() or not output.parent.is_dir():
        parser.error("--out needs an existing parent directory and a new filename")
    try:
        from lm_eval import simple_evaluate
    except ImportError as exc:
        raise ImportError(
            "install the optional evaluator with uv sync --extra eval"
        ) from exc
    results = simple_evaluate(
        model="hf", model_args={"pretrained": str(model)},
        tasks=args.tasks.split(","), batch_size=args.batch_size,
        num_fewshot=args.num_fewshot, device=args.device, limit=args.limit, log_samples=False,
        random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
    )
    with output.open("x") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
