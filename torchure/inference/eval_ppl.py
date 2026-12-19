"""
perplexity of a checkpoint over freshly streamed batches of its training set
(or, with a config that has `eval.source`, of that held-out set).

without eval.source this is in-distribution perplexity: a progress / sanity
signal, not a benchmark. the data seed is bumped from the training config's
so the batches don't come in the order the run trained on, but they can
still overlap what it saw.

the loss is the config's objective. for AR that is the token nll. for masked
diffusion it is the objective's bound on the nll (one noise level per row,
seeded), so the number printed is an upper bound on the perplexity, not
comparable with an AR model's.

    uv run -m torchure.inference.eval_ppl \
        --config configs/examples/qwen3_dense_climbmix_ddp.json --step 42000
"""
import argparse
import math

import torch

from torchure.dataloader.builder import build_dataloader
from torchure.dataloader.prefetcher import move_batch
from torchure.dataloader.replay import cached_eval, eval_sources
from torchure.inference.common import load_config, load_model_and_tokenizer
from torchure.objectives.builder import build_objective


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--num-batches", type=int, help="default: full cached set or 20 streamed batches")
    parser.add_argument("--source", help="name in eval.sources; required when there are several")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    name = config["objective"]["name"]
    if name not in ("AR", "masked_diffusion"):
        raise ValueError(f"{name} has no token nll or nll bound for perplexity")
    if args.num_batches is not None and args.num_batches < 1:
        raise ValueError("--num-batches must be positive")
    sources = eval_sources(config)
    selected = getattr(args, "source", None)
    if selected is not None and selected not in sources:
        raise ValueError(f"unknown eval source {selected!r}; choices: {list(sources)}")
    if selected is None and len(sources) > 1:
        raise ValueError(f"choose a named validation source with --source: {list(sources)}")
    source = sources[selected or next(iter(sources))] if sources else config["eval"]["source"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(config, args.step, device)
    if config["doc_mask"]:
        model.doc_mask_eos = tokenizer.token_to_id(config["data"]["eos_token"])

    data_cfg = dict(config["data"])
    data_cfg["replay"] = None
    data_cfg["shuffle_buffer_rows"] = 0
    data_cfg["seed"] = data_cfg["seed"] + 1
    if source is not None:
        data_cfg.update(source=source, mix=None)
    ignore_index = config["objective"]["config"]["ignore_index"]
    objective = build_objective(name, config["objective"]["config"])
    bound = name == "masked_diffusion"
    kind = "nll bound" if bound else "loss"
    # the same noise on every run of this script (masked diffusion)
    torch.manual_seed(config["seed"])
    cached = cached_eval(config, source, tokenizer, ignore_index, 0, 1) if sources else None
    loader = cached or build_dataloader(
        data_cfg, tokenizer, ignore_index, dp_rank=0, dp_size=1,
        total_steps=config["optimizer"]["scheduler"]["total_steps"],
        vision=((model.image_size, model.num_image_tokens)
                if model.num_image_tokens is not None else None),
    )

    num_batches = args.num_batches or 20
    if cached is not None:
        num_batches = min(args.num_batches or len(cached), len(cached))
    total_nll, n_tokens = 0.0, 0
    it = iter(loader)
    with torch.no_grad():
        for i in range(num_batches):
            batch = move_batch(next(it), device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = objective.compute_loss(model, batch).float()
            n = objective.target_count(batch["labels"]).item()
            value = loss.item()
            n_tokens += n
            total_nll += value * n
            running = total_nll / max(n_tokens, 1)
            print(f"batch {i + 1}/{num_batches} || {kind}={value:.4f} "
                  f"|| running avg {kind}={running:.4f} || running ppl={math.exp(running):.2f}")

    avg_loss = total_nll / max(n_tokens, 1)
    if cached is None:
        loader.close()
    print(f"\n{num_batches} batches ({n_tokens} targets) || avg {kind}={avg_loss:.4f} "
          f"|| perplexity{' <=' if bound else '='}{math.exp(avg_loss):.2f}")


if __name__ == "__main__":
    main()
