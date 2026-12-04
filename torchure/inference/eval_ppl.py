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
        --config configs/qwen3_dense_climbmix_ddp.json --step 42000
"""
import argparse
import math

import torch

from torchure.dataloader.builder import build_dataloader
from torchure.inference.common import load_config, load_model_and_tokenizer
from torchure.objectives.builder import build_objective


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--num-batches", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(config, args.step, device)

    data_cfg = dict(config["data"])
    data_cfg["seed"] = data_cfg["seed"] + 1
    if config["eval"]["source"] is not None:
        data_cfg.update(source=config["eval"]["source"], mix=None)
    ignore_index = config["objective"]["config"]["ignore_index"]
    objective = build_objective(config["objective"]["name"], config["objective"]["config"])
    # an objective that isn't the token nll reports a bound on it
    bound = config["objective"]["name"] != "AR"
    kind = "nll bound" if bound else "loss"
    # the same noise on every run of this script (masked diffusion)
    torch.manual_seed(config["seed"])
    loader = build_dataloader(
        data_cfg, tokenizer, ignore_index, dp_rank=0, dp_size=1,
        total_steps=config["optimizer"]["scheduler"]["total_steps"],
    )

    losses = []
    it = iter(loader)
    with torch.no_grad():
        for i in range(args.num_batches):
            batch = {k: v.to(device) for k, v in next(it).items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = objective.compute_loss(model, batch).float()
            losses.append(loss.item())
            running = sum(losses) / len(losses)
            print(f"batch {i + 1}/{args.num_batches} || {kind}={loss.item():.4f} "
                  f"|| running avg {kind}={running:.4f} || running ppl={math.exp(running):.2f}")

    avg_loss = sum(losses) / len(losses)
    loader.close()
    n_tokens = len(losses) * data_cfg["micro_batch_size"] * data_cfg["seq_len"]
    print(f"\n{len(losses)} batches ({n_tokens} tokens) || avg {kind}={avg_loss:.4f} "
          f"|| perplexity{' <=' if bound else '='}{math.exp(avg_loss):.2f}")


if __name__ == "__main__":
    main()
