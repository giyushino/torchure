"""
sampling from the text-to-image dit (models/dit/dit.py) trained with the
flow matching objective (objectives/flow_matching.py): start from gaussian
noise at t = 1 and take `steps` euler steps of dx/dt = v down to t = 0.

classifier-free guidance: each step predicts the velocity with the caption
and with the caption blanked (as `cond_drop` did in training), and follows
v_uncond + scale * (v_cond - v_uncond). scale 1 is plain conditional sampling.

    uv run -m torchure.inference.image_generate \
        --config configs/examples/qwen3_dit_coco.json --step 50000 \
        --prompt "a dog on a beach" --out samples.png
"""

import argparse

import torch

from torchure.inference.common import load_config, load_model_and_tokenizer


def caption_rows(
    tokenizer, caption: str, num_image_tokens: int, seq_len: int, eos_id: int, pad_id: int,
    null_id: int,
) -> tuple[list[int], list[int]]:
    """(row with the caption, row with it blanked), laid out as the caption rows of dataloader/sources.py."""
    prefix = [tokenizer.token_to_id("<|vision_start|>"),
              *[tokenizer.token_to_id("<|image_pad|>")] * num_image_tokens,
              tokenizer.token_to_id("<|vision_end|>")]
    text = tokenizer.encode(caption, add_special_tokens=False).ids + [eos_id]
    text = text[:seq_len - len(prefix)]
    pad = [pad_id] * (seq_len - len(prefix) - len(text))
    return prefix + text + pad, prefix + [null_id] * len(text) + pad


@torch.no_grad()
def image_generate(
    model,
    cond_ids: torch.Tensor,    # (B, S)
    uncond_ids: torch.Tensor,  # (B, S)
    steps: int,
    guidance: float = 1.0,
) -> torch.Tensor:
    """(B, 3, H, W) uint8 images."""
    B, device = cond_ids.shape[0], cond_ids.device
    x = torch.randn(B, 3, model.image_size, model.image_size, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)

    def velocity(ids: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            return model(ids, noised=x, timesteps=t.expand(B)).float()

    for t, t_next in zip(times[:-1], times[1:], strict=True):
        v = velocity(cond_ids, t)
        if guidance != 1.0:
            v_uncond = velocity(uncond_ids, t)
            v = v_uncond + guidance * (v - v_uncond)
        x = x + (t_next - t) * v

    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", default="samples.png", help="the samples, side by side")
    parser.add_argument("--num", type=int, default=4, help="images to sample")
    parser.add_argument("--steps", type=int, default=50, help="euler steps")
    parser.add_argument("--guidance", type=float, default=3.0,
                        help="classifier-free guidance scale (1 = off)")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    from PIL import Image

    args = parse_args()
    config = load_config(args.config)
    assert config["objective"]["name"] == "flow_matching", "not a flow matching config"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(config, args.step, device)
    torch.manual_seed(args.seed)

    data, objective = config["data"], config["objective"]["config"]
    pad_id = tokenizer.token_to_id(data["pad_token"])
    null_id = objective.get("null_token_id")
    assert args.guidance == 1.0 or null_id is not None, (
        "guidance needs a model trained with cond_drop / null_token_id; pass --guidance 1"
    )
    cond, uncond = caption_rows(
        tokenizer, args.prompt, model.num_image_tokens, data["seq_len"],
        tokenizer.token_to_id(data["eos_token"]), pad_id,
        null_id if null_id is not None else pad_id,
    )
    images = image_generate(
        model,
        torch.tensor([cond] * args.num, device=device),
        torch.tensor([uncond] * args.num, device=device),
        args.steps, args.guidance,
    )
    # (B, 3, H, W) -> one (H, B * W, 3) strip
    strip = images.permute(2, 0, 3, 1).flatten(1, 2).cpu().numpy()
    Image.fromarray(strip).save(args.out)
    print(f"wrote {args.num} images to {args.out}")


if __name__ == "__main__":
    main()
