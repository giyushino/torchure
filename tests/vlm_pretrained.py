"""
pretrained weights for the vlm (models/vlm/pretrained.py) against
transformers, which is the reference here and only an optional dependency
(the `hf` extra). no network: the checkpoints are small random models saved
by transformers into a temp dir.

run: uv run --extra hf tests/vlm_pretrained.py

  siglip   a SiglipVisionModel saved on its own and inside a SiglipModel
           (the `vision_model.` prefix, a text tower to skip): every tower
           parameter is the checkpoint's bit for bit and the tower's output
           is hf's last_hidden_state at fp32 tolerance, for float and uint8
           pixels. a tower of another shape, head count or norm eps refuses.
  qwen3    a Qwen3ForCausalLM into the vlm's decoder: text-only logits are
           hf's; the tower and projector are untouched.
  config   `vision_weights` / `text_weights` in the model config load both
           in init_weights, on a model built on meta too; the image still
           reaches the caption logits.
"""

import json
import tempfile
from pathlib import Path

import torch
from transformers import (
    Qwen3Config,
    Qwen3ForCausalLM,
    SiglipConfig,
    SiglipModel,
    SiglipVisionConfig,
    SiglipVisionModel,
)

from torchure.core.meta import materialize
from torchure.models.vlm.pretrained import load_qwen3, load_siglip, siglip_config, siglip_key
from torchure.models.vlm.siglip import SiglipVisionTower
from torchure.models.vlm.vlm import Qwen3VL

VISION = SiglipVisionConfig(
    hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
    image_size=32, patch_size=8,
)
TEXT = Qwen3Config(
    vocab_size=512, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=24, rope_theta=1_000_000,
    tie_word_embeddings=True,
)
IMAGE_TOKEN = 511
TOL = 1e-5


def randomize(model: torch.nn.Module, seed: int) -> torch.nn.Module:
    """hf inits norms to (1, 0) and biases to 0: random values, so a swapped pair shows."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return model.eval()


def save(model, root: Path, name: str) -> str:
    path = root / name
    model.save_pretrained(path)
    return str(path)


def tower_of(location_config: dict) -> SiglipVisionTower:
    torch.manual_seed(0)
    tower = SiglipVisionTower(**location_config)
    tower.init_weights()
    return tower.eval()


@torch.no_grad()
def test_siglip(root: Path) -> None:
    alone = randomize(SiglipVisionModel(VISION), 1)
    full = randomize(SiglipModel(SiglipConfig(
        vision_config=VISION.to_dict(),
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                     "num_attention_heads": 4, "vocab_size": 50, "bos_token_id": 1,
                     "eos_token_id": 2},
    )), 2)
    pixels = torch.rand(3, 3, 32, 32, generator=torch.Generator().manual_seed(3)) * 2 - 1
    raw = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(4))
    for name, hf, reference in (
        ("SiglipVisionModel", alone, alone), ("SiglipModel", full, full.vision_model),
    ):
        location = save(hf, root, name)
        config = siglip_config(json.loads((Path(location) / "config.json").read_text()))
        assert config == {"image_size": 32, "patch_size": 8, "emb_dim": 48, "num_layers": 3,
                          "num_heads": 4, "ffn_dim": 96, "norm_eps": 1e-6}, config
        tower = tower_of(config)
        load_siglip(tower, location)

        saved = hf.state_dict()
        loaded = {siglip_key(k): v for k, v in saved.items() if siglip_key(k) is not None}
        ours = tower.state_dict()
        assert set(loaded) == set(ours), set(loaded) ^ set(ours)
        for key, value in ours.items():
            assert torch.equal(value, loaded[key]), f"{name}: {key} differs"

        want = reference(pixel_values=pixels).last_hidden_state
        worst = (tower(pixels) - want).abs().max().item()
        assert worst < TOL, f"{name}: features differ by {worst}"
        # the loader's uint8 pixels: siglip's own normalization (mean = std = 0.5)
        want = reference(pixel_values=raw.float() / 127.5 - 1).last_hidden_state
        worst_raw = (tower(raw) - want).abs().max().item()
        assert worst_raw < TOL, f"{name}: uint8 features differ by {worst_raw}"
        print(f"ok  {name}: {len(ours)} tensors bit-equal, features within {max(worst, worst_raw):.1e} "
              f"(scale {want.abs().max().item():.1f})")

    location = str(root / "SiglipVisionModel")
    base = {"image_size": 32, "patch_size": 8, "emb_dim": 48, "num_layers": 3, "num_heads": 4,
            "ffn_dim": 96, "norm_eps": 1e-6}
    # the last two don't change a single shape
    for change in ({"num_layers": 2}, {"image_size": 64}, {"ffn_dim": 64}, {"num_heads": 2},
                   {"norm_eps": 1e-5}):
        try:
            load_siglip(tower_of(base | change), location)
        except AssertionError:
            continue
        raise AssertionError(f"a tower with {change} loaded a checkpoint of {base}")
    print("ok  siglip: a tower of another shape, head count or norm eps refuses")


def vlm_config(**extra) -> dict:
    return {
        "num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "head_dim": 24,
        "vocab_size": 512, "ffn_dim": 160, "image_token_id": IMAGE_TOKEN,
        "vision": {"image_size": 32, "patch_size": 8, "emb_dim": 48, "num_layers": 3,
                   "num_heads": 4, "ffn_dim": 96},
        "pixel_shuffle": 2, **extra,
    }


@torch.no_grad()
def test_qwen3_and_config(root: Path) -> None:
    text = randomize(Qwen3ForCausalLM(TEXT), 5)
    text_location = save(text, root, "qwen3")
    vision_location = str(root / "SiglipModel")
    vision = SiglipModel.from_pretrained(vision_location).vision_model.eval()
    ids = torch.randint(0, 500, (2, 24), generator=torch.Generator().manual_seed(6))
    want = text(input_ids=ids).logits

    torch.manual_seed(0)
    model = Qwen3VL(**vlm_config())
    model.init_weights()
    before = {k: v.clone() for k, v in model.state_dict().items()
              if k.startswith(("vision.", "projector."))}
    load_qwen3(model, text_location)
    worst = (model.eval()(ids) - want).abs().max().item()
    assert worst < 1e-4, f"text-only logits differ by {worst}"
    for key, value in before.items():
        assert torch.equal(model.state_dict()[key], value), f"load_qwen3 touched {key}"
    print(f"ok  qwen3 -> the vlm's decoder: text-only logits within {worst:.1e}")

    # through the model config, on the two build paths of the trainer
    config = vlm_config(vision_weights=vision_location, text_weights=text_location)
    pixels = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(7)) * 2 - 1
    captions = ids.clone()
    captions[:, 1:5] = IMAGE_TOKEN
    outputs = []
    for meta in (False, True):
        torch.manual_seed(meta)
        if meta:
            with torch.device("meta"):
                model = Qwen3VL(**config)
            materialize(model, torch.device("cpu"))
        else:
            model = Qwen3VL(**config)
        model.init_weights()
        model.eval()
        assert (model(ids) - want).abs().max() < 1e-4
        features = vision(pixel_values=pixels).last_hidden_state
        assert (model.vision(pixels) - features).abs().max() < TOL
        # the projector is the one random part; with it fixed the two builds agree
        torch.manual_seed(9)
        for p in model.projector.parameters():
            torch.nn.init.normal_(p, std=0.05)
        outputs.append(model(captions, pixel_values=pixels))
        moved = (model(captions, pixel_values=-pixels) - outputs[-1]).abs().amax(-1)
        assert moved[:, 0].max() == 0 and moved[:, 1:].min() > 0, "the image doesn't reach the logits"
    torch.testing.assert_close(outputs[0], outputs[1])
    print("ok  vision_weights / text_weights in the model config: loaded by init_weights, "
          "direct and from meta")

    # a shard is not a full parameter: the load must say so, not copy a slice
    model = Qwen3VL(**vlm_config())
    layer = model.vision.layers[0].mlp.fc1
    layer.weight = torch.nn.Parameter(layer.weight[:48].clone())
    try:
        load_siglip(model.vision, vision_location)
    except AssertionError as e:
        assert "sharded" in str(e), e
    else:
        raise AssertionError("a sharded tower parameter was loaded")
    print("ok  a sharded parameter refuses")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        test_siglip(Path(tmp))
        test_qwen3_and_config(Path(tmp))
    print("all vlm pretrained tests passed")


if __name__ == "__main__":
    main()
