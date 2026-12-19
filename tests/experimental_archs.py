"""
cpu tests for the experimental architectures: bidirectional qwen3 + the
masked diffusion objective, the looped transformer, the qwen3 + siglip vlm,
and the text-to-image dit + the flow matching objective.

run: uv run tests/experimental_archs.py

the single-process tests check what makes each arch what it is (attention
really is bidirectional, the loop really reuses weights, image features
really land in the placeholders). the last test runs the looped model and
the vlm under fsdp on 2 gloo ranks against single-process grads (the looped
core is one fsdp unit applied many times per forward, and the vlm's vision
tower lives in the root unit, both shapes fsdp never saw before), plus the
weighted fused loss on the vocab-parallel path.
"""

import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from torchure.core.mesh import Mesh
from torchure.core.meta import materialize
from torchure.core.placement import Shard
from torchure.loss.fused_linear_ce import fused_linear_cross_entropy
from torchure.inference.image_generate import image_generate
from torchure.inference import eval_ppl
from torchure.models.dit.dit import Qwen3DiT
from torchure.models.looped.looped import LoopedQwen3
from torchure.models.qwen3.qwen3 import Qwen3
from torchure.models.vlm.vlm import Qwen3VL
from torchure.objectives.autoregressive import ARObjective
from torchure.objectives.image_control import image_control
from torchure.objectives.flow_matching import FlowMatchingObjective, to_unit_range
from torchure.objectives.masked_diffusion import MaskedDiffusionObjective
from torchure.parallelism.fsdp2 import FSDP
from torchure.parallelism.data_parallel import DDP
from torchure.train.parallelize import ParallelContext
from torchure.train.trainer import Trainer

VOCAB = 64
SEQ = 12
QWEN = {"num_heads": 4, "num_kv_heads": 2, "emb_dim": 32, "head_dim": 8, "vocab_size": VOCAB}
LOOPED = {**QWEN, "prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1}
VISION = {
    "image_size": 16, "patch_size": 4, "emb_dim": 24, "num_layers": 2,
    "num_heads": 2, "ffn_dim": 48,
}
IMAGE_TOKEN = VOCAB - 1
VLM = {**QWEN, "num_layers": 2, "image_token_id": IMAGE_TOKEN, "vision": VISION, "pixel_shuffle": 2}
DIT = {**QWEN, "num_layers": 2, "image_token_id": IMAGE_TOKEN, "image_size": 8, "patch_size": 4}


def build(cls, cfg, seed=0):
    torch.manual_seed(seed)
    model = cls(**cfg)
    model.init_weights()
    return model


def ids(batch=2, seed=1):
    return torch.randint(0, VOCAB - 2, (batch, SEQ), generator=torch.Generator().manual_seed(seed))


def grads(model):
    return {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


# --- diffusion -------------------------------------------------------------


def test_bidirectional_attention():
    """a future token moves earlier outputs only when causal=False."""
    x = ids()
    y = x.clone()
    y[:, -1] = (y[:, -1] + 1) % VOCAB
    for causal in (True, False):
        model = build(Qwen3, {**QWEN, "num_layers": 2, "causal": causal})
        moved = (model(x)[:, :-1] - model(y)[:, :-1]).abs().max()
        assert (moved > 1e-4) == (not causal), (causal, moved)
        # the padding-mask path must agree with the flash path on a full mask
        full = torch.ones_like(x, dtype=torch.bool)
        torch.testing.assert_close(model(x, attention_mask=full), model(x), rtol=1e-4, atol=1e-5)


def test_diffusion_noise():
    obj = MaskedDiffusionObjective(mask_token_id=VOCAB - 1, fused_linear_ce=False)
    x = torch.randint(0, VOCAB - 2, (64, 256))
    labels = x.clone()
    labels[:, :8] = obj.ignore_index  # e.g. padding: never masked, never scored
    torch.manual_seed(0)
    noised, targets, t = obj.noise(x, labels)
    masked = noised == obj.mask_token_id
    assert not masked[:, :8].any(), "ignored positions must stay clean"
    assert torch.equal(targets != obj.ignore_index, masked), "targets exactly on the masked positions"
    assert torch.equal(noised[~masked], x[~masked])
    # the masked fraction of each row tracks its t
    frac = masked[:, 8:].float().mean(1)
    assert (frac - t.squeeze(1)).abs().max() < 0.15, (frac, t)


def test_diffusion_loss():
    """the loss is the 1/t-weighted masked nll over all tokens, and trains every param."""
    model = build(Qwen3, {**QWEN, "num_layers": 2, "causal": False})
    obj = MaskedDiffusionObjective(mask_token_id=VOCAB - 1, fused_linear_ce=False)
    x = ids()
    batch = {"input_ids": x, "labels": x}

    torch.manual_seed(3)
    loss = obj.compute_loss(model, batch)
    torch.manual_seed(3)
    noised, targets, t = obj.noise(x, x)
    nll = F.cross_entropy(model(noised).flatten(0, 1), targets.flatten(), reduction="none")
    expected = (nll.view_as(x) / t).sum() / x.numel()
    torch.testing.assert_close(loss, expected)

    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing


def test_diffusion_generate():
    """every mask gets filled, `gen_len / steps` per step, and the prompt is never touched."""
    from torchure.inference.diffusion_generate import diffusion_generate

    mask_id = VOCAB - 1
    model = build(Qwen3, {**QWEN, "num_layers": 2, "causal": False})
    revealed = []
    model.register_forward_pre_hook(lambda m, args: revealed.append(int((args[0] == mask_id).sum())))
    prompt = ids(batch=2)[:, :4]
    out = diffusion_generate(model, prompt, gen_len=8, steps=4, mask_id=mask_id, temperature=1.0)
    assert out.shape == (2, 8) and (out != mask_id).all()
    # masks left at each of the 4 forwards, both rows: 8, 6, 4, 2
    assert revealed == [16, 12, 8, 4], revealed

    # a literal mask in the prompt must not compete with generated positions
    prompt[1, 0] = mask_id
    def confident_prefix(x):
        assert torch.equal(x[:, :4], prompt)
        logits = torch.zeros(*x.shape, VOCAB)
        logits[:, :4, 0] = 100
        return logits

    out = diffusion_generate(confident_prefix, prompt, gen_len=5, steps=2, mask_id=mask_id)
    assert (out != mask_id).all()


# --- looped ----------------------------------------------------------------


def test_looped_reuses_weights():
    """
    LoopedQwen3 == a qwen3 whose block list repeats the core, same weights.
    also: params count unique blocks only, and the state_dict has no
    duplicate (aliased) entries.
    """
    model = build(LoopedQwen3, LOOPED)
    p, c, n = LOOPED["prelude_layers"], LOOPED["core_layers"], LOOPED["num_loops"]
    assert len(model.transformer_blocks()) == p + c + LOOPED["coda_layers"]
    assert model.depth == p + c * n + LOOPED["coda_layers"]

    sd = model.state_dict()
    ptrs = [v.data_ptr() for k, v in sd.items() if k != "lm_head.weight"]
    assert len(ptrs) == len(set(ptrs)), "a tensor appears twice in the state_dict"

    blocks = model.transformer_blocks()
    unrolled = blocks[:p] + blocks[p:p + c] * n + blocks[p + c:]
    flat = Qwen3(num_layers=len(unrolled), **QWEN)
    flat.load_state_dict(
        {k: v for k, v in sd.items() if not k.startswith("blocks.")}, strict=False
    )
    flat.blocks = torch.nn.ModuleList(unrolled)
    x = ids()
    torch.testing.assert_close(model(x), flat(x))

    # more loops at inference: a different (deeper) function, same weights
    model.core.num_loops = n + 2
    assert (model(x) - flat(x)).abs().max() > 1e-4


def test_looped_checkpointing():
    """per-iteration activation checkpointing gives the same loss and grads."""
    x = ids()
    out = {}
    for ckpt in (False, True):
        model = build(LoopedQwen3, LOOPED)
        model.activation_checkpointing = ckpt
        loss = F.cross_entropy(model(x)[:, :-1].flatten(0, 1), x[:, 1:].flatten())
        loss.backward()
        out[ckpt] = (loss.detach(), grads(model))
    torch.testing.assert_close(out[True][0], out[False][0])
    for name, g in out[False][1].items():
        torch.testing.assert_close(out[True][1][name], g, msg=name)


def test_looped_meta_build():
    """the trainer's sharded path: build on meta, materialize, init."""
    with torch.device("meta"):
        model = LoopedQwen3(**LOOPED)
    materialize(model, torch.device("cpu"))
    model.init_weights()
    assert torch.isfinite(model(ids())).all()
    # residual init scales with the unrolled depth, not the unique block count
    o = model.transformer_blocks()[0].gqa.o_proj.weight
    expected = 0.02 * (2 * model.depth) ** -0.5
    assert abs(o.std().item() - expected) / expected < 0.2, (o.std().item(), expected)


# --- vlm -------------------------------------------------------------------


def vlm_batch(n_images=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    model_tokens = (VISION["image_size"] // VISION["patch_size"] // VLM["pixel_shuffle"]) ** 2
    x = torch.randint(0, VOCAB - 2, (n_images, SEQ), generator=g)
    x[:, 1:1 + model_tokens] = IMAGE_TOKEN
    pixels = torch.rand(n_images, 3, VISION["image_size"], VISION["image_size"], generator=g) * 2 - 1
    return x, pixels


def test_vlm_image_tokens():
    model = build(Qwen3VL, VLM)
    x, pixels = vlm_batch()
    assert model.num_image_tokens == 4 and model.image_size == VISION["image_size"]

    out = model(x, pixel_values=pixels)
    # image 1 changed: row 0 is untouched, row 1 changes from the image span on
    other = pixels.clone()
    other[1] = -other[1]
    diff = (model(x, pixel_values=other) - out).abs().amax(-1)
    assert diff[0].max() < 1e-6, "an image leaked into another row"
    assert diff[1, 0] < 1e-6 and diff[1, 1:].min() > 1e-6, diff[1]

    loss = ARObjective(fused_linear_ce=False).compute_loss(
        model, {"input_ids": x, "labels": x, "pixel_values": pixels}
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing


def test_vlm_no_context_parallel():
    """a cp rank can't tell which image features its placeholders take: the plan must refuse."""
    model = build(Qwen3VL, VLM)
    try:
        model.cp_plan()
    except NotImplementedError:
        return
    raise AssertionError("Qwen3VL.cp_plan should refuse")


def test_vlm_text_only():
    """no pixel_values: plain qwen3 forward."""
    model = build(Qwen3VL, VLM)
    x = ids()
    assert model(x).shape == (2, SEQ, VOCAB)


def test_vlm_uint8_pixels():
    """the loader sends uint8 pixels (dataloader/sources.py); the tower
    normalizes them to siglip's [-1, 1], same as float input. the caption row
    layout itself is tested in tests/data_sources.py."""
    model = build(Qwen3VL, VLM)
    size = model.image_size
    raw = torch.randint(0, 256, (2, 3, size, size), dtype=torch.uint8,
                        generator=torch.Generator().manual_seed(2))
    x = ids()
    x[:, 1:1 + model.num_image_tokens] = IMAGE_TOKEN
    got = model(x, pixel_values=raw)
    want = model(x, pixel_values=raw.float() / 127.5 - 1.0)
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def caption_task(batch, seed, informative=True):
    """
    caption rows whose 2 caption tokens name the image's class (one of 8
    constant-colour images), or, not informative, a class drawn independently.
    """
    g = torch.Generator().manual_seed(seed)
    size, tokens = VISION["image_size"], 4
    cls = torch.randint(0, 8, (batch,), generator=g)
    colours = torch.linspace(-1, 1, 8)
    pixels = colours[cls].view(-1, 1, 1, 1).expand(-1, 3, size, size).clone()
    pixels[:, 1] = -pixels[:, 1]
    pixels += 0.05 * torch.randn(pixels.shape, generator=g)
    named = cls if informative else torch.randint(0, 8, (batch,), generator=g)
    x = torch.full((batch, SEQ), 1)
    x[:, 1:1 + tokens] = IMAGE_TOKEN
    x[:, 6], x[:, 7], x[:, 8] = 10 + named, 20 + named, 2
    labels = torch.full_like(x, -100)
    labels[:, 6:9] = x[:, 6:9]
    return {"input_ids": x, "labels": labels, "pixel_values": pixels}


def test_vlm_image_control():
    """
    the shuffled-image control separates a model that reads the image from
    one that can't have learned to: trained on captions that name the image,
    the true pairing scores far below the shuffled one; trained on captions
    drawn independently of the image, the two score the same.
    """
    gaps = {}
    for informative in (True, False):
        model = build(Qwen3VL, VLM)
        objective = ARObjective()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for step in range(150):
            loss = objective.compute_loss(model, caption_task(32, step, informative))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        held_out = [caption_task(32, 10_000 + i, informative) for i in range(4)]
        stats = image_control(model, objective, held_out)
        assert model.training and stats["tokens"] == 4 * 32 * 3
        gaps[informative] = stats

        # the same two numbers through the objective, as an eval inside a run reports them
        model.eval()
        with torch.no_grad():
            for name, flag in (("true", False), ("shuffled", True)):
                obj = ARObjective(shuffle_images=flag)
                mean = sum(float(obj.compute_loss(model, b)) for b in held_out) / len(held_out)
                assert abs(mean - stats[name]) < 1e-5, (name, mean, stats)
            # training batches are never shuffled
            model.train()
            a = ARObjective(shuffle_images=True).compute_loss(model, held_out[0])
            assert torch.equal(a, objective.compute_loss(model, held_out[0]))

    uses, ignores = gaps[True], gaps[False]
    # 7 of 8 shuffled rows get another class's image: the 2 class tokens are then wrong
    assert uses["true"] < 0.5 and uses["gap"] > 1.0, uses
    # (ln 8 for the first class token, the other two follow from it)
    assert abs(ignores["gap"]) < 0.05 and ignores["true"] > 0.5, ignores
    # an untrained model already depends on the image (the plumbing), a little
    fresh = image_control(build(Qwen3VL, VLM), ARObjective(fused_linear_ce=False), [caption_task(8, 0)])
    assert fresh["gap"] != 0, fresh
    try:
        image_control(model, objective, [caption_task(1, 0)])
    except AssertionError:
        return
    raise AssertionError("a batch of one row has nothing to shuffle with")


# --- dit -------------------------------------------------------------------


def dit_batch(batch=2, seed=0):
    """caption rows: [start, image x 4, end, caption x 3, pad x 3], labels on the caption."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, VOCAB - 2, (batch, SEQ), generator=g)
    x[:, 1:5] = IMAGE_TOKEN
    labels = torch.full_like(x, -100)
    labels[:, 6:9] = x[:, 6:9]
    pixels = torch.randint(0, 256, (batch, 3, 8, 8), dtype=torch.uint8, generator=g)
    return {"input_ids": x, "labels": labels, "pixel_values": pixels}


def build_dit():
    model = build(Qwen3DiT, DIT)
    # the output projection starts at zero, which would hide every dependence
    torch.nn.init.normal_(model.patch_out.weight, std=0.5)
    return model


def test_dit_conditioning():
    model = build(Qwen3DiT, DIT)
    assert model.num_image_tokens == 4 and model.image_size == 8 and not model.causal
    batch = dit_batch()
    x, images = batch["input_ids"], to_unit_range(batch["pixel_values"])
    assert torch.equal(model.unpatchify(model.patchify(images)), images)
    # raster order: patch 1 is the top row's right half
    assert torch.equal(model.patchify(images)[0, 1].view(3, 4, 4), images[0, :, :4, 4:])
    t = torch.tensor([0.3, 0.7])
    assert model(x, noised=images, timesteps=t).abs().max() == 0, "prediction should start at 0"

    model = build_dit()
    out = model(x, noised=images, timesteps=t)
    assert out.shape == images.shape

    def moved(**changes):
        args = {"x": x, "noised": images, "timesteps": t} | changes
        return (model(**args) - out).abs().amax((1, 2, 3))

    # each of row 1's inputs moves row 1's prediction and leaves row 0's alone
    other = x.clone()
    other[1, 7] = (other[1, 7] + 1) % (VOCAB - 2)  # a caption token, after the image
    noisier = images.clone()
    noisier[1, :, :4, :4] += 1
    for name, diff in [
        ("caption", moved(x=other)),
        ("image", moved(noised=noisier)),
        ("timestep", moved(timesteps=torch.tensor([0.3, 0.1]))),
    ]:
        assert diff[0] < 1e-6 and diff[1] > 1e-4, (name, diff)


def test_flow_has_no_perplexity():
    path = os.path.join(os.path.dirname(__file__), "..", "configs", "examples", "qwen3_dit_coco.json")
    args = SimpleNamespace(config=path, step=1, num_batches=1)
    with patch.object(eval_ppl, "parse_args", return_value=args), \
         patch.object(eval_ppl, "load_model_and_tokenizer") as load:
        try:
            eval_ppl.main()
        except ValueError as e:
            assert "flow_matching" in str(e), e
        else:
            raise AssertionError("flow matching MSE is not a token nll")
        load.assert_not_called()


def test_flow_matching_loss():
    model = build_dit()
    batch = dit_batch(batch=4)
    objective = FlowMatchingObjective(cond_drop=0.5, null_token_id=VOCAB - 2)

    torch.manual_seed(1)
    loss = objective.compute_loss(model, batch)
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, missing

    # the same draws by hand
    torch.manual_seed(1)
    x, labels = batch["input_ids"], batch["labels"]
    drop = torch.rand(4, 1) < 0.5
    assert drop.any() and not drop.all(), "seed should drop some captions, not all"
    dropped = torch.where(drop & (labels != -100), VOCAB - 2, x)
    # only the caption span of the dropped rows changed
    changed = dropped != x
    assert torch.equal(changed.any(1), drop.squeeze(1)) and not changed[labels == -100].any()
    images = to_unit_range(batch["pixel_values"])
    assert images.min() >= -1 and images.max() <= 1
    t = torch.rand(4)
    e = torch.randn(4, 3, 8, 8)
    t_ = t.view(-1, 1, 1, 1)
    pred = model(dropped, noised=(1 - t_) * images + t_ * e, timesteps=t)
    torch.testing.assert_close(loss, ((pred - (e - images)) ** 2).mean())

    # t = 0 is the image, t = 1 the noise
    torch.manual_seed(0)
    noised, velocity, t = objective.noise(images)
    t_ = t.view(-1, 1, 1, 1)
    torch.testing.assert_close(noised - t_ * velocity, images, atol=1e-6, rtol=0)
    torch.testing.assert_close(noised + (1 - t_) * velocity, images + velocity, atol=1e-6, rtol=0)
    # every row counts the same: the trainer's per-token weight comes out as 1
    assert objective.target_count(labels) == labels.numel()


def test_image_generate():
    """euler on the exact velocity field of a point target lands on the target."""
    target = torch.rand(2, 3, 8, 8) * 2 - 1
    calls = []

    class Exact(torch.nn.Module):
        image_size = 8

        def forward(self, ids, noised, timesteps):
            calls.append(ids)
            assert timesteps.shape == (2,)
            # x_t = (1 - t) * target + t * e  =>  v = e - target = (x_t - target) / t
            goal = target if ids[0, 0] == 1 else -target
            return (noised - goal) / timesteps.view(-1, 1, 1, 1)

    cond, uncond = torch.ones(2, 4, dtype=torch.long), torch.zeros(2, 4, dtype=torch.long)
    want = ((target + 1) * 127.5).round()
    out = image_generate(Exact(), cond, uncond, steps=5)
    assert out.dtype == torch.uint8 and len(calls) == 5
    assert (out.float() - want).abs().max() <= 1
    # guidance 2: v_uncond + 2 * (v_cond - v_uncond) heads for 2 * target - (-target)
    out = image_generate(Exact(), cond, uncond, steps=5, guidance=2.0)
    assert len(calls) == 15
    assert (out.float() - ((3 * target).clamp(-1, 1) + 1) * 127.5).abs().max() <= 1


def test_dit_meta_build():
    """the sharded paths build on meta, then init: every dit module must get values."""
    with torch.device("meta"):
        model = Qwen3DiT(**DIT)
    materialize(model, torch.device("cpu"))
    model.init_weights()
    batch = dit_batch()
    out = model(batch["input_ids"], noised=to_unit_range(batch["pixel_values"]),
                timesteps=torch.tensor([0.2, 0.9]))
    assert out.abs().max() == 0, "prediction should start at 0"
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all() and (
            p.ndim < 2 or name.startswith("patch_out") or p.std() > 0
        ), name
    for refuse in (lambda: model.tp_plan(2), model.cp_plan, model.pp_plan):
        try:
            refuse()
        except NotImplementedError:
            continue
        raise AssertionError("the dit should refuse tp, cp and pp")


# --- fsdp ------------------------------------------------------------------


def _fsdp_worker(rank: int, world_size: int, port: int, failures):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    mesh = Mesh({"dp": world_size})
    errors = []

    def loss_fn(model, x, extra):
        return ARObjective(fused_linear_ce=False).compute_loss(
            model, {"input_ids": x, "labels": x, **extra}
        )

    x_text = ids(batch=world_size, seed=7)
    x_vlm, pixels = vlm_batch(world_size, seed=7)
    cases = [
        ("looped", LoopedQwen3, LOOPED, x_text, {}, False),
        # what the trainer passes today: the decoder blocks; the tower is in the root unit
        ("vlm", Qwen3VL, VLM, x_vlm, {"pixel_values": pixels}, False),
        # the tower's layers as units of their own, ahead of the decoder's
        ("vlm, vision units", Qwen3VL, VLM, x_vlm, {"pixel_values": pixels}, True),
    ]
    for name, cls, cfg, x, extra, model_units in cases:
        reference = build(cls, cfg)
        loss_fn(reference, x, extra).backward()

        model = build(cls, cfg)
        units = model.fsdp_units() if model_units else model.blocks
        fsdp = FSDP(model, mesh, units, shard_dim="dp", replicate_dim=None)
        if model_units:
            root = {st.name for st in fsdp._units[0].params}
            if len(units) != VISION["num_layers"] + VLM["num_layers"] or any(
                n.startswith(("vision.layers.", "blocks.")) for n in root
            ) or not {"vision.patch_embedding.weight", "projector.fc1.weight"} <= root:
                errors.append(f"{name}: root unit holds {sorted(root)}")
            # a layer is gathered while it computes and freed after: at the
            # 2nd vision layer the 1st is free again, and no decoder block
            # beyond the prefetched one is gathered
            live = []
            hook = model.vision.layers[1].register_forward_pre_hook(
                lambda *_, live=live, fsdp=fsdp: live.append([u.status for u in fsdp._units[1:]])
            )
        local = {k: v[rank:rank + 1] for k, v in extra.items()}
        for _ in range(2):  # twice: catches buffers not re-armed after a step
            loss_fn(model, x[rank:rank + 1], local).backward()
            fsdp.sync()
            for (pname, p), (_, p_ref) in zip(
                model.named_parameters(), reference.named_parameters(), strict=True
            ):
                expected = Shard(0).local_slice(p_ref.grad, world_size, rank)
                if p.grad is None or not torch.allclose(p.grad, expected, rtol=1e-4, atol=1e-6):
                    errors.append(f"{name}.{pname}")
            for p in model.parameters():
                p.grad = None
        if model_units:
            hook.remove()
            # (free, this layer, the prefetched first decoder block, free)
            if len(live) != 2 or any(
                s[0] != "free" or s[1] != "unsharded" or s[2] == "free" or s[3:] != ["free"]
                for s in live
            ):
                errors.append(f"{name}: unit states inside the tower {live}")
    _check_weighted_vocab_parallel(mesh, rank, world_size, errors)
    _check_caption_accumulation(mesh, rank, world_size)
    if errors:
        failures.append(f"rank {rank}: mismatch in {sorted(set(errors))[:6]}")
    dist.destroy_process_group()


def _check_caption_accumulation(mesh, rank, world):
    """Two unequal microbatches/rank (one all ignored) vs a single global token mean."""
    x, pixels = vlm_batch(2 * world)
    labels = x.clone()
    for i, row in enumerate(labels):
        row[:SEQ - 2 * i] = -100
    full = {"input_ids": x, "labels": labels, "pixel_values": pixels}
    ref = build(Qwen3VL, VLM)
    reference = ARObjective(fused_linear_ce=False).compute_loss(ref, full)
    reference.backward()
    torch.optim.SGD(ref.parameters(), lr=0.1).step()

    t = Trainer.__new__(Trainer)
    t.device, t.on_cuda = torch.device("cpu"), False
    t.mesh, t.dp_size = mesh, world
    t.seed = 42
    t.config = {"data": {"seq_len": SEQ}, "seed": t.seed, "parallelism": "ddp"}
    t.micro_batch_size, t.microbatches_per_step = 1, 2
    t.model = build(Qwen3VL, VLM)
    t.parallel = ParallelContext(t.config, mesh, t.device)
    t.parallel.dp = DDP(t.model, mesh)
    t.max_norm = None
    t.dataloader = SimpleNamespace(keys=tuple(full))
    t.eval_batches = [{k: v[i:i + 1] for k, v in full.items()} for i in (rank, world + rank)]
    t.prefetcher = iter(t.eval_batches)
    t.objective = ARObjective()
    t.optimizer = torch.optim.SGD(t.model.parameters(), lr=0.1)
    t.scheduler = torch.optim.lr_scheduler.ConstantLR(t.optimizer, factor=1.0)
    torch.testing.assert_close(torch.tensor(t.evaluate()), reference.detach())
    loss = t.train_step()["loss"]
    dist.all_reduce(loss)
    torch.testing.assert_close(loss / world, reference.detach())
    torch.testing.assert_close(t.model.state_dict(), ref.state_dict(), atol=1e-5, rtol=1e-4)


def _check_weighted_vocab_parallel(mesh, rank, world_size, errors):
    """
    the fused loss's per-token weights (the diffusion objective's 1/t) through
    the vocab-parallel path, which runs uncompiled on cpu, against the plain
    weighted nll.
    """
    g = torch.Generator().manual_seed(11)
    hidden = torch.randn(24, 16, generator=g)
    head = torch.randn(VOCAB, 16, generator=g) * 0.1
    labels = torch.randint(0, VOCAB, (24,), generator=g)
    labels[::3] = -100
    weights = torch.rand(24, generator=g) * 4

    h_ref, w_ref = hidden.clone().requires_grad_(), head.clone().requires_grad_()
    nll = F.cross_entropy(h_ref @ w_ref.t(), labels, reduction="none")
    ((nll * weights).sum() / (labels != -100).sum()).backward()

    rows = VOCAB // world_size
    h = hidden.clone().requires_grad_()
    w = head[rank * rows:(rank + 1) * rows].clone().requires_grad_()
    loss = fused_linear_cross_entropy(
        h, w, labels, chunk_size=8, vocab_axis=(mesh, "dp"), weights=weights
    )
    loss.backward()
    expected = (nll * weights).sum() / (labels != -100).sum()
    with torch.no_grad():
        for shard, axis in ((head, None), (w, (mesh, "dp"))):
            actual = fused_linear_cross_entropy(h, shard, labels, chunk_size=7,
                                                vocab_axis=axis, weights=weights)
            torch.testing.assert_close(actual, expected)
    for name, got, want in [
        ("loss", loss, expected),
        ("grad_hidden", h.grad, h_ref.grad),
        ("grad_head", w.grad, w_ref.grad[rank * rows:(rank + 1) * rows]),
    ]:
        if not torch.allclose(got, want, rtol=1e-4, atol=1e-5):
            errors.append(f"weighted_vocab_parallel.{name}")


def test_distributed():
    world_size = 2
    failures = mp.Manager().list()
    mp.spawn(_fsdp_worker, args=(world_size, 29563, failures), nprocs=world_size)
    assert not failures, list(failures)


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"[{name}] PASS", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAIL: {type(e).__name__}: {e}", flush=True)
            failed.append(name)
    raise SystemExit(1 if failed else 0)
