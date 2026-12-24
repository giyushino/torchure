"""
decoding through the state protocol (torchure/models/decode_state.py) against
the full forward, on tiny cpu models in fp32. tests/decode_kimi.py and
tests/decode_inkling2.py run `check` below on their models.

run: uv run tests/decode_state.py

  reference  prefill plus N one-token steps gives the full forward's logits
             (within 1e-4) and greedy tokens: qwen3, llama3, olmo3 with a
             window shorter than the prompts, looped qwen3 at several
             num_loops and with injection
  padding    ragged right-padded prompts give what each row gives alone
  chunks     a prompt fed in pieces (some of them empty for a row) gives what
             one call gives
  training   state=None is the plain forward; what can't be decoded refuses
"""

import torch

from torchure.models.builder import build_model
from torchure.models.decode_state import KVSpec, ReferenceState

TOL = 1e-4
DENSE = {"num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "vocab_size": 97,
         "ffn_dim": 128}
LOOPED = {"prelude_layers": 1, "core_layers": 2, "num_loops": 3, "coda_layers": 1,
          "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "head_dim": 16, "vocab_size": 97,
          "ffn_dim": 128}


def build(name: str, config: dict, seed: int = 0, std: float = 0.08):
    torch.manual_seed(seed)
    model = build_model(name, config)
    # wider than training's 0.02: logits a few units apart, not near-ties
    model.init_weights(std=std)
    return model.eval()


@torch.no_grad()
def full_logits(model, row: list[int]) -> torch.Tensor:
    """(len(row), vocab): the training forward on one unpadded row."""
    return model(torch.tensor([row]))[0]


@torch.no_grad()
def decode(model, prompts: list[list[int]], steps: int, chunks: tuple[int, ...] | None = None):
    """
    greedy decoding of right-padded prompts. returns each row's new tokens and
    the logits (rows, steps, vocab) they came from. chunks: feed the prompts
    in pieces of these widths (the last repeats) instead of one call.
    """
    B, width = len(prompts), max(map(len, prompts))
    ids = torch.zeros(B, width, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, : len(p)] = torch.tensor(p)
    count = torch.tensor([len(p) for p in prompts])
    valid = torch.arange(width) < count[:, None]
    state = ReferenceState(model.decode_plan(), B, width + steps)
    last = torch.zeros(B, model.lm_head.weight.shape[0])
    start, sizes = 0, list(chunks or (width,))
    while start < width:
        size = sizes.pop(0) if len(sizes) > 1 else sizes[0]
        end = min(start + size, width)
        logits = state.run(model, ids[:, start:end], valid[:, start:end])
        ends_here = (count > start) & (count <= end)
        last[ends_here] = logits[ends_here, count[ends_here] - 1 - start].float()
        start = end
    out = []
    for step in range(steps):
        out.append(last)
        if step + 1 < steps:
            last = state.run(model, last.argmax(-1, keepdim=True))[:, -1].float()
    logits = torch.stack(out, 1)
    return logits.argmax(-1).tolist(), logits


def check(model, prompts: list[list[int]], steps: int = 12, tol: float = TOL,
          chunks: tuple[int, ...] | None = None) -> float:
    """
    decode `prompts` together and compare every step with the training
    forward of each finished row alone. returns the largest logit gap.
    """
    tokens, logits = decode(model, prompts, steps, chunks)
    worst = 0.0
    for prompt, new, got in zip(prompts, tokens, logits, strict=True):
        want = full_logits(model, prompt + new)[len(prompt) - 1 : -1].float()
        gap = (got - want).abs().max().item()
        assert gap < tol, f"prompt of {len(prompt)}: logits differ by {gap:.2e}"
        assert want.argmax(-1).tolist() == new, f"prompt of {len(prompt)}: greedy tokens differ"
        worst = max(worst, gap)
    return worst


def random_prompts(lengths, vocab: int = 97, seed: int = 1) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, vocab, (n,), generator=g).tolist() for n in lengths]


def test_reference():
    cases = [
        ("qwen3_dense", {**DENSE, "head_dim": 16}),
        ("llama3", {**DENSE, "tie_embeddings": True}),
        ("olmo3", {**DENSE, "num_layers": 5, "head_dim": 16, "sliding_window": 6}),
        *(("looped_qwen3", {**LOOPED, "num_loops": n}) for n in (1, 2, 4)),
        ("looped_qwen3", {**LOOPED, "injection": "add"}),
        ("looped_qwen3", {**LOOPED, "injection": "linear", "loop_dist": "uniform"}),
    ]
    for name, config in cases:
        model = build(name, config)
        ragged = random_prompts((1, 5, 17, 9))
        gaps = (
            check(model, random_prompts((17,))),
            check(model, ragged),
            check(model, ragged, chunks=(4, 1, 7)),
            check(model, ragged, chunks=(1,)),
        )
        extra = {k: v for k, v in config.items() if k in ("num_loops", "injection")}
        print(f"ok  {name} {extra or ''}: largest logit gap {max(gaps):.1e}")


def test_plans():
    qwen3 = build("qwen3_dense", {**DENSE, "head_dim": 16})
    assert qwen3.decode_plan() == [{"kv": KVSpec(2, 16, 16)}] * 3
    olmo3 = build("olmo3", {**DENSE, "num_layers": 4, "head_dim": 16, "sliding_window": 6})
    assert [v["kv"].window for v in olmo3.decode_plan()] == [6, 6, 6, None]
    looped = build("looped_qwen3", LOOPED)
    assert len(looped.decode_plan()) == looped.depth == 8
    looped.core.num_loops = 5
    assert len(looped.decode_plan()) == 12, "the plan must follow num_loops"

    # the window is a real restriction: without it the outputs differ
    prompt = random_prompts((17,))
    narrow = decode(olmo3, prompt, 4)[1]
    for block in olmo3.blocks:
        block.attn.sliding_window = None
    assert (decode(olmo3, prompt, 4)[1] - narrow).abs().max() > 1e-2

    def refuses(model):
        try:
            model.decode_plan()
        except NotImplementedError:
            return
        raise AssertionError(f"{type(model).__name__} should refuse to decode")

    refuses(build("qwen3_dense", {**DENSE, "head_dim": 16, "causal": False}))
    refuses(build("looped_qwen3", {**LOOPED, "causal": False}))
    refuses(build("looped_qwen3", {**LOOPED, "injection": "add", "state_init_std": 0.1}))
    print("ok  plans: one entry per visit, windows, refusals")


if __name__ == "__main__":
    torch.set_num_threads(4)
    test_reference()
    test_plans()
    print("all decode state tests passed")
