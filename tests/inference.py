"""
tests for torchure/inference/chat.py and the padded path of kv_cache.py, on
tiny cpu models in fp32.

run: uv run tests/inference.py

  sampling   top-k / top-p filters on known distributions (and against
             transformers' warpers when the `hf` extra is installed)
  batching   several prompts of different lengths in one batch give exactly
             the tokens each gives alone under greedy decoding: no cache
             (right padding; qwen3, llama3, olmo3, looped qwen3) and kv
             cache (left padding; qwen3, llama3). padded logits against
             the unpadded ones
  stopping   stop tokens and stop strings, per row
  chat       the prompt is the text the SFT loader renders (built-in ChatML
             and a jinja template); a tiny llama3 overfit on rendered
             conversations answers them and stops at <|im_end|>
  cli        --prompts batches for a text checkpoint and a chat checkpoint
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers

from torchure.checkpoint.checkpointer import Checkpointer
from torchure.dataloader.chat import END, START, InvalidConversation
from torchure.dataloader.sources import RowConfig, open_source
from torchure.inference import chat as chat_cli
from torchure.inference.chat import (
    ChatFormat,
    cut_at,
    filter_logits,
    generate,
    generate_ids,
    read_prompts,
    reply,
    sample,
)
from torchure.inference.kv_cache import CachedDecoder
from torchure.models.builder import build_model
from torchure.utils import checkpoint_dir

SPECIALS = ["<|endoftext|>", "<|fim_pad|>", START, END]
WORDS = ["[UNK]", "system", "user", "assistant"] + [f"w{i}" for i in range(120)]
QWEN3_TEMPLATE = str(Path(__file__).parent / "fixtures" / "qwen3_chat_template.jinja")


def make_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(SPECIALS)
    return tok


TOK = make_tokenizer()
VOCAB = TOK.get_vocab_size()
EOS, PAD, END_ID = (TOK.token_to_id(t) for t in ("<|endoftext|>", "<|fim_pad|>", END))

DENSE = {"num_layers": 3, "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "vocab_size": VOCAB,
         "ffn_dim": 128}
# name -> (config, kv cache supported)
MODELS = {
    "qwen3_dense": ({**DENSE, "head_dim": 16}, True),
    "llama3": ({**DENSE, "tie_embeddings": True}, True),
    "olmo3": ({**DENSE, "head_dim": 16, "sliding_window": 4}, False),
    "looped_qwen3": ({"prelude_layers": 1, "core_layers": 1, "num_loops": 2, "coda_layers": 1,
                      "num_heads": 4, "num_kv_heads": 2, "emb_dim": 64, "head_dim": 16,
                      "vocab_size": VOCAB, "ffn_dim": 128}, False),
}


def build(name: str, seed: int = 0):
    torch.manual_seed(seed)
    model = build_model(name, MODELS[name][0])
    # a wider init than training's 0.02: logits a few units apart, as a
    # trained model's are, instead of a near-tie between every token
    model.init_weights(std=0.08)
    return model.eval()


def test_sampling():
    probs = torch.tensor([[0.05, 0.5, 0.15, 0.3], [0.3, 0.05, 0.5, 0.15]])
    logits = probs.log()

    def kept(**kwargs):
        return [row.isfinite().nonzero().flatten().tolist() for row in filter_logits(logits, **kwargs)]

    assert kept() == [[0, 1, 2, 3]] * 2
    assert torch.equal(filter_logits(logits), logits)
    # the smallest set of most likely tokens whose mass reaches top_p
    assert kept(top_p=0.4) == [[1], [2]]
    assert kept(top_p=0.51) == [[1, 3], [0, 2]]
    assert kept(top_p=0.79) == [[1, 3], [0, 2]]
    assert kept(top_p=0.81) == [[1, 2, 3], [0, 2, 3]]
    assert kept(top_p=0.96) == [[0, 1, 2, 3]] * 2
    assert kept(top_k=2) == [[1, 3], [0, 2]]
    assert kept(top_k=99) == [[0, 1, 2, 3]] * 2
    # top-k first, top-p over what is left (renormalized: .5/.8 = .625)
    assert kept(top_k=2, top_p=0.6) == [[1], [2]]
    assert kept(top_k=2, top_p=0.7) == [[1, 3], [0, 2]]
    out = filter_logits(logits, top_p=0.81)
    assert torch.equal(out[out.isfinite()], logits[out.isfinite()]), "kept logits changed"
    for bad in (0.0, -0.1, 1.5):
        try:
            filter_logits(logits, top_p=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted top_p={bad}")

    # greedy; and sampled frequencies of the renormalized nucleus
    assert sample(logits).tolist() == [1, 2]
    assert sample(logits, temperature=0.0, top_k=1, top_p=0.1).tolist() == [1, 2]
    generator = torch.Generator().manual_seed(0)
    n = 40_000
    draws = sample(logits[:1].expand(n, -1), 1.0, 0, 0.81, generator)
    freq = torch.bincount(draws, minlength=4) / n
    want = torch.tensor([0.0, 0.5, 0.15, 0.3]) / 0.95
    assert freq[0] == 0 and (freq - want).abs().max() < 0.01, freq
    # temperature sharpens before the nucleus is taken: p ~ probs^2
    draws = sample(logits[:1].expand(n, -1), 0.5, 0, 1.0, generator)
    want = probs[0] ** 2 / (probs[0] ** 2).sum()
    assert (torch.bincount(draws, minlength=4) / n - want).abs().max() < 0.01
    # a seed fixes the draws
    a = sample(logits, 1.0, 0, 0.9, torch.Generator().manual_seed(3))
    b = sample(logits, 1.0, 0, 0.9, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)

    try:
        from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    except ImportError:
        print("ok  sampling: top-k / top-p sets and frequencies (transformers not installed: "
              "no warper parity)")
        return
    torch.manual_seed(0)
    random = 3 * torch.randn(64, 500)
    for temperature, top_k, top_p in ((1.0, 0, 0.9), (0.7, 50, 0.95), (1.3, 5, 0.5), (1.0, 20, 1.0)):
        want = TemperatureLogitsWarper(temperature)(None, random)
        if top_k:
            want = TopKLogitsWarper(top_k)(None, want)
        if top_p < 1:
            want = TopPLogitsWarper(top_p)(None, want)
        got = filter_logits(random / temperature, top_k, top_p)
        assert torch.equal(got.isfinite(), want.isfinite()), (temperature, top_k, top_p)
        assert torch.equal(got[got.isfinite()], want[want.isfinite()])
    print("ok  sampling: top-k / top-p sets, frequencies, seed; same sets as transformers' warpers")


PROMPT_LENGTHS = (1, 3, 7, 12, 12, 5)


def prompts_for(seed: int) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(4, len(WORDS), (n,), generator=g).tolist() for n in PROMPT_LENGTHS]


def cut_rows(rows: list[list[int]], stops: set[int]) -> list[list[int]]:
    """each row through its first stop token."""
    hits = [[i for i, token in enumerate(row) if token in stops] for row in rows]
    return [row[:hit[0] + 1] if hit else row for row, hit in zip(rows, hits, strict=True)]


@torch.no_grad()
def test_batched_greedy():
    new = 20
    for name, (_, cacheable) in MODELS.items():
        model = build(name)
        prompts = prompts_for(1)
        for kv_cache in (False, True) if cacheable else (False,):
            alone = [generate_ids(model, [p], new, kv_cache=kv_cache, pad_id=PAD)[0] for p in prompts]
            assert all(len(tokens) == new for tokens in alone)
            assert len({tuple(t) for t in alone}) == len(alone), "degenerate: every row the same"
            # the reference itself: plain unpadded argmax decoding
            ids = torch.tensor([prompts[2]])
            for _ in range(new):
                ids = torch.cat([ids, model(ids)[:, -1:].argmax(-1)], dim=1)
            assert ids[0, len(prompts[2]):].tolist() == alone[2], f"{name}: single-prompt greedy"

            batched = generate_ids(model, prompts, new, kv_cache=kv_cache, pad_id=PAD)
            assert batched == alone, f"{name} kv_cache={kv_cache}: batched greedy != per prompt"
            # the pad token's identity must not matter
            assert generate_ids(model, prompts, new, kv_cache=kv_cache, pad_id=7) == alone
            # equal lengths take the unmasked path
            same = [prompts[3], prompts[4]]
            assert generate_ids(model, same, new, kv_cache=kv_cache, pad_id=PAD) == alone[3:5]

            # rows that stop at different steps: the two tokens that stagger them most
            seen = sorted({token for tokens in alone for token in tokens})
            stops = max(({a, b} for a in seen for b in seen),
                        key=lambda stops: len({len(row) for row in cut_rows(alone, stops)}))
            want = cut_rows(alone, stops)
            assert len({len(w) for w in want}) > 2, "the stop tokens do not stagger the rows"
            got = generate_ids(model, prompts, new, stop_ids=stops, kv_cache=kv_cache, pad_id=PAD)
            assert got == want, f"{name} kv_cache={kv_cache}: stop tokens in a batch"
        if cacheable:
            assert (generate_ids(model, prompts, new, kv_cache=True, pad_id=PAD)
                    == generate_ids(model, prompts, new, kv_cache=False, pad_id=PAD)), name
        print(f"ok  batched greedy == per-prompt greedy, {name}: {len(prompts)} prompts of lengths "
              f"{PROMPT_LENGTHS}, {new} tokens, staggered stops"
              + (", with and without kv cache" if cacheable else ""))


@torch.no_grad()
def test_padded_logits():
    """how far padded logits are from the unpadded ones, not only their argmax."""
    report = []
    for name, (_, cacheable) in MODELS.items():
        model = build(name)
        prompts = prompts_for(2)
        width = max(PROMPT_LENGTHS)
        alone = torch.stack([model(torch.tensor([p]))[0, -1] for p in prompts])
        right = torch.tensor([p + [PAD] * (width - len(p)) for p in prompts])
        last = torch.tensor([len(p) - 1 for p in prompts])
        mask = torch.arange(width)[None] <= last[:, None]
        got = model(right, attention_mask=mask)[torch.arange(len(prompts)), last]
        worst = (got - alone).abs().max().item()
        assert worst < 1e-5, f"{name}: right-padded logits differ by {worst}"
        line = f"{name} right {worst:.1e}"
        if cacheable:
            left = torch.tensor([[PAD] * (width - len(p)) + p for p in prompts])
            cache = CachedDecoder(model, width + 4)
            got = cache(left, left.new_tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts]))
            worst = (got - alone).abs().max().item()
            assert worst < 1e-5, f"{name}: left-padded cached logits differ by {worst}"
            # the next step too: positions continue per row, pads stay masked
            step = got.argmax(-1, keepdim=True)
            got = cache(step)
            want = torch.stack([
                model(torch.tensor([p + [t]]))[0, -1] for p, t in zip(prompts, step[:, 0].tolist(),
                                                                       strict=True)
            ])
            worst = max(worst, (got - want).abs().max().item())
            assert (got - want).abs().max() < 1e-5, f"{name}: cached step after left padding"
            line += f", left+cache {worst:.1e}"
            for bad in (mask.clone(), torch.zeros_like(left)):
                try:
                    CachedDecoder(model, width + 4)(left, bad)
                except ValueError:
                    pass
                else:
                    raise AssertionError("the cache accepted right padding / an empty row")
        report.append(line)
    print("ok  padded logits vs each prompt alone, max abs diff: " + "; ".join(report))


@torch.no_grad()
def test_stops():
    model = build("llama3", seed=3)
    prompts = ["w1 w2 w3", "w9", "w4 w5 w6 w7 w8"]
    new = 16
    plain = generate(model, TOK, prompts, new, 0.0, 0, pad_id=PAD)
    assert plain == [generate(model, TOK, p, new, 0.0, 0, "cpu", None) for p in prompts]
    words = [text.split() for text in plain]
    for p, w in zip(prompts, words, strict=True):
        assert len(w) == len(p.split()) + new and " ".join(w).startswith(p)

    # a stop token: the row ends with it. eos_id behaves as one more stop id
    first = len(prompts[0].split())
    token = words[0][first + 5]
    at = words[0].index(token, first)
    got = generate(model, TOK, prompts[0], new, 0.0, 0, stop_ids=[TOK.token_to_id(token)])
    assert got.split() == words[0][:at + 1], got
    assert generate(model, TOK, prompts[0], new, 0.0, 0, "cpu", TOK.token_to_id(token)) == got

    # a stop string of two tokens, in one row of the batch only: that row is
    # cut before it and stops generating, the others run on
    rows = [w[len(p.split()):] for p, w in zip(prompts, words, strict=True)]
    pair = next(f"{a} {b}" for a, b in zip(rows[1][3:], rows[1][4:], strict=False)
                if all(f"{a} {b}" not in " ".join(r) for r in (rows[0], rows[2])))
    seen = {}

    def stop(row, tokens):
        seen[row] = len(tokens)
        return pair in TOK.decode(tokens)

    generate_ids(model, [TOK.encode(p).ids for p in prompts], new, stop=stop, pad_id=PAD)
    cut = " ".join(rows[1]).index(pair)
    assert seen == {0: new, 2: new, 1: len(" ".join(rows[1])[:cut].split()) + 2}, seen
    for kv_cache in (False, True):
        got = generate(model, TOK, prompts, new, 0.0, 0, stop_strings=["never", pair],
                       kv_cache=kv_cache, pad_id=PAD)
        assert got[0] == plain[0] and got[2] == plain[2]
        # cut exactly where the stop string starts
        assert got[1] == plain[1][:plain[1].index(pair, len(prompts[1]))], got[1]
    assert cut_at("a b c", ["c", "b"]) == ("a ", True) and cut_at("a", ["", "z"]) == ("a", False)
    # max_new_tokens 0 and sampling with a seed
    assert generate(model, TOK, prompts[0], 0, 0.0, 0) == prompts[0]
    a, b = (generate(model, TOK, prompts, new, 0.9, 20, top_p=0.9, pad_id=PAD,
                     generator=torch.Generator().manual_seed(5)) for _ in range(2))
    assert a == b and a != plain
    print("ok  stop tokens and stop strings end a row (and only that row); seeded sampling repeats")


CONVERSATIONS = [
    [{"role": "user", "content": "w10 w11"}, {"role": "assistant", "content": "w20 w21 w22"}],
    [{"role": "system", "content": "w5"}, {"role": "user", "content": "w12"},
     {"role": "assistant", "content": "w30 w31 w32 w33 w34"}],
    [{"role": "user", "content": "w13 w14 w15"}, {"role": "assistant", "content": "w40"},
     {"role": "user", "content": "w16"}, {"role": "assistant", "content": "w41 w42"}],
]


def chat_source(root: str, seq_len: int = 32, **spec):
    path = os.path.join(root, f"chat_{len(os.listdir(root))}.jsonl")
    with open(path, "w") as f:
        f.writelines(json.dumps({"messages": m}) + "\n" for m in CONVERSATIONS)
    return open_source({"path": path, "messages_field": "messages", **spec},
                       RowConfig(seq_len, TOK, EOS, PAD, -100, None), 16, 1)


def test_chat_rendering(root: str):
    """the inference prompt is a prefix of the text (and tokens) training rendered."""
    for template in (None, QWEN3_TEMPLATE):
        if template is not None:
            try:
                import jinja2  # noqa: F401
            except ImportError:
                print("skip chat rendering with a jinja template: jinja2 is not installed")
                continue
        src = chat_source(root, **({"chat_template": template} if template else {}))
        chat = ChatFormat(TOK, template, None, "<|endoftext|>", "<|fim_pad|>")
        assert chat.stop_ids() == {END_ID, EOS}
        for conversation in CONVERSATIONS:
            trained, spans = src.formatter.render(conversation)
            turns = [i for i, m in enumerate(conversation) if m["role"] == "assistant"]
            assert len(turns) == len(spans)
            for turn, (start, end) in zip(turns, spans, strict=True):
                prompt = chat.render(conversation[:turn])
                # the supervised span starts where the prompt ends
                assert trained[:start] == prompt, (trained, prompt)
                body = trained[start:end]
                assert body.endswith(conversation[turn]["content"] + END)
                # the qwen3 template opens a final turn with an empty think
                # block: part of what the model generates, not of the prompt
                extra = body.removesuffix(conversation[turn]["content"] + END)
                assert extra == ("<think>\n\n</think>\n\n"
                                 if template and turn == len(conversation) - 1 else ""), extra
                ids = chat.encode(conversation[:turn])
                assert TOK.encode(trained, add_special_tokens=False).ids[:len(ids)] == ids
        for bad in ([], [{"role": "user", "content": f"x {END}"}], [{"role": "bot", "content": "x"}]):
            try:
                chat.render(bad)
            except InvalidConversation:
                pass
            else:
                raise AssertionError(f"rendered {bad}")
    # from a run config: the source's own template, or an override
    config = {"data": {"source": {"path": "x", "messages_field": "messages"},
                       "tokenizer": "unused", "eos_token": "<|endoftext|>", "pad_token": "<|fim_pad|>"}}
    assert ChatFormat.from_config(config, TOK).template is None
    assert chat_cli.conversation_source({"data": {"source": "plain/text"}}) == {}
    try:
        import jinja2  # noqa: F401
    except ImportError:
        pass
    else:
        config["data"]["source"]["chat_template"] = QWEN3_TEMPLATE
        assert ChatFormat.from_config(config, TOK).template is not None
        try:
            from transformers import PreTrainedTokenizerFast
        except ImportError:
            pass
        else:
            with open(QWEN3_TEMPLATE) as f:
                reference = PreTrainedTokenizerFast(tokenizer_object=TOK, chat_template=f.read())
            chat = ChatFormat.from_config(config, TOK)
            for conversation in CONVERSATIONS:
                assert chat.render(conversation[:-1]) == reference.apply_chat_template(
                    conversation[:-1], tokenize=False, add_generation_prompt=True)
    print("ok  chat prompt == the training rendering up to the assistant turn "
          "(ChatML and the qwen3 jinja template)")


def sft_model(root: str):
    """a tiny llama3 overfit on CONVERSATIONS exactly as the loader presents them."""
    # seq_len fits the longest conversation and no two: each row starts one,
    # which is the context a conversation has at inference (the trainer's
    # doc_mask gives packed rows the same)
    src = chat_source(root, seq_len=28, whole_conversations=True)
    batch = src.fetch(src.blocks[0])
    ids = torch.from_numpy(batch["input_ids"].astype("int64"))
    assert ids.shape == (len(CONVERSATIONS), 28) and (ids[:, 0] == TOK.token_to_id(START)).all()
    labels = torch.from_numpy(batch["labels"])
    torch.manual_seed(0)
    model = build_model("llama3", MODELS["llama3"][0])
    model.init_weights()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    for _ in range(400):
        loss = F.cross_entropy(model(ids)[:, :-1].flatten(0, 1), labels[:, 1:].flatten(),
                               ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if loss.item() < 1e-3:
            break
    assert loss.item() < 1e-2, f"the tiny sft model did not fit: loss {loss.item()}"
    return model.eval()


@torch.no_grad()
def test_chat_generation(model):
    chat = ChatFormat(TOK, None, None, "<|endoftext|>", "<|fim_pad|>")
    # every assistant turn of every conversation, from the messages before it
    cases = [(c[:i], m["content"]) for c in CONVERSATIONS for i, m in enumerate(c)
             if m["role"] == "assistant"]
    assert len(cases) == 4
    budget = 12
    for kv_cache in (False, True):
        for messages, want in cases:
            assert reply(model, chat, messages, budget, kv_cache=kv_cache, pad_id=PAD) == want
            new = generate_ids(model, [chat.encode(messages)], budget, stop_ids=chat.stop_ids(),
                               kv_cache=kv_cache)[0]
            # stopped at the end of the turn, not at the budget
            assert new[-1] == END_ID and len(new) == len(want.split()) + 1 < budget, new
        # one ragged batch
        got = reply(model, chat, [m for m, _ in cases], budget, kv_cache=kv_cache, pad_id=PAD)
        assert got == [want for _, want in cases], got
    # without the end-of-turn stop the model runs on into the next turn / eos
    free = generate_ids(model, [chat.encode(cases[0][0])], budget)[0]
    assert len(free) == budget and END_ID in free[:-1]
    # a stop string inside the reply cuts it; the template's stops still apply
    assert reply(model, chat, cases[1][0], budget, stop_strings=["w32"]) == "w30 w31 "
    # the text-continuation path does not know the template: no assistant header
    assert chat.render(cases[0][0]).endswith(f"{START}assistant\n")
    print(f"ok  chat: a tiny sft llama3 reproduces all {len(cases)} trained assistant turns and "
          "stops at <|im_end|>, alone and batched, with and without kv cache")


def test_cli(root: str, model):
    tokenizer = os.path.join(root, "tokenizer.json")
    TOK.save(tokenizer)
    base = {
        "model": {"name": "llama3", "config": MODELS["llama3"][0]},
        "mesh": {"dp": 1},
        "optimizer": {"name": "adamw", "config": {"lr": 1e-3},
                      "scheduler": {"type": "wsd", "warmup_ratio": 0.1, "decay_ratio": 0.1,
                                    "total_steps": 10}},
        "objective": {"name": "AR", "config": {}},
        "data": {"source": {"path": os.path.join(root, "chat_0.jsonl"), "messages_field": "messages"},
                 "tokenizer": tokenizer, "eos_token": "<|endoftext|>", "pad_token": "<|fim_pad|>",
                 "global_batch_size": 2, "micro_batch_size": 2, "seq_len": 32},
        "checkpointing": {"save_steps": 10, "dir": os.path.join(root, "ckpt")},
        "run_name": "tiny_sft",
    }
    config = os.path.join(root, "tiny_sft.json")
    with open(config, "w") as f:
        json.dump(base, f)
    checkpointer = Checkpointer(checkpoint_dir(base))
    checkpointer.save_model(model, 3)
    checkpointer.commit(3)

    def run(*args) -> str:
        argv, out = sys.argv, io.StringIO()
        sys.argv = ["chat", "--config", config, "--step", "3", "--temperature", "0", *args]
        try:
            with contextlib.redirect_stdout(out):
                chat_cli.main()
        finally:
            sys.argv = argv
        return out.getvalue()

    # chat mode is the default for a conversation source
    prompts = os.path.join(root, "prompts.jsonl")
    cases = [(c[:-1], c[-1]["content"]) for c in CONVERSATIONS]
    with open(prompts, "w") as f:
        f.write(json.dumps(cases[0][0]) + "\n")
        f.write(json.dumps({"messages": cases[1][0][1:]}) + "\n\n")  # its system turn: --system
        f.write(json.dumps({"messages": cases[2][0]}) + "\n")
    assert read_prompts(prompts, True) == [cases[0][0], cases[1][0][1:], cases[2][0]]
    out = os.path.join(root, "replies.jsonl")
    printed = run("--prompts", prompts, "--batch-size", "2", "--max-new-tokens", "12",
                  "--kv-cache", "--out", out)
    with open(out) as f:
        rows = [json.loads(line) for line in f]
    # --system was not given, so the second conversation is not the trained one
    assert [r["completion"] for r in rows][::2] == [cases[0][1], cases[2][1]], rows
    assert printed.split("\n\n")[0] == cases[0][1]
    with open(prompts, "w") as f:
        f.write("w12\n")  # a bare line is one user message
    printed = run("--prompts", prompts, "--system", "w5", "--max-new-tokens", "12")
    assert printed.strip() == cases[1][1], printed
    # every sampling flag at once, seeded
    flags = ("--prompts", prompts, "--system", "w5", "--temperature", "0.7", "--top-k", "10",
             "--top-p", "0.9", "--seed", "1", "--stop", "w33", "--stop-token", END,
             "--stop-token", str(EOS))
    assert run(*flags) == run(*flags)
    # --no-chat: plain continuation of the text, as before, eos as the stop
    printed = run("--prompts", prompts, "--no-chat", "--max-new-tokens", "5", "--top-p", "0.9")
    assert printed.strip().startswith("w12") and len(printed.split()) <= 6, printed
    # the repl: two turns of one conversation, then /reset
    stdin, sys.stdin = sys.stdin, io.StringIO("w13 w14 w15\nw16\n/reset\nw10 w11\n")
    try:
        printed = run("--max-new-tokens", "12")
    finally:
        sys.stdin = stdin
    replies = [line for line in printed.replace(">>> ", "").splitlines()[1:] if line.strip()]
    assert replies == ["w40", "w41 w42", "w20 w21 w22"], printed
    print("ok  cli: --prompts batches (chat and --no-chat), --system, sampling and stop flags, "
          "the multi-turn repl")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float32)
    test_sampling()
    test_batched_greedy()
    test_padded_logits()
    test_stops()
    with tempfile.TemporaryDirectory() as root:
        test_chat_rendering(root)
        model = sft_model(root)
        test_chat_generation(model)
        test_cli(root, model)
    print("all inference tests passed")
