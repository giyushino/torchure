"""
generation from a checkpoint: an interactive repl, or a file of prompts in
batches. two modes:

    text    continue the prompt (a base LM has no chat template)
    chat    render the conversation with the template the SFT data used
            (dataloader/chat.py: built-in ChatML, or the source's jinja
            chat_template), append the assistant header, and stop at
            <|im_end|>. the default when data.source is a conversation source

sampling: temperature, then top-k, then top-p; temperature 0 is greedy.
generation also stops at any --stop-token or --stop string. several prompts
run as one batch (generate_ids): identical to one at a time under greedy
decoding. pass --kv-cache for incremental decoding on causal Qwen3 and Llama3.

    uv run -m torchure.inference.chat \
        --config configs/examples/qwen3_dense_climbmix_ddp.json --step 42000
    uv run -m torchure.inference.chat --config configs/experiments/qwen3_sft.json --step 1000 \
        --kv-cache --top-p 0.9 --system "You are terse."
    uv run -m torchure.inference.chat --config configs/experiments/qwen3_sft.json --step 1000 \
        --prompts prompts.jsonl --batch-size 16 --temperature 0 --out replies.jsonl

docs/inference.md has the details.
"""
import argparse
import json
from collections.abc import Callable, Sequence

import torch

from torchure.dataloader.chat import (
    END,
    FORMATS,
    START,
    InvalidConversation,
    _chatml,
    compile_template,
    load_template,
)
from torchure.inference.common import load_config, load_model_and_tokenizer
from torchure.inference.kv_cache import CachedDecoder


def filter_logits(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """
    (..., vocab) logits with everything outside the sampling set at -inf.
    top_k keeps the k largest (ties with the k-th stay). top_p (nucleus)
    then keeps the smallest set of most likely tokens whose probability
    reaches top_p: a token goes when the tokens ahead of it already do.
    """
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p {top_p}: expected a probability mass in (0, 1]")
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1:
        ordered, order = logits.sort(dim=-1, descending=True)
        probs = ordered.softmax(dim=-1)
        ahead = probs.cumsum(dim=-1) - probs
        ordered = ordered.masked_fill(ahead >= top_p, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, ordered)
    return logits


def sample(logits: torch.Tensor, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0,
           generator: torch.Generator | None = None) -> torch.Tensor:
    """one token id per row of (batch, vocab) logits; temperature 0 is argmax."""
    logits = logits.float()
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = filter_logits(logits / temperature, top_k, top_p).softmax(dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate_ids(
    model,
    prompts: Sequence[Sequence[int]],
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_ids: Sequence[int] = (),
    stop: Callable[[int, list[int]], bool] | None = None,
    kv_cache: bool = False,
    pad_id: int = 0,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """
    the new tokens for each prompt (token id lists, any lengths), run as one
    batch. a row ends after a token in stop_ids (kept as its last token), or
    when stop(row, new_tokens) says so, or at max_new_tokens.

    rows of different lengths are padded with pad_id and masked, and
    positions count real tokens, so a row computes what it would alone:
      no cache   right padding through the model's own attention_mask path,
                 each row's logits read at its last real token. finished
                 rows leave the batch
      kv cache   left padding (kv_cache.py), so every row appends at the
                 same slot. finished rows stay, their output ignored
    """
    rows = [list(prompt) for prompt in prompts]
    assert rows and all(rows), "every prompt needs at least one token"
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    stops = set(stop_ids)
    new: list[list[int]] = [[] for _ in rows]
    active = list(range(len(rows)))
    widest = max(map(len, rows))
    ragged = min(map(len, rows)) != widest
    decoder = CachedDecoder(model, widest + max_new_tokens) if kv_cache else None

    for _ in range(max_new_tokens):
        if not active:
            break
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            if decoder is None:
                seqs = [rows[i] + new[i] for i in active]
                width = max(map(len, seqs))
                ids = torch.tensor([s + [pad_id] * (width - len(s)) for s in seqs], device=device)
                if all(len(s) == width for s in seqs):
                    logits = model(ids)[:, -1]
                else:
                    last = torch.tensor([len(s) - 1 for s in seqs], device=device)
                    mask = torch.arange(width, device=device)[None] <= last[:, None]
                    logits = model(ids, attention_mask=mask)[torch.arange(len(seqs)), last]
            elif not decoder.length:
                ids = torch.tensor([[pad_id] * (widest - len(r)) + r for r in rows], device=device)
                mask = None
                if ragged:
                    lengths = torch.tensor([len(r) for r in rows], device=device)
                    mask = torch.arange(widest, device=device)[None] >= widest - lengths[:, None]
                logits = decoder(ids, mask)
            else:
                # a finished row repeats its last token: it is never read again
                logits = decoder(torch.tensor([[row[-1]] for row in new], device=device))
        chosen = sample(logits, temperature, top_k, top_p, generator).tolist()
        if decoder is not None:
            chosen = [chosen[i] for i in active]
        remaining = []
        for i, token in zip(active, chosen, strict=True):
            new[i].append(token)
            if token not in stops and not (stop is not None and stop(i, new[i])):
                remaining.append(i)
        active = remaining
    return new


def cut_at(text: str, stop_strings: Sequence[str]) -> tuple[str, bool]:
    """(text up to the earliest stop string, whether one was found)."""
    found = [at for at in (text.find(s) for s in stop_strings if s) if at >= 0]
    return (text[:min(found)], True) if found else (text, False)


def generate(
    model,
    tokenizer,
    prompt: str | Sequence[str],
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: str | None = None,
    eos_id: int | None = None,
    kv_cache: bool = False,
    *,
    top_p: float = 1.0,
    stop_ids: Sequence[int] = (),
    stop_strings: Sequence[str] = (),
    generator: torch.Generator | None = None,
    pad_id: int = 0,
) -> str | list[str]:
    """
    text continuation: the prompt with its completion, for one prompt (a
    str back) or a batch of them (a list back). generation ends at eos_id,
    any of stop_ids, or once the completion contains one of stop_strings,
    which is cut off together with what follows it.
    `device` is unused (the model's own is): kept for existing callers.
    """
    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    encoded = [tokenizer.encode(text).ids for text in prompts]
    stops = set(stop_ids) | ({eos_id} if eos_id is not None else set())

    def text_of(row, tokens):
        """(the prompt, its completion up to a stop string, whether one was found)."""
        head, full = tokenizer.decode(encoded[row]), tokenizer.decode(encoded[row] + tokens)
        # decoded together: a decoder may join or merge across the boundary
        if not full.startswith(head):
            head, full = "", full
        completion, cut = cut_at(full[len(head):], stop_strings)
        return head + completion, cut

    def stop(row, tokens):
        return text_of(row, tokens)[1]

    new = generate_ids(
        model, encoded, max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p,
        stop_ids=stops, stop=stop if stop_strings else None, kv_cache=kv_cache, pad_id=pad_id,
        generator=generator,
    )
    texts = [text_of(row, tokens)[0] for row, tokens in enumerate(new)]
    return texts[0] if isinstance(prompt, str) else texts


class ChatFormat:
    """
    conversations as the SFT data rendered them (dataloader/chat.py), plus
    the header of the assistant turn to generate.

    template: None for the built-in ChatML, else what the source's
    `chat_template` was: a .jinja path, or "tokenizer" for the one shipped
    with `tokenizer_name`.
    """

    def __init__(self, tokenizer, template: str | None = None, tokenizer_name: str | None = None,
                 eos_token: str | None = None, pad_token: str | None = None):
        self.tokenizer = tokenizer
        self.eos_token, self.pad_token = eos_token, pad_token
        self.end_id = tokenizer.token_to_id(END)
        assert self.end_id is not None and tokenizer.token_to_id(START) is not None, (
            f"chat mode uses ChatML and requires tokens {START!r} and {END!r}"
        )
        self.template = (compile_template(load_template(template, tokenizer_name))
                         if template else None)

    @classmethod
    def from_config(cls, config: dict, tokenizer, template: str | None = None) -> "ChatFormat":
        """the format of the run's conversation source; `template` overrides its chat_template."""
        data = config["data"]
        if template is None:
            template = conversation_source(config).get("chat_template")
        return cls(tokenizer, template, data["tokenizer"], data["eos_token"], data["pad_token"])

    def stop_ids(self) -> set[int]:
        """the end of the turn, and the eos that follows a whole conversation."""
        eos = self.tokenizer.token_to_id(self.eos_token) if self.eos_token else None
        return {self.end_id} | ({eos} if eos is not None else set())

    def render(self, messages: list[dict], tools: list | None = None) -> str:
        """the conversation so far, ending in the open assistant turn."""
        messages, _ = FORMATS["openai"](messages)
        raw = json.dumps([messages, tools], ensure_ascii=False)
        if START in raw or END in raw:  # as training rejects them
            raise InvalidConversation("ChatML markers inside message content")
        header = f"{START}assistant\n"
        if self.template is None:
            return _chatml(messages, tools) + header
        text = self.template.render(
            messages=messages, tools=tools, add_generation_prompt=True,
            eos_token=self.eos_token, pad_token=self.pad_token,
        )
        # the turns training supervised start with exactly this header
        assert text.endswith(header), (
            f"the chat template's generation prompt does not end in {header!r}"
        )
        return text

    def encode(self, messages: list[dict], tools: list | None = None) -> list[int]:
        # no added special tokens, as the training rows are encoded
        return self.tokenizer.encode(self.render(messages, tools), add_special_tokens=False).ids


def conversation_source(config: dict) -> dict:
    """data.source when it is a conversation source ({} otherwise, e.g. text or a mix)."""
    source = config["data"].get("source")
    return source if isinstance(source, dict) and source.get("messages_field") else {}


def reply(
    model,
    chat: ChatFormat,
    conversations: list,
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    stop_ids: Sequence[int] = (),
    stop_strings: Sequence[str] = (),
    kv_cache: bool = False,
    generator: torch.Generator | None = None,
    pad_id: int = 0,
) -> str | list[str]:
    """
    the assistant's next message for one conversation (a list of
    {role, content} messages; a str back) or a batch of them (a list back).
    ends at <|im_end|> / eos, which are not part of the returned text.
    """
    single = bool(conversations) and isinstance(conversations[0], dict)
    batch = [conversations] if single else conversations
    tokenizer = chat.tokenizer
    stops = chat.stop_ids() | set(stop_ids)

    def stop(_, tokens):
        return cut_at(tokenizer.decode(tokens), stop_strings)[1]

    new = generate_ids(
        model, [chat.encode(messages) for messages in batch], max_new_tokens,
        temperature=temperature, top_k=top_k, top_p=top_p, stop_ids=stops,
        stop=stop if stop_strings else None, kv_cache=kv_cache, pad_id=pad_id, generator=generator,
    )
    texts = []
    for tokens in new:
        if tokens and tokens[-1] in stops:
            tokens = tokens[:-1]
        texts.append(cut_at(tokenizer.decode(tokens), stop_strings)[0])
    return texts[0] if single else texts


def token_id(tokenizer, token: str) -> int:
    """a --stop-token: a token string in the vocabulary, or an integer id."""
    found = tokenizer.token_to_id(token)
    if found is None:
        assert token.isdecimal(), f"--stop-token {token!r} is not in the vocabulary"
        found = int(token)
    return found


def read_prompts(path: str, chat: bool) -> list:
    """
    one prompt per line. text mode: the line itself, or a json string (for
    newlines). chat mode: a json list of messages, {"messages": [...]}, or
    anything else as a single user message.
    """
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                value = line
            if chat:
                if isinstance(value, dict) and "messages" in value:
                    value = value["messages"]
                if not isinstance(value, list):
                    value = [{"role": "user", "content": value if isinstance(value, str) else line}]
            elif not isinstance(value, str):
                value = line
            prompts.append(value)
    return prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 is greedy")
    parser.add_argument("--top-k", type=int, default=50, help="0 turns it off")
    parser.add_argument("--top-p", type=float, default=1.0, help="nucleus mass; 1 turns it off")
    parser.add_argument("--kv-cache", action="store_true")
    parser.add_argument("--stop", action="append", default=[], metavar="STRING",
                        help="stop when the completion contains this text (repeatable)")
    parser.add_argument("--stop-token", action="append", default=[], metavar="TOKEN",
                        help="stop after this token: its string or its id (repeatable)")
    parser.add_argument("--chat", action=argparse.BooleanOptionalAction, default=None,
                        help="render the conversation template and stop at the end of the turn; "
                             "default: on when data.source is a conversation source")
    parser.add_argument("--chat-template", default=None,
                        help='a .jinja path or "tokenizer"; default: the source\'s chat_template')
    parser.add_argument("--system", default=None, help="chat mode: a system message")
    parser.add_argument("--prompts", default=None, metavar="FILE",
                        help="generate for every line of this file instead of the repl")
    parser.add_argument("--batch-size", type=int, default=8, help="prompts per batch (--prompts)")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="with --prompts: write {prompt, completion} json lines here")
    parser.add_argument("--seed", type=int, default=None, help="sampling seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model_and_tokenizer(config, args.step, device)
    eos_id = tokenizer.token_to_id(config["data"]["eos_token"])
    pad_id = tokenizer.token_to_id(config["data"]["pad_token"]) or 0
    generator = None
    if args.seed is not None:
        generator = torch.Generator(device).manual_seed(args.seed)
    chat_mode = bool(conversation_source(config)) if args.chat is None else args.chat
    chat = ChatFormat.from_config(config, tokenizer, args.chat_template) if chat_mode else None
    options = dict(
        top_p=args.top_p,
        stop_ids=[token_id(tokenizer, token) for token in args.stop_token],
        stop_strings=args.stop, kv_cache=args.kv_cache, generator=generator, pad_id=pad_id,
    )
    system = [{"role": "system", "content": args.system}] if args.system else []

    def run(prompts: list) -> list[str]:
        if chat is not None:
            return reply(model, chat, [system + p for p in prompts], args.max_new_tokens,
                         temperature=args.temperature, top_k=args.top_k, **options)
        return generate(model, tokenizer, prompts, args.max_new_tokens, args.temperature,
                        args.top_k, device, eos_id, **options)

    if args.prompts:
        prompts = read_prompts(args.prompts, chat_mode)
        # neighbours in length share a batch: less padding
        if chat is not None:
            lengths = [len(chat.encode(system + p)) for p in prompts]
        else:
            lengths = [len(tokenizer.encode(p).ids) for p in prompts]
        order = sorted(range(len(prompts)), key=lengths.__getitem__)
        completions = [""] * len(prompts)
        for at in range(0, len(order), args.batch_size):
            batch = order[at:at + args.batch_size]
            for i, text in zip(batch, run([prompts[i] for i in batch]), strict=True):
                completions[i] = text
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                for prompt, completion in zip(prompts, completions, strict=True):
                    f.write(json.dumps({"prompt": prompt, "completion": completion},
                                       ensure_ascii=False) + "\n")
        for completion in completions:
            print(completion)
            print()
        return

    kind = ("chat template -- type a message, /reset to start over" if chat_mode
            else "base model, no chat template -- type a prompt to continue")
    print(f"loaded {config['run_name']} @ step {args.step}. {kind}, ctrl-d to quit.\n")
    history: list[dict] = []
    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if chat_mode and prompt.strip() == "/reset":
            history.clear()
            continue
        if chat_mode:
            history.append({"role": "user", "content": prompt})
            completion = run([history])[0]
            history.append({"role": "assistant", "content": completion})
        else:
            completion = run([prompt])[0]
        print(completion)
        print()


if __name__ == "__main__":
    main()
