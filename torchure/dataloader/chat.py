"""
conversation rows (SFT): adapt a dataset's records to OpenAI-style messages,
render them to ChatML text, and supervise the assistant turns.

    adapt    FORMATS[spec.format]: a record's messages -> (messages, tools).
             "openai" (the default) takes {role, content[, tool_calls]} with
             system/user/assistant/tool roles; "dolci" maps
             allenai/Dolci-Instruct-SFT's functions / function_calls /
             environment turns onto tools / tool_calls / tool.
    render   spec.chat_template unset: plain ChatML, text turns only, no jinja2.
             "tokenizer": the template shipped with data.tokenizer's repo, or
             a path to a .jinja file. the template decides how tools, calls
             and tool results become text, so it is the model's own format.
    label    every `<|im_start|>assistant\\n` turn is supervised from its body
             through its `<|im_end|>`; headers, other turns, the separating
             eos and padding have ignored labels.
    pack     conversations, each followed by eos, concatenated and cut into
             seq_len rows (a long one continues on the next row). with
             spec.whole_conversations no conversation is cut: a block's
             conversations are best-fit into rows, longest first, the rest of
             a row is padding, and one longer than seq_len is dropped.

a record that cannot be adapted or rendered raises InvalidConversation, or
is dropped with one warning per reason when spec.skip_invalid is set.
"""

import ast
import hashlib
import json
import os
import re
import warnings

import numpy as np

START, END = "<|im_start|>", "<|im_end|>"
_ASSISTANT = re.compile(re.escape(START) + r"assistant\n(.*?" + re.escape(END) + ")", re.S)
ROLES = ("system", "user", "assistant", "tool")


class InvalidConversation(ValueError):
    pass


def _openai(messages) -> tuple[list[dict], None]:
    if not isinstance(messages, list) or not messages:
        raise InvalidConversation("a conversation must be a nonempty list of role/content messages")
    out = []
    for message in messages:
        if not isinstance(message, dict):
            raise InvalidConversation("each conversation message must be a role/content object")
        role, content, calls = message.get("role"), message.get("content"), message.get("tool_calls")
        if calls and role != "assistant":
            raise InvalidConversation("tool calls outside an assistant message")
        if role not in ROLES or not (isinstance(content, str) or content is None and calls):
            raise InvalidConversation(
                "messages need system/user/assistant/tool roles and text content")
        out.append({"role": role, "content": content or ""} | ({"tool_calls": calls} if calls else {}))
    return out, None


# every Dolci tool conversation opens with this; the chat template writes its own
_DOLCI_SYSTEM = ("You are a helpful function-calling AI assistant. You are provided with "
                 "function signatures within <functions>")
_CALL = re.compile(r"([^()]+)\((.*)\)", re.S)
_JSON_NAMES = {"true": True, "false": False, "null": None}


class _JsonNames(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.Constant(_JSON_NAMES[node.id]) if node.id in _JSON_NAMES else node


def _dolci_calls(text: str) -> list[dict]:
    """`name(arg=literal, ...)`, one call per line, as OpenAI tool calls."""
    calls = []
    for line in filter(None, map(str.strip, text.splitlines())):
        match = _CALL.fullmatch(line)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)  # "\d" in an argument string
                node = ast.parse(f"f({match[2]})", mode="eval").body
            if not isinstance(node, ast.Call) or node.args or any(k.arg is None for k in node.keywords):
                raise ValueError(line)
            arguments = {k.arg: ast.literal_eval(_JsonNames().visit(k.value)) for k in node.keywords}
        except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
            raise InvalidConversation("unparseable function call") from exc
        calls.append({"type": "function",
                      "function": {"name": match[1].strip(), "arguments": arguments}})
    return calls


def _dolci(messages) -> tuple[list[dict], list | None]:
    if not isinstance(messages, list):
        raise InvalidConversation("a conversation must be a nonempty list of role/content messages")
    out, tools = [], None
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            raise InvalidConversation("each conversation message must be a role/content object")
        role, content = message.get("role"), message.get("content")
        calls = message.get("function_calls")
        calls = None if calls == "null" else calls
        if message.get("functions"):
            if i or role != "system":
                raise InvalidConversation("functions outside the first system message")
            try:
                tools = json.loads(message["functions"])
            except ValueError as exc:
                raise InvalidConversation("functions are not json") from exc
            if isinstance(content, str) and content.startswith(_DOLCI_SYSTEM):
                continue
        if calls and role != "assistant":
            raise InvalidConversation("tool calls outside an assistant message")
        out.append({"role": "tool" if role == "environment" else role, "content": content}
                   | ({"tool_calls": _dolci_calls(calls)} if calls else {}))
    return _openai(out)[0], tools


FORMATS = {"openai": _openai, "dolci": _dolci}


def _chatml(messages: list[dict], tools) -> str:
    if tools or any(m["role"] == "tool" or "tool_calls" in m for m in messages):
        raise InvalidConversation("tool conversations need a chat_template")
    return "".join(f"{START}{m['role']}\n{m['content']}{END}\n" for m in messages)


def load_template(name: str, tokenizer_name: str | None) -> str:
    """spec.chat_template: a .jinja path, or "tokenizer" for data.tokenizer's own."""
    if name != "tokenizer":
        with open(name, encoding="utf-8") as f:
            return f.read()
    assert tokenizer_name, 'chat_template "tokenizer" needs data.tokenizer'
    if os.path.isfile(tokenizer_name):
        def find(filename):
            path = os.path.join(os.path.dirname(tokenizer_name), filename)
            return path if os.path.isfile(path) else None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
        repo, _, revision = tokenizer_name.partition("@")

        def find(filename):
            try:
                return hf_hub_download(repo, filename, revision=revision or None)
            except EntryNotFoundError:
                return None
    if path := find("chat_template.jinja"):
        return load_template(path, None)
    if path := find("tokenizer_config.json"):
        with open(path, encoding="utf-8") as f:
            template = json.load(f).get("chat_template")
        if isinstance(template, str):
            return template
    raise ValueError(f"tokenizer {tokenizer_name!r} ships no chat template")


def compile_template(source: str):
    """the jinja environment transformers renders chat templates in."""
    try:
        import jinja2.ext
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as exc:
        raise ImportError("chat templates need the optional dependency: uv sync --extra sft") from exc

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(source)


class ChatRows:
    keys = ("input_ids", "labels")

    def __init__(self, rows, spec, dtype, tokenizer_name: str | None = None):
        self.cfg, self.spec, self.dtype = rows, spec, dtype
        self.field = spec.messages_field
        assert rows.pad_id is not None, "conversation sources need a pad token"
        for special in (START, END):
            assert rows.tokenizer.token_to_id(special) is not None, (
                f"conversation sources use ChatML and require token {special!r}"
            )
        self.adapt = FORMATS[spec.format or "openai"]
        self.template = (load_template(spec.chat_template, tokenizer_name)
                         if spec.chat_template else None)
        self._compiled = None
        if self.template is not None:
            self._jinja()  # a bad template or a missing jinja2 fails at startup
        self.dropped: dict[str, int] = {}

    def __getstate__(self):
        return self.__dict__ | {"_compiled": None}  # worker processes recompile

    def _jinja(self):
        if self._compiled is None:
            self._compiled = compile_template(self.template)
        return self._compiled

    def fingerprint(self) -> dict:
        """only non-default options, so existing sources keep their fingerprint."""
        out = {key: getattr(self.spec, key)
               for key in ("format", "whole_conversations", "skip_invalid")
               if getattr(self.spec, key)}
        if self.template is not None:
            out["chat_template"] = hashlib.sha256(self.template.encode()).hexdigest()
        return out

    def render(self, record) -> tuple[str, list[tuple[int, int]]]:
        """a record's text and the character spans of its supervised assistant turns."""
        messages, tools = self.adapt(record)
        try:
            raw = json.dumps([messages, tools], ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise InvalidConversation("messages or tools are not json") from exc
        if START in raw or END in raw:
            raise InvalidConversation("ChatML markers inside message content")
        if self.template is None:
            text = _chatml(messages, tools)
        else:
            tok = self.cfg.tokenizer
            try:
                text = self._jinja().render(
                    messages=messages, tools=tools, add_generation_prompt=False,
                    eos_token=tok.id_to_token(self.cfg.eos_id),
                    pad_token=tok.id_to_token(self.cfg.pad_id),
                )
            except Exception as exc:
                raise InvalidConversation("the chat template rejected the conversation") from exc
        spans = [m.span(1) for m in _ASSISTANT.finditer(text)]
        if not spans:
            raise InvalidConversation("a training conversation needs at least one assistant message")
        return text, spans

    def _drop(self, reason: str) -> None:
        if reason not in self.dropped:
            warnings.warn(f"{self.spec.path}: dropping conversations: {reason} "
                          "(reported once per fetch process)", stacklevel=2)
        self.dropped[reason] = self.dropped.get(reason, 0) + 1

    def encode(self, records: list) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        per conversation that renders: its tokens, eos included, and which of
        them are supervised. also what fixed token subsets cache (replay.py).
        """
        cfg, L = self.cfg, self.cfg.seq_len
        rendered = []
        for record in records:
            try:
                rendered.append(self.render(record))
            except InvalidConversation as exc:
                if not self.spec.skip_invalid:
                    raise
                self._drop(str(exc))
        encodings = cfg.tokenizer.encode_batch([text for text, _ in rendered],
                                               add_special_tokens=False)
        ids, keeps = [], []
        for (_, spans), enc in zip(rendered, encodings, strict=True):
            if self.spec.whole_conversations and len(enc.ids) + 1 > L:
                self._drop(f"longer than seq_len {L}")
                continue
            # eos is distinct from im_end: doc masking separates conversations, not turns.
            tokens = np.array(enc.ids + [cfg.eos_id], dtype=np.int64)
            offsets = np.array(enc.offsets, dtype=np.int64).reshape(-1, 2)
            keep = np.zeros(len(tokens), dtype=bool)
            for start, end in spans:
                keep[:-1] |= (offsets[:, 0] >= start) & (offsets[:, 1] <= end)
            ids.append(tokens)
            keeps.append(keep)
        return ids, keeps

    def rows(self, records: dict[str, list]) -> dict[str, np.ndarray]:
        cfg, L = self.cfg, self.cfg.seq_len
        ids, keeps = self.encode(records[self.field])
        labels = [np.where(keep, tokens, cfg.ignore_index)
                  for tokens, keep in zip(ids, keeps, strict=True)]
        if not self.spec.whole_conversations:
            pad = -sum(map(len, ids)) % L
            ids.append(np.full(pad, cfg.pad_id, dtype=np.int64))
            labels.append(np.full(pad, cfg.ignore_index, dtype=np.int64))
            return {
                "input_ids": np.concatenate(ids).astype(self.dtype).reshape(-1, L),
                "labels": np.concatenate(labels).reshape(-1, L),
            }
        # best fit, longest first: each conversation goes to the fullest row with room
        space = np.empty(len(ids), dtype=np.int64)
        placed, n = [], 0
        for i in sorted(range(len(ids)), key=lambda i: -len(ids[i])):
            fits = np.flatnonzero(space[:n] >= len(ids[i]))
            if len(fits):
                row = fits[np.argmin(space[fits])]
            else:
                row, n = n, n + 1
                space[row] = L
            placed.append((row, L - space[row], i))
            space[row] -= len(ids[i])
        out = {"input_ids": np.full((n, L), cfg.pad_id, dtype=self.dtype),
               "labels": np.full((n, L), cfg.ignore_index, dtype=np.int64)}
        for row, at, i in placed:
            out["input_ids"][row, at:at + len(ids[i])] = ids[i]
            out["labels"][row, at:at + len(ids[i])] = labels[i]
        return out
