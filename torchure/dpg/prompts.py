"""
prompt and text loaders for DPG without huggingface `datasets`.

reads parquet (via pyarrow, including the paper's `wikipedia_train.parquet`
schema with chat-message `prompt` lists and `extra_info.prompt_id`), jsonl,
or plain text files.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import pyarrow.parquet as pq


@dataclass(frozen=True)
class PromptItem:
    """one prompt fed to the generator policy."""

    prompt_id: str
    # either a raw string (text continuation) or chat messages [{"role", "content"}]
    content: str | list[dict[str, str]]


def load_prompts(
    path: str | Path,
    *,
    prompt_field: str = "prompt",
    max_rows: int | None = None,
) -> list[PromptItem]:
    """load prompts from a `.parquet`, `.jsonl`, or `.txt` file."""
    p = Path(path)
    suffix = p.suffix.lower()
    items: list[PromptItem] = []

    if suffix == ".parquet":
        table = pq.read_table(p)
        cols = set(table.column_names)
        assert prompt_field in cols, f"{p}: column {prompt_field!r} not in {sorted(cols)}"
        prompt_col = table[prompt_field]
        extra_col = table["extra_info"] if "extra_info" in cols else None
        id_col = table["prompt_id"] if "prompt_id" in cols else None

        n = table.num_rows if max_rows is None else min(table.num_rows, max_rows)
        for i in range(n):
            raw = prompt_col[i].as_py()
            pid = str(i)
            if id_col is not None and id_col[i].as_py() is not None:
                pid = str(id_col[i].as_py())
            elif extra_col is not None:
                info = extra_col[i].as_py()
                if isinstance(info, dict) and info.get("prompt_id") is not None:
                    pid = str(info["prompt_id"])
            items.append(PromptItem(prompt_id=pid, content=raw))
        return items

    if suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_rows is not None and len(items) >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if isinstance(row, str):
                    items.append(PromptItem(prompt_id=str(i), content=row))
                elif isinstance(row, list):
                    items.append(PromptItem(prompt_id=str(i), content=row))
                else:
                    content = row.get(prompt_field) or row.get("messages") or row.get("text")
                    assert content is not None, f"{p}:{i + 1}: missing prompt field"
                    pid = str(row.get("prompt_id", i))
                    items.append(PromptItem(prompt_id=pid, content=content))
        return items

    # plain text: one prompt per non-empty line
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows is not None and len(items) >= max_rows:
                break
            text = line.rstrip("\n")
            if text:
                items.append(PromptItem(prompt_id=str(i), content=text))
    return items


def load_text_lines(
    path: str | Path,
    *,
    text_field: str = "text",
    max_rows: int | None = None,
) -> list[str]:
    """load plain text strings for a validation LM target from parquet/jsonl/txt."""
    p = Path(path)
    suffix = p.suffix.lower()
    texts: list[str] = []

    if suffix == ".parquet":
        table = pq.read_table(p)
        cols = set(table.column_names)
        if text_field in cols:
            col = table[text_field]
            n = table.num_rows if max_rows is None else min(table.num_rows, max_rows)
            return [str(col[i].as_py()) for i in range(n)]
        # support prompt+completion benchmark schemas
        if "prompt" in cols and "completion" in cols:
            n = table.num_rows if max_rows is None else min(table.num_rows, max_rows)
            return [
                f"{table['prompt'][i].as_py()}{table['completion'][i].as_py()}"
                for i in range(n)
            ]
        raise KeyError(f"{p}: column {text_field!r} not in {sorted(cols)}")

    if suffix == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for line in f:
                if max_rows is not None and len(texts) >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if isinstance(row, str):
                    texts.append(row)
                elif text_field in row:
                    texts.append(str(row[text_field]))
                elif "prompt" in row and "completion" in row:
                    texts.append(f"{row['prompt']}{row['completion']}")
                else:
                    raise KeyError(f"{p}: missing {text_field!r} in jsonl row")
        return texts

    with open(p, encoding="utf-8") as f:
        for line in f:
            if max_rows is not None and len(texts) >= max_rows:
                break
            text = line.rstrip("\n")
            if text:
                texts.append(text)
    return texts


def render_prompt_ids(
    prompt: PromptItem,
    tokenizer,
    *,
    chat_format=None,
    prompt_suffix: str = "",
    max_prompt_len: int = 1024,
) -> list[int]:
    """render one PromptItem to token ids, truncated on the right to `max_prompt_len`."""
    if isinstance(prompt.content, list):
        if chat_format is not None:
            text = chat_format.render(prompt.content)
        else:
            # fallback if no chat template is configured
            text = "\n".join(m.get("content", "") for m in prompt.content)
    else:
        text = prompt.content

    if prompt_suffix:
        text = text + prompt_suffix

    enc = tokenizer.encode(text, add_special_tokens=False)
    ids = enc.ids if hasattr(enc, "ids") else list(enc)
    if not ids:
        # generate_ids requires non-empty prompts
        ids = [0]
    # cutting a chat prompt would drop the assistant header the model
    # continues from: shorten the content instead (callers' job)
    assert not (chat_format is not None and len(ids) > max_prompt_len), (
        f"chat prompt is {len(ids)} tokens, over max_prompt_len={max_prompt_len}"
    )
    return ids[:max_prompt_len]
