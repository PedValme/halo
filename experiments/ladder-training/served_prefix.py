"""Served-prefix check and trained-token count for SFT rows: plain jinja2, the run's chat template, the pinned tokenizer.

    python served_prefix.py out/r7/rows.jsonl [more.jsonl ...] [--tokenizer <hub id or dir>] [--show 2]

For every row the prompt serving sends before the last assistant turn, render(served history of messages[:-1],
add_generation_prompt=True) with thinking on, must be an exact string prefix of the training render, render(messages).
The served history is the row's history as the ladder driver and lm-eval send it: earlier assistant turns carry no
reasoning, and turns with tool calls carry no text (the served model emits calls without it). A last turn with text
beside tool calls also fails: serving never produces one. Exits 1 listing the failures.

Trained tokens are the last assistant turn's span under `train_on_last_assistant_only`: everything after the last
`<tool_response|>` when the turn continues a tool loop, else after the last `<|turn>model\n`, counted with the tokenizer
as len(full) - len(text before the span). Total tokens are the whole render's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TEMPLATE = REPO / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
REVISION = "f1e06dc520982d9b9edd76859fdb7ab209449949"
MARKER = "<|turn>model\n"
REPLY_CLOSE = "<tool_response|>"


def _raise(message):
    raise ValueError(message)


class Renderer:
    """The chat template under the jinja2 settings transformers' apply_chat_template uses."""

    def __init__(self, template_text: str, bos_token: str = "<bos>"):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.globals["raise_exception"] = _raise
        self.template = env.from_string(template_text)
        self.bos_token = bos_token

    def render(self, messages, tools=None, add_generation_prompt=False) -> str:
        return self.template.render(messages=messages, tools=tools or None, bos_token=self.bos_token,
                                    add_generation_prompt=add_generation_prompt)


def served_history(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if m["role"] == "assistant":
            m = {k: v for k, v in m.items() if k not in ("reasoning_content", "reasoning")}
            if m.get("tool_calls"):
                m["content"] = ""
        out.append(m)
    return out


def row_tools(row: dict):
    tools = row.get("tools")
    return json.loads(tools) if isinstance(tools, str) else tools


def trained_span_start(text: str) -> int:
    cut = text.rfind(REPLY_CLOSE)
    if cut != -1 and "<|turn>" not in text[cut:]:
        return cut + len(REPLY_CLOSE)
    return text.rfind(MARKER) + len(MARKER)


def check_row(renderer: Renderer, row: dict) -> tuple[str | None, str]:
    """(None or why the row fails, the full render)."""
    messages, tools = row["messages"], row_tools(row)
    full = renderer.render(messages, tools)
    last = messages[-1]
    if last.get("role") != "assistant":
        return "last message is not an assistant turn", full
    if last.get("tool_calls") and (last.get("content") or "").strip():
        return "last turn has text beside tool calls", full
    prompt = renderer.render(served_history(messages[:-1]), tools, add_generation_prompt=True)
    if not full.startswith(prompt):
        n = next((i for i, (a, b) in enumerate(zip(prompt, full)) if a != b), min(len(prompt), len(full)))
        return "served prompt is not a prefix (differs at char %d: prompt %r vs row %r)" % (
            n, prompt[n:n + 40], full[n:n + 40]), full
    return None, full


def row_tokens(full: str, count) -> tuple[int, int]:
    """(trained, total) tokens of a rendered row."""
    total = count(full)
    return total - count(full[:trained_span_start(full)]), total


def load_tokenizer(name: str):
    from transformers import AutoTokenizer  # noqa: PLC0415 (only the token counts need it)
    is_dir = Path(name).expanduser().is_dir()
    return AutoTokenizer.from_pretrained(str(Path(name).expanduser()) if is_dir else name,
                                         **({} if is_dir else {"revision": REVISION}))


def token_counter(tokenizer):
    return lambda text: len(tokenizer(text, add_special_tokens=False)["input_ids"])


def check_rows(rows: list[dict], renderer: Renderer, count=None) -> dict:
    """Failures (row index, why) and, with a counter, trained and total tokens per row."""
    failures, trained, total = [], [], []
    for i, row in enumerate(rows):
        why, full = check_row(renderer, row)
        if why:
            failures.append((i, why))
        if count:
            t, n = row_tokens(full, count)
            trained.append(t)
            total.append(n)
    return {"rows": len(rows), "failures": failures, "trained": trained, "total": total}


def read_rows(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summary(result: dict) -> dict:
    out = {"rows": result["rows"], "prefix_failures": len(result["failures"])}
    if result["trained"]:
        out.update(trained_tokens=sum(result["trained"]), total_tokens=sum(result["total"]),
                   trained_per_row=round(sum(result["trained"]) / len(result["trained"])))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+")
    ap.add_argument("--tokenizer", default=MODEL, help="hub id (loaded at revision %s) or a local folder" % REVISION)
    ap.add_argument("--no-tokens", action="store_true", help="prefix check only, no tokenizer")
    ap.add_argument("--show", type=int, default=0, help="print the trained span of the first N rows of each file")
    ap.add_argument("--cross-check", type=int, default=20,
                    help="compare this many renders per file with the tokenizer's apply_chat_template")
    args = ap.parse_args(argv)
    template = TEMPLATE.read_text()
    tok = None if args.no_tokens else load_tokenizer(args.tokenizer)
    renderer = Renderer(template, tok.bos_token if tok else "<bos>")
    count = token_counter(tok) if tok else None
    failed = False
    for path in args.data:
        rows = read_rows(path)
        result = check_rows(rows, renderer, count)
        mismatched = 0
        if tok:
            for row in rows[:args.cross_check]:
                ours = renderer.render(row["messages"], row_tools(row))
                theirs = tok.apply_chat_template(row["messages"], tools=row_tools(row) or None, chat_template=template,
                                                 tokenize=False)
                mismatched += ours != theirs
        for i in range(min(args.show, len(rows))):
            full = renderer.render(rows[i]["messages"], row_tools(rows[i]))
            print("--- %s row %d trains:\n%r" % (path, i, full[trained_span_start(full):][:1500]))
        print(json.dumps({"file": str(path), **summary(result),
                          **({"render_vs_tokenizer_mismatches": mismatched} if tok else {})}), flush=True)
        for i, why in result["failures"][:50]:
            print("  FAIL row %d: %s" % (i, why))
        failed |= bool(result["failures"]) or bool(mismatched)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
