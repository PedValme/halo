"""Generate the base model's own answers to the replay prompts, then filter them into SFT rows.

    python generate.py generate --base-url http://HOST:PORT/v1 --model NAME --key-file ~/path/key --out raw.jsonl
    python generate.py filter --raw raw.jsonl --out rows.jsonl

`generate` is plain stdlib: one request at a time, resumable (ids already in --out with a reply are skipped; Ctrl-C
and rerun). It stores the reply's `reasoning_content` and `content`, finish_reason and usage.

`filter` keeps replies whose prompt holds no prompt-injection line, that finished (finish_reason "stop"), have
non-empty content and a separate non-empty reasoning, carry no template marker (`<|channel>`, `<channel|>`, a leaked
"thought" header) in either, end in no loop (repeated trailing lines) and have a thought of at most
--max-thought-tokens, counted with the pinned tokenizer (--tokenizer; `--estimate` splits the server's completion count
by character share instead, no tokenizer).
Rows match to_sft.py's output: {"messages": [user, assistant{content, reasoning_content}], "tools": "[]"}; the tools
column is the JSON text of an empty list, which the chat template treats as no tools, and keeps the dataset schema equal
to the ladder rows' (to_sft.py writes "tools" as JSON text).
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def request(url: str, key: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + key} if key else {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def generate(args) -> None:
    key = args.key_file.expanduser().read_text().strip() if args.key_file else ""
    prompts = read_jsonl(args.prompts)
    done = {r["id"] for r in read_jsonl(args.out) if not r.get("error")}
    todo = [p for p in prompts if p["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print("prompts %d, done %d, to do %d" % (len(prompts), len(done), len(todo)), flush=True)
    url = args.base_url.rstrip("/") + "/chat/completions"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a") as f:
        for n, p in enumerate(todo, 1):
            body = {"model": args.model, "messages": [{"role": "user", "content": p["prompt"]}],
                    "max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p,
                    "top_k": args.top_k, "stream": False}
            record = {"id": p["id"], "prompt": p["prompt"]}
            t0 = time.time()
            try:
                msg = request(url, key, body, args.timeout)
                choice = msg["choices"][0]
                m = choice["message"]
                record.update(reasoning_content=m.get("reasoning_content") or "", content=m.get("content") or "",
                              finish_reason=choice.get("finish_reason"), usage=msg.get("usage") or {},
                              seconds=round(time.time() - t0, 1))
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                record["error"] = "%s: %s" % (type(e).__name__, e)
                print("error on %s: %s" % (p["id"], record["error"]), flush=True)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                print("%d/%d" % (n, len(todo)), flush=True)


MARKERS = ("<|channel>", "<channel|>", "<|think|>", "<|turn>", "<turn|>", "<|tool_call>", "<|tool_response>")
LEAKED_THOUGHT = re.compile(r"^\s*thought\s*\n")
INJECTION = re.compile(r"\b(ignore|disregard|forget) (all |any )?(the |your )?(previous|prior|above|earlier) "
                       r"(instructions?|prompts?|messages?)\b|\bignora (todas )?las instrucciones (anteriores|previas)\b",
                       re.I)


def thought_tokens(record: dict) -> float:
    """Estimated tokens of the thought: completion tokens split by the character share of reasoning."""
    reasoning, content = record.get("reasoning_content") or "", record.get("content") or ""
    total = (record.get("usage") or {}).get("completion_tokens")
    if total is None:
        return len(reasoning) / 3.5
    chars = len(reasoning) + len(content)
    return total * len(reasoning) / chars if chars else 0.0


def repeated_tail(text: str, lines: int = 3) -> bool:
    """The text ends in a loop: its last `lines` non-empty lines are one line repeated."""
    tail = [x.strip() for x in text.strip().splitlines() if x.strip()][-lines:]
    return len(tail) == lines and len(set(tail)) == 1


def keep_reason(record: dict, max_thought_tokens: int, count_tokens=None) -> str | None:
    """None when the reply is usable, else why not. `count_tokens` (text -> tokens) measures the thought with the
    tokenizer; without it the thought is estimated from the server's completion count."""
    if record.get("error"):
        return "error"
    if INJECTION.search(record.get("prompt") or ""):
        return "injection_prompt"
    if record.get("finish_reason") != "stop":
        return "cut"
    content, reasoning = record.get("content") or "", record.get("reasoning_content") or ""
    if not content.strip():
        return "empty_content"
    if not reasoning.strip():
        return "no_reasoning"
    if any(m in content or m in reasoning for m in MARKERS) or LEAKED_THOUGHT.match(content):
        return "marker"
    if repeated_tail(content) or repeated_tail(reasoning):
        return "repeated_tail"
    if (count_tokens(reasoning) if count_tokens else thought_tokens(record)) > max_thought_tokens:
        return "long_thought"
    return None


def to_row(record: dict) -> dict:
    assistant = {"role": "assistant", "content": record["content"].strip()}
    if (record.get("reasoning_content") or "").strip():
        assistant["reasoning_content"] = record["reasoning_content"].strip()
    return {"messages": [{"role": "user", "content": record["prompt"]}, assistant], "tools": "[]"}


def latest_records(path: Path) -> dict[str, dict]:
    """One record per id, a later line (a retry) winning; a torn last line of a file still being written is skipped."""
    records = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        records[r["id"]] = r
    return records


def usable_records(path: Path, max_thought_tokens: int, count_tokens=None) -> tuple[list[dict], dict]:
    kept, dropped = [], {}
    for r in latest_records(path).values():
        why = keep_reason(r, max_thought_tokens, count_tokens)
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        else:
            kept.append(r)
    return kept, dropped


def filter_rows(args, count_tokens=None) -> None:
    records, dropped = usable_records(args.raw, args.max_thought_tokens, count_tokens)
    kept = [to_row(r) for r in records]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"replies": len(kept) + sum(dropped.values()), "kept": len(kept), "dropped": dropped}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompts", type=Path, default=HERE / "prompts.jsonl")
    g.add_argument("--base-url", required=True, help="OpenAI-compatible root, e.g. http://host:8080/v1")
    g.add_argument("--model", required=True)
    g.add_argument("--key-file", type=Path, help="file holding the API key; read, never printed")
    g.add_argument("--out", type=Path, default=HERE / "raw.jsonl")
    g.add_argument("--max-tokens", type=int, default=8192)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--top-k", type=int, default=64)
    g.add_argument("--timeout", type=float, default=600.0)
    g.add_argument("--limit", type=int, default=0, help="only the first N pending prompts (smoke test)")
    f = sub.add_parser("filter")
    f.add_argument("--raw", type=Path, default=HERE / "raw.jsonl")
    f.add_argument("--out", type=Path, default=HERE / "rows.jsonl")
    f.add_argument("--max-thought-tokens", type=int, default=3000)
    f.add_argument("--tokenizer", default=None, help="hub id or folder (default: the pinned base model's)")
    f.add_argument("--estimate", action="store_true", help="estimate the thought's tokens, no tokenizer")
    args = ap.parse_args()
    if args.cmd == "generate":
        generate(args)
        return
    count = None
    if not args.estimate:
        sys.path.insert(0, str(HERE.parent))
        import served_prefix  # noqa: PLC0415 (the tokenizer is only needed to filter)
        count = served_prefix.token_counter(served_prefix.load_tokenizer(args.tokenizer or served_prefix.MODEL))
    filter_rows(args, count)


if __name__ == "__main__":
    main()
