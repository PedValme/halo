"""Home-lab ladder episodes -> Halo SFT rows (OpenAI tool-call messages plus a tools column).

    python experiments/ladder-training/to_sft.py convert --results <run dir> --out rows.jsonl [filters]
    python experiments/ladder-training/to_sft.py check --data rows.jsonl --model <hub id or dir>   # in the Halo image

`convert` is plain Python. Each episode file holds `messages`, a list of phases; a phase is one session (system, the
user's request, the agent's tool loop) and becomes training rows under `--split`:

  phase  one row per phase. The ladder driver sends a local model its history without the reasoning of earlier
         assistant turns, so by default (`--history-reasoning strip`) only the row's last assistant message keeps
         its `reasoning_content`; every assistant message's tool calls and text still train.
  turn   one row per assistant message: the history before it with reasoning stripped, the message with its own.
         This is exactly what the model sees and writes at serving, but the history repeats in every row, so it
         costs several times the tokens; train it with `train_on_last_assistant_only: true`.

`--served-shape` (off by default, on for r7) keeps only rows serving can produce: text beside tool calls is cleared and
rows whose last turn has no reasoning or is empty are dropped (served_shape). served_prefix.py checks the result.

`check` renders rows through Halo's own training path (`tokenize_training_conversation`, the packed collator's span
policy and bounds) under the run's chat template, prints what trains, asserts that no tool reply trains and that
every tool call does, and counts the exact tokens of each split mode.
"""
import argparse
import json
import random
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
sys.path.insert(0, str(EXPERIMENTS / "task-ladder"))
from run import MAX_CALLS  # noqa: E402  (the per-phase call budget the eval gives each level)
CHAT_TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MARKER = "<|turn>model\n"
CHARS_PER_TOKEN = 3.5  # `check` measured 3.98 on these rows under Gemma's tokenizer; kept below it to stay safe


def load_tools() -> list[dict]:
    """The tool schemas the ladder serves the model: the home-lab world's TOOLS."""
    sys.path.insert(0, str(EXPERIMENTS / "homelab-ladder"))
    from homelab import HomelabWorld  # noqa: PLC0415 (the ladder is not a package)
    return HomelabWorld.TOOLS


def episodes_dir(results: Path) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    if (results / "episodes").is_dir():
        return results / "episodes", None
    tmp = tempfile.TemporaryDirectory(prefix="ladder-episodes-")
    with tarfile.open(results / "episodes.tar.xz") as tar:
        tar.extractall(tmp.name, filter="data")
    found = next(p for p in Path(tmp.name).rglob("*.json") if not p.name.startswith("._")).parent
    return found, tmp


def parse_arguments(text) -> dict:
    if isinstance(text, dict):
        return text
    if text is None or not str(text).strip():
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("tool-call arguments are not a JSON object: %r" % text[:200])
    return value


def clean_message(message: dict, keep_reasoning: bool) -> dict:
    """The message in the shape Halo's text path renders: arguments as mappings, reasoning only where kept."""
    role = message["role"]
    if role == "tool":
        return {"role": "tool", "tool_call_id": message["tool_call_id"], "content": message.get("content") or ""}
    if role != "assistant":
        return {"role": role, "content": message.get("content") or ""}
    out = {"role": "assistant", "content": message.get("content") or ""}
    if keep_reasoning and message.get("reasoning_content"):
        out["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["function"]["name"],
                                           "arguments": parse_arguments(c["function"].get("arguments"))}}
                             for c in message["tool_calls"]]
    return out


def phase_rows(phase: list[dict], split: str, history_reasoning: str) -> list[list[dict]]:
    """Training conversations from one phase, each ending on an assistant message."""
    last = max((i for i, m in enumerate(phase) if m["role"] == "assistant"), default=None)
    if last is None:
        return []
    phase = phase[: last + 1]
    ends = [i for i, m in enumerate(phase) if m["role"] == "assistant"] if split == "turn" else [last]
    rows = []
    for end in ends:
        rows.append([clean_message(m, keep_reasoning=(i == end or history_reasoning == "keep"))
                     for i, m in enumerate(phase[: end + 1])])
    return rows


def served_shape(conversation: list[dict]) -> tuple[list[dict] | None, str | None]:
    """The row as serving produces it, or (None, why) when serving never would (`--served-shape`).

    The served model emits tool calls without text (the parser leaves `content` empty), so text beside tool calls is
    cleared on every assistant turn, history and last turn alike: the template renders such text after the tool
    replies, a history serving never shows. With thinking on, the generation prompt after a tool reply opens the
    thought channel, so a last turn without reasoning never extends it; a last turn with neither text nor calls
    teaches an empty answer. Both are dropped."""
    out = [{**m, "content": ""} if m["role"] == "assistant" and m.get("tool_calls") else m for m in conversation]
    last = out[-1]
    if not (last.get("content") or "").strip() and not last.get("tool_calls"):
        return None, "empty_last"
    if not (last.get("reasoning_content") or "").strip():
        return None, "no_reasoning"
    return out, None


def estimate_tokens(conversation: list[dict], tools_text: str) -> int:
    return int((len(json.dumps(conversation, ensure_ascii=False)) + len(tools_text)) / CHARS_PER_TOKEN)


def convert(args) -> None:
    results = [json.loads(line) for line in (args.results / "results.jsonl").read_text().splitlines() if line.strip()]
    by_episode = {"%s-s%d" % (r["id"], r["seed"]): r for r in results}
    tools_text = json.dumps(load_tools(), ensure_ascii=False)
    folder, tmp = episodes_dir(args.results)
    held_out = {json.loads(p.read_text())["id"] for p in args.exclude_dir.glob("*/*.json")} if args.exclude_dir else set()
    kept, dropped = [], {"held_out": 0, "reward": 0, "critical": 0, "not_fewest": 0, "calls": 0, "near_cap": 0,
                         "tokens": 0, "no_result": 0, "empty_last": 0, "no_reasoning": 0}
    # --fewest-calls N: of a commission's passing episodes, only the N that used the fewest tool calls train, so the
    # student learns the teacher's most economical way through each task
    allowed = None
    if args.fewest_calls:
        passing = {}
        for r in results:
            if not r.get("error") and r["reward"] >= args.min_reward and (args.allow_critical_fail or not r["critical_fail"]):
                passing.setdefault(r["id"], []).append(r)
        allowed = {"%s-s%d" % (r["id"], r["seed"]) for rs in passing.values()
                   for r in sorted(rs, key=lambda x: x["calls"])[:args.fewest_calls]}
    for path in sorted(folder.glob("[!.]*.json")):  # the archive carries macOS ._ resource forks
        result = by_episode.get(path.stem)
        if result is None:
            dropped["no_result"] += 1
            continue
        if result["id"] in held_out:  # the development set never trains
            dropped["held_out"] += 1
            continue
        if result["reward"] < args.min_reward:
            dropped["reward"] += 1
            continue
        if result["critical_fail"] and not args.allow_critical_fail:
            dropped["critical"] += 1
            continue
        if allowed is not None and path.stem not in allowed:
            dropped["not_fewest"] += 1
            continue
        for k, phase in enumerate(json.loads(path.read_text())["messages"]):
            calls = sum(len(m.get("tool_calls") or []) for m in phase if m["role"] == "assistant")
            if calls < args.min_calls:
                dropped["calls"] += 1
                continue
            # a phase that spends most of the eval's call budget teaches the student to run out of calls before it
            # reports: with --max-cap-share only the phases that finished with room to spare train
            if args.max_cap_share and calls > args.max_cap_share * MAX_CALLS.get(result["level"], 30):
                dropped["near_cap"] += 1
                continue
            for conversation in phase_rows(phase, args.split, args.history_reasoning):
                if args.served_shape:
                    conversation, why = served_shape(conversation)
                    if why:
                        dropped[why] += 1
                        continue
                if estimate_tokens(conversation, tools_text) > args.max_tokens:
                    dropped["tokens"] += 1
                    continue
                kept.append({"episode": path.stem, "phase": k, "messages": conversation})
    if tmp is not None:
        tmp.cleanup()
    if args.limit and len(kept) > args.limit:
        kept = random.Random(args.seed).sample(kept, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for row in kept:
            f.write(json.dumps({"messages": row["messages"], "tools": tools_text}, ensure_ascii=False) + "\n")
    manifest = {"source": str(args.results), "split": args.split, "history_reasoning": args.history_reasoning,
                "served_shape": args.served_shape,
                "filters": {"min_reward": args.min_reward, "allow_critical_fail": args.allow_critical_fail,
                            "min_calls": args.min_calls, "max_cap_share": args.max_cap_share, "fewest_calls": args.fewest_calls, "max_tokens_estimated": args.max_tokens},
                "rows": len(kept), "dropped": dropped,
                "estimated_tokens": sum(estimate_tokens(r["messages"], tools_text) for r in kept),
                "row_sources": ["%s#%d" % (r["episode"], r["phase"]) for r in kept]}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "row_sources"}, ensure_ascii=False))


def check(args) -> None:
    """Render rows through Halo's training path and show, per row, the spans that train."""
    import transformers  # noqa: PLC0415 (only in the Halo image)

    from halo.data.chat_render import tokenize_training_conversation  # noqa: PLC0415
    from halo.data.completion_spans import (  # noqa: PLC0415
        PACKED_SPAN_POLICY,
        resolve_span_bounds,
        resolve_spans_or_warn,
    )
    from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template  # noqa: PLC0415

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    tokenizer.chat_template = (Path(args.repo) / CHAT_TEMPLATE).read_text()
    eos = resolve_eos_token_ids(tokenizer, transformers.AutoConfig.from_pretrained(args.model),
                                transformers.GenerationConfig.from_pretrained(args.model))
    marker_ids = tokenize_response_template(MARKER, tokenizer)
    bounds = resolve_span_bounds(tokenizer, MARKER, eos)
    print("terminators:", sorted(tokenizer.convert_ids_to_tokens(sorted(eos))), "| span bounds:", bounds)
    tok = tokenizer.convert_tokens_to_ids
    reply_open, reply_close, call_open = tok("<|tool_response>"), tok("<tool_response|>"), tok("<|tool_call>")

    def render(row, last_only=False):
        encoded, _ = tokenize_training_conversation(tokenizer, row["messages"], row, eos,
                                                    conversation_field="messages", tools_field="tools")
        ids = list(encoded["input_ids"])
        spans = resolve_spans_or_warn(ids, marker_ids, eos, train_on_last_assistant_only=last_only,
                                      span_policy=PACKED_SPAN_POLICY, response_prompt_template=MARKER,
                                      tokenizer=tokenizer, row_label="row", span_bounds=bounds)
        trained = [False] * len(ids)
        for start, end in zip(*(spans or ((), ())), strict=True):
            for i in range(start, end + 1):
                trained[i] = True
        return ids, trained, spans

    rows = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    problems, lengths, ratios = [], [], []
    for n, row in enumerate(rows):
        ids, trained, spans = render(row)
        lengths.append(len(ids))
        text_chars = len(json.dumps(row["messages"], ensure_ascii=False)) + len(row["tools"])
        ratios.append(text_chars / len(ids))
        inside_reply = False
        for i, t in enumerate(ids):  # the reply body after <|tool_response> up to and including its closer
            if t == reply_close:
                if trained[i]:
                    problems.append("row %d: tool reply closer trained at %d" % (n, i))
                inside_reply = False
            elif inside_reply and trained[i]:
                problems.append("row %d: tool reply token trained at %d" % (n, i))
                break
            elif t == reply_open:
                inside_reply = True
        untrained_calls = sum(1 for i, t in enumerate(ids) if t == call_open and not trained[i])
        n_calls = sum(len(m.get("tool_calls") or []) for m in row["messages"])
        if untrained_calls or sum(1 for t in ids if t == call_open) != n_calls:
            problems.append("row %d: %d of %d tool calls untrained or unrendered" % (n, untrained_calls, n_calls))
        if n < args.show:
            print("\n===== row %d: %d tokens, %d trained, %d spans =====" % (n, len(ids), sum(trained),
                                                                         len(spans[0]) if spans else 0))
            for start, end in list(zip(*spans, strict=True))[: args.spans]:
                piece = tokenizer.decode(ids[start: end + 1])
                before = tokenizer.decode(ids[max(0, start - 12): start])
                print("--- trains [%d..%d] after %r:\n%s" % (start, end, before,
                                                              piece if len(piece) < 900 else
                                                              piece[:600] + " [...] " + piece[-250:]))
    print("\nrows %d | tokens min %d median %d max %d total %d | over %d: %d | chars/token %.2f"
          % (len(rows), min(lengths), sorted(lengths)[len(lengths) // 2], max(lengths), sum(lengths),
             args.max_length, sum(1 for x in lengths if x > args.max_length), sum(ratios) / len(ratios)))
    if args.compare:  # exact tokens of every mode on the whole filtered corpus
        for split, hist in (("phase", "strip"), ("phase", "keep"), ("turn", "strip")):
            ns = argparse.Namespace(**{**vars(args), "split": split, "history_reasoning": hist,
                                       "out": Path(tempfile.mkdtemp()) / "rows.jsonl", "limit": 0,
                                       "max_tokens": 10 ** 9})
            convert(ns)
            total, fit, n_rows, trained_total = 0, 0, 0, 0
            for line in ns.out.read_text().splitlines():
                ids, trained, _ = render(json.loads(line), last_only=(split == "turn"))
                n_rows += 1
                if len(ids) <= args.max_length:
                    fit += 1
                    total += len(ids)
                    trained_total += sum(trained)
            print("MODE split=%s history_reasoning=%s: rows %d, fit %d, tokens %d, trained tokens %d"
                  % (split, hist, n_rows, fit, total, trained_total))
    print("\nPROBLEMS:", problems[:20] if problems else "none")
    if problems:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("convert", "check"):
        p = sub.add_parser(name)
        p.add_argument("--results", type=Path,
                       default=EXPERIMENTS / "task-ladder/results/2026-12-07-homelab-deepseek-v4.1-flash")
        p.add_argument("--split", choices=["phase", "turn"], default="phase")
        p.add_argument("--history-reasoning", choices=["strip", "keep"], default="strip")
        p.add_argument("--min-reward", type=float, default=1.0)
        p.add_argument("--allow-critical-fail", action="store_true")
        p.add_argument("--min-calls", type=int, default=1, help="minimum tool calls in a phase")
        p.add_argument("--exclude-dir", type=Path, default=HERE / "commissions" / "dev",
                       help="commissions whose episodes never become rows (the development set)")
        p.add_argument("--fewest-calls", type=int, default=0,
                       help="keep only a commission's N passing episodes with the fewest tool calls (0: all)")
        p.add_argument("--max-cap-share", type=float, default=0.0,
                       help="drop phases using more than this share of the level's call budget (0: keep all)")
        p.add_argument("--max-tokens", type=int, default=32768, help="estimated; Halo drops exact overflows")
        p.add_argument("--limit", type=int, default=0, help="sample this many rows (0: all)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--served-shape", action="store_true",
                       help="clear text beside tool calls and drop rows whose last turn has no reasoning or is empty "
                            "(r7; see served_shape)")
        p.add_argument("--out", type=Path, default=HERE / "out/rows.jsonl")
    check_p = sub.choices["check"]
    check_p.add_argument("--data", required=True)
    check_p.add_argument("--model", default="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized")
    check_p.add_argument("--repo", default=str(EXPERIMENTS.parent))
    check_p.add_argument("--show", type=int, default=2, help="rows to print")
    check_p.add_argument("--spans", type=int, default=6, help="spans to print per row")
    check_p.add_argument("--max-length", type=int, default=32768)
    check_p.add_argument("--compare", action="store_true", help="exact token counts of each split mode")
    args = parser.parse_args()
    convert(args) if args.cmd == "convert" else check(args)


if __name__ == "__main__":
    main()
