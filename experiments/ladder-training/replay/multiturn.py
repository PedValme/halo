"""Multi-turn replay rows shaped like MMLU-Pro's 5-shot chat, built only from the base model's own replay replies.

    python multiturn.py --raw raw.jsonl --out multiturn.jsonl [--n 50] [--shots 5] [--seed 0]

lm-eval serves MMLU-Pro as `--fewshot_as_multiturn`: five earlier question/answer turns whose answers carry no
reasoning, then the question, answered with the thought on. A row here has the same shape: `shots` earlier replay
prompts with the model's own answers stripped of their reasoning, then a final replay prompt answered with its
reasoning; only that last turn trains. No MMLU-Pro or IFEval item is used: the prompts are the replay set's
(oasst2 and Dolly, overlap-controlled against both) and the answers are base Gemma's. Every reply passes generate.py's
filter, and no reply appears in two rows.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate  # noqa: E402

MAX_HISTORY_CHARS = 2500  # an earlier answer this long or shorter: keeps a six-turn row near a few thousand tokens


def build_multiturn(records: list[dict], n: int, shots: int = 5, seed: int = 0,
                    max_history_chars: int = MAX_HISTORY_CHARS) -> tuple[list[dict], list[str]]:
    """Up to n rows from distinct usable records, and the ids they used (history and final turns)."""
    pool = sorted(records, key=lambda r: r["id"])
    random.Random(seed).shuffle(pool)
    short = [r for r in pool if len(r["content"].strip()) <= max_history_chars]
    rows, used = [], set()
    for _ in range(n):
        history = [r for r in short if r["id"] not in used][:shots]
        if len(history) < shots:
            break
        used.update(r["id"] for r in history)
        final = next((r for r in pool if r["id"] not in used), None)
        if final is None:
            used.difference_update(r["id"] for r in history)
            break
        used.add(final["id"])
        messages = []
        for r in history:
            messages += [{"role": "user", "content": r["prompt"]},
                         {"role": "assistant", "content": r["content"].strip()}]
        messages += generate.to_row(final)["messages"]
        rows.append({"messages": messages, "tools": "[]"})
    return rows, sorted(used)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=HERE / "raw.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "multiturn.jsonl")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--shots", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-thought-tokens", type=int, default=3000)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import served_prefix  # noqa: PLC0415 (the tokenizer is only needed to filter)
    count = served_prefix.token_counter(served_prefix.load_tokenizer(served_prefix.MODEL))
    records, dropped = generate.usable_records(args.raw, args.max_thought_tokens, count)
    rows, used = build_multiturn(records, args.n, args.shots, args.seed)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"usable": len(records), "dropped": dropped, "rows": len(rows), "replies_used": len(used)}))


if __name__ == "__main__":
    main()
