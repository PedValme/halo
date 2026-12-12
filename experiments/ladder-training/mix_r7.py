"""The r7 training rows: ladder rows plus base-Gemma replay at a set share of trained tokens, shuffled and prefix-checked.

    python mix_r7.py [--ladder out/r7/ladder.jsonl] [--raw replay/raw.jsonl] [--out out/r7/rows.jsonl]
                     [--target-share 0.22] [--multiturn 50] [--seed 0] [--tokenizer <hub id or dir>]

Replay replies pass generate.py's filter (thought counted with the tokenizer). Up to --multiturn of them, at most
--multiturn-pool of the usable replies, become MMLU-Pro-shaped multi-turn rows (replay/multiturn.py); the rest are
single-turn rows, added in a seeded random order until replay holds --target-share of all trained tokens (trained =
the last assistant turn's span, served_prefix.py). Ladder and replay rows are then shuffled together, written with a
manifest beside them, and every row is checked with served_prefix.py.

The ladder rows are r4's trajectories and filters with --served-shape (from experiments/ladder-training):
    for i in 0 1 2 3 4 5 6 7; do python to_sft.py convert --results ../task-ladder/results/traj-deepseek-$i \
        --split turn --min-reward 0.8 --served-shape --out out/r7/ladder-$i.jsonl; done
    cat out/r7/ladder-{0..7}.jsonl > out/r7/ladder.jsonl

Works on whatever raw.jsonl holds; rerun it when generation ends. Exit 0 when the share lands in
[--min-share, --max-share] and every row passes, 2 when replay ran out before --min-share (rows still written), 1 when a
row fails the prefix check.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "replay"))
import generate  # noqa: E402
import multiturn  # noqa: E402
import served_prefix  # noqa: E402

# r4 trained 330 steps = 2.129 epochs over 39.83 M rendered tokens (8 ranks, packing to 32,768, batch 1): about 257 k
# tokens per optimizer step, which turns a corpus's total tokens into steps per epoch
TOKENS_PER_STEP = 257_000
MAX_LENGTH = 32768  # the config's max_length


def pick_replay(singles: list[tuple[dict, int]], fixed_trained: int, target: int) -> list[tuple[dict, int]]:
    """Single-turn (row, trained tokens) pairs, in order, until fixed_trained plus theirs reaches target."""
    chosen, total = [], fixed_trained
    for row, t in singles:
        if total >= target:
            break
        chosen.append((row, t))
        total += t
    return chosen


def mix(ladder: list[dict], replay: list[dict], seed: int) -> list[dict]:
    rows = ladder + replay
    random.Random(seed).shuffle(rows)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ladder", type=Path, default=HERE / "out/r7/ladder.jsonl")
    ap.add_argument("--raw", type=Path, default=HERE / "replay/raw.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "out/r7/rows.jsonl")
    ap.add_argument("--target-share", type=float, default=0.22)
    ap.add_argument("--min-share", type=float, default=0.20)
    ap.add_argument("--max-share", type=float, default=0.25)
    ap.add_argument("--multiturn", type=int, default=50, help="MMLU-Pro-shaped multi-turn rows wanted")
    ap.add_argument("--multiturn-pool", type=float, default=0.3,
                    help="most of the usable replies the multi-turn rows may take")
    ap.add_argument("--max-thought-tokens", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer", default=served_prefix.MODEL)
    args = ap.parse_args(argv)

    tok = served_prefix.load_tokenizer(args.tokenizer)
    count = served_prefix.token_counter(tok)
    renderer = served_prefix.Renderer(served_prefix.TEMPLATE.read_text(), tok.bos_token)

    ladder = served_prefix.read_rows(args.ladder)
    lad = served_prefix.check_rows(ladder, renderer, count)
    # Halo drops a row whose exact length overflows max_length: it never trains, so it neither counts nor ships
    fits = [n <= MAX_LENGTH for n in lad["total"]]
    over = fits.count(False)
    ladder = [r for r, ok in zip(ladder, fits) if ok]
    ladder_trained = sum(t for t, ok in zip(lad["trained"], fits) if ok)
    print("ladder rows over %d tokens dropped: %d" % (MAX_LENGTH, over))

    records, dropped = generate.usable_records(args.raw, args.max_thought_tokens, count)
    records.sort(key=lambda r: r["id"])
    random.Random(args.seed).shuffle(records)
    n_multi = min(args.multiturn, int(len(records) * args.multiturn_pool) // 6)
    multi_rows, used = multiturn.build_multiturn(records, n_multi, seed=args.seed)
    used = set(used)
    singles = [generate.to_row(r) for r in records if r["id"] not in used]

    def measured(rows):
        out = []
        for row in rows:
            why, full = served_prefix.check_row(renderer, row)
            if why:
                raise SystemExit("replay row fails the prefix check (%s): %s" % (why, row["messages"][-2]["content"][:80]))
            out.append((row, *served_prefix.row_tokens(full, count)))
        return out

    multi = measured(multi_rows)
    single = measured(singles)
    target = round(args.target_share / (1 - args.target_share) * ladder_trained)
    multi_trained = sum(t for _, t, _ in multi)
    chosen = pick_replay([(r, t) for r, t, _ in single], multi_trained, target)
    chosen_rows = {id(r) for r, _ in chosen}
    replay_rows = [r for r, _, _ in multi] + [r for r, _ in chosen]
    replay_trained = multi_trained + sum(t for _, t in chosen)
    replay_total = sum(n for _, _, n in multi) + sum(n for r, _, n in single if id(r) in chosen_rows)
    share = replay_trained / (replay_trained + ladder_trained)

    rows = mix(ladder, replay_rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    final = served_prefix.check_rows(rows, renderer)
    total_tokens = sum(lad["total"]) + replay_total
    manifest = {
        "ladder": str(args.ladder), "raw": str(args.raw), "seed": args.seed,
        "replay_replies": len(records) + sum(dropped.values()), "replay_usable": len(records),
        "replay_dropped": dropped,
        "rows": {"ladder": len(ladder), "replay_multiturn": len(multi), "replay_single": len(chosen),
                 "replay_single_unused": len(single) - len(chosen), "total": len(rows)},
        "trained_tokens": {"ladder": ladder_trained, "replay": replay_trained, "replay_multiturn": multi_trained},
        "replay_share_of_trained": round(share, 4), "target_share": args.target_share,
        "total_tokens": total_tokens, "steps_per_epoch_estimate": round(total_tokens / TOKENS_PER_STEP, 1),
        "prefix_failures": {"ladder": len(lad["failures"]), "mixed": len(final["failures"])},
    }
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest))
    for i, why in final["failures"][:50]:
        print("  FAIL row %d: %s" % (i, why))
    if final["failures"]:
        return 1
    if share < args.min_share:
        print("replay ran out: share %.3f < %.2f with every usable reply used; rerun when generation has more"
              % (share, args.min_share))
        return 2
    if share > args.max_share:
        print("share %.3f > %.2f: the multi-turn rows alone exceed it; lower --multiturn" % (share, args.max_share))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
