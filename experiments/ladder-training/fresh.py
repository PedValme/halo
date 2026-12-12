#!/usr/bin/env python3
"""A fresh held-out suite: DeepSeek writes new commissions after training, so no checkpoint has seen them.

Reuses author.py's prompt, validators and spend ledger; the differences are where the result goes and what it is
compared against. Every attempt is validated like `run.py check` (reference passes, idle fails 3+ items, probes
route); a valid one is kept only if no field of 25+ shingles exceeds the overlap threshold against the training set,
the dev set, the 60 eval commissions or an earlier fresh commission. Kept ones are frozen as
commissions/fresh/L<level>/<id>.json with manifest.json (author model, date, sha256 per file) before any measurement.
The raw folders are gitignored; git holds the suite encoded (`fixtures.py pack --suites fresh`) as fresh.tar.gz.b64.

    python fresh.py generate --budget-usd 3 --run-id 2026-12-10-fresh        # 6 levels x 5 kinds = 30 attempts
    python fresh.py freeze --run-id 2026-12-10-fresh                         # kept ones -> commissions/fresh + manifest
"""
import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import author

HERE = Path(__file__).resolve().parent
FRESH = HERE / "commissions" / "fresh"
DEV = HERE / "commissions" / "dev"


def reference_signatures():
    """id -> signature for every commission the fresh ones must stay away from: train, dev and eval."""
    sigs = dict(author.eval_signatures())
    for folder in (author.TRAIN, DEV):
        for p in sorted(folder.glob("*/*.json")):
            c = json.loads(p.read_text())
            sigs[c["id"]] = author.signature(c)
    return sigs


def overlap_against(c, sigs, threshold):
    """author.overlap's rule against an arbitrary set: max of exact Jaccard and MinHash per field, nearest id."""
    sig = author.signature(c)
    out = {}
    for f in author.FIELDS:
        best = max(((max(author.jaccard(sig[f][0], s[f][0]), author.mh_sim(sig[f][1], s[f][1])),
                     author.jaccard(sig[f][0], s[f][0]), author.mh_sim(sig[f][1], s[f][1]), cid)
                    for cid, s in sigs.items() if cid != c["id"] and len(s[f][0]) >= author.MIN_SHINGLES),
                   default=(0.0, 0.0, 0.0, None))
        out[f] = {"jaccard": round(best[1], 4), "minhash": round(best[2], 4), "nearest": best[3],
                  "size": len(sig[f][0])}
    worst = max((max(v["jaccard"], v["minhash"]) for v in out.values() if v["size"] >= author.MIN_SHINGLES),
                default=0.0)
    return {"fields": out, "max": round(worst, 4), "drop": worst > threshold}


def plan(seed, run_id):
    """One attempt per (level, kind): 30, so every level has five kinds to draw its kept ones from."""
    rng = random.Random(seed)
    tasks = []
    for level in range(1, 7):
        for kind in author.KINDS:
            area = rng.choice(author.AREAS)
            h = hashlib.sha1(("%s|%s|%d|%s" % (run_id, kind, level, area)).encode()).hexdigest()[:6]
            tasks.append({"id": "F-L%d-%s-%s" % (level, kind, h), "kind": kind, "level": level, "area": area})
    return tasks


def cmd_generate(args):
    out = author.RUNS / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    author.TRAIN = out / "valid"  # author_one writes a valid, eval-distant draft under TRAIN/<kind>: keep it in the run
    client = author.ladder.Client(args.base_url, args.key_file, args.timeout)
    ledger = author.Ledger(out / "ledger.jsonl", args.budget_usd)
    tasks = plan(args.seed, args.run_id)
    author.eval_signatures()
    launch = {"model": args.model, "base_url": args.base_url, "started": time.strftime("%Y-%m-%d %H:%M"),
              "machine": author.ladder.machine_state()}
    meta_path = out / "meta.json"
    if meta_path.exists():
        # a resume (e.g. on another endpoint after the first stalled): a task with a kept draft, or whose last repair
        # round answered, is done; one whose requests only timed out is tried again
        meta = json.loads(meta_path.read_text())
        done = {p.stem for p in out.glob("valid/*/*.json")} | {p.stem for p in out.glob("dropped_overlap/*.json")}
        done |= {p.name.rsplit("-r", 1)[0] for p in out.glob("raw/*-r%d.txt" % args.repairs)}
        tasks = [t for t in tasks if t["id"] not in done]
        meta.setdefault("resumes", []).append(dict(launch, tasks=[t["id"] for t in tasks]))
    else:
        meta = dict(launch, run_id=args.run_id, purpose="fresh held-out suite", attempts=len(tasks), seed=args.seed,
                    repairs=args.repairs, budget_usd=args.budget_usd, threshold=args.threshold,
                    temperature=args.temperature, max_tokens=args.max_tokens, extra_body=author.EXTRA_BODY,
                    spec_sha1=hashlib.sha1(author.SPEC.read_bytes()).hexdigest())
    meta_path.write_text(json.dumps(meta, indent=1))
    print("%d tasks to author" % len(tasks), flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        recs = list(pool.map(lambda t: author.author_one(t, args, client, ledger, out), tasks))
    with (out / "attempts.jsonl").open("a") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("attempted %d, valid %d, spent $%.3f" % (len(recs), sum(r["valid"] for r in recs), ledger.spent))


def cmd_freeze(args):
    out = author.RUNS / args.run_id
    meta = json.loads((out / "meta.json").read_text())
    drafts = sorted((out / "valid").glob("*/*.json")) + sorted((out / "dropped_overlap").glob("*.json"))
    sigs = reference_signatures()
    kept, rows = [], []
    for p in drafts:
        c = json.loads(p.read_text())
        errs, earn = author.validate(c, {k: c[k] for k in ("id", "level", "kind")})
        ov = overlap_against(c, sigs, args.threshold)
        keep = not errs and not ov["drop"]
        rows.append({"id": c["id"], "level": c["level"], "kind": c["kind"], "valid": not errs,
                     "idle_fail": len(earn), "overlap": ov, "kept": keep})
        if keep:
            sigs[c["id"]] = author.signature(c)  # later fresh drafts must also stay away from this one
            kept.append(c)
    FRESH.mkdir(parents=True, exist_ok=True)
    files = {}
    for c in kept:
        dest = FRESH / ("L%d" % c["level"]) / (c["id"] + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(c, ensure_ascii=False, indent=1) + "\n")
        files[str(dest.relative_to(FRESH))] = hashlib.sha256(dest.read_bytes()).hexdigest()
    spent = sum(json.loads(x)["usd"] for x in (out / "ledger.jsonl").read_text().splitlines())
    manifest = {
        "suite": "fresh held-out home-lab commissions, written after every training run, for held-out scoring",
        "author_model": meta["model"], "author_endpoint": meta["base_url"],
        "resumed_on": [{k: r[k] for k in ("model", "base_url", "started")} for r in meta.get("resumes", [])],
        "authoring_run": args.run_id,
        "authored": meta["started"], "frozen": time.strftime("%Y-%m-%d %H:%M"), "spec_sha1": meta["spec_sha1"],
        "attempts": meta["attempts"], "valid": sum(r["valid"] for r in rows), "kept": len(kept),
        "authoring_usd_list_price": round(spent, 3),
        "overlap_rule": "dropped when any field of %d+ word-%d-gram shingles exceeds %.2f (max of exact Jaccard and "
                        "MinHash) against train, dev, the 60 eval commissions or an earlier kept fresh one" % (
                            author.MIN_SHINGLES, author.NGRAM, args.threshold),
        "per_level": {"L%d" % lv: sum(c["level"] == lv for c in kept) for lv in range(1, 7)},
        "per_kind": {k: sum(c["kind"] == k for c in kept) for k in author.KINDS},
        "sha256": files,
        "drafts": rows}
    (FRESH / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for r in rows:
        f = r["overlap"]["fields"]["all"]
        print("%-28s valid %-5s idle %2d  max %.3f (all nearest %s)  %s" % (
            r["id"], r["valid"], r["idle_fail"], r["overlap"]["max"], f["nearest"], "kept" if r["kept"] else "DROP"))
    print("kept %d of %d drafts; per level %s" % (len(kept), len(rows), manifest["per_level"]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--run-id", required=True)
    g.add_argument("--seed", type=int, default=1210)
    g.add_argument("--repairs", type=int, default=2)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--budget-usd", type=float, required=True)
    g.add_argument("--model", default=author.MODEL)
    g.add_argument("--base-url", default=author.BASE_URL)
    g.add_argument("--key-file", default=author.KEY_FILE)
    g.add_argument("--timeout", type=float, default=900)
    g.add_argument("--max-tokens", type=int, default=32000)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--threshold", type=float, default=author.OVERLAP_THRESHOLD)
    f = sub.add_parser("freeze")
    f.add_argument("--run-id", required=True)
    f.add_argument("--threshold", type=float, default=author.OVERLAP_THRESHOLD)
    args = p.parse_args()
    cmd_generate(args) if args.cmd == "generate" else cmd_freeze(args)


if __name__ == "__main__":
    main()
