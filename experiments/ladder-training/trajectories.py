#!/usr/bin/env python3
"""Run the teacher (DeepSeek V4.1 Flash) on the training commissions, in parallel shards, through the ladder's own
driver (`experiments/task-ladder/run.py`), so the trajectories are graded exactly like the eval runs.

    python3 trajectories.py --shards 10 --reps 3 --budget-usd 20

The training commissions live in commissions/train/<kind>/<id>.json; run.py reads a suite laid out as L<level>/*.json,
so this builds that layout as symlinks under runs/traj-suite. Each shard is one run.py process with its own run id
(results/<prefix>-<n> under task-ladder, stopping at its share of the ceiling), so no two processes append to
the same results file, and run.py's own resume skips any (id, seed) already graded: running this again picks up commissions added since and episodes that failed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LADDER = HERE.parent / "task-ladder"
TRAIN = HERE / "commissions" / "train"
SUITE = HERE / "runs" / "traj-suite"
# the same teacher through either provider; Nous takes the trajectories so OpenCode's concurrency
# limit is left to the commission authoring
_REASONING = ["--extra-body", json.dumps({"thinking": {"type": "enabled"}, "reasoning_effort": "high"}),
              "--keep-reasoning", "--price-in", "0.15", "--price-out", "0.6"]
TEACHER = {
    "opencode": ["--model", "deepseek-v4.1-flash", "--base-url", "https://opencode.ai/inference/go/openai/v1",
                 "--key-file", "~/.pic2/agent/auth.json:opencode-go.key", "--session-header", "x-opencode-session"]
    + _REASONING,
    "nous": ["--model", "deepseek/deepseek-v4.1-flash", "--base-url", "https://inference-api.nousresearch.com/v1",
             "--key-file", "~/.config/nous/clave"] + _REASONING,
}


def build_suite():
    ids = []
    for path in sorted(TRAIN.glob("*/*.json")):
        c = json.loads(path.read_text())
        link = SUITE / ("L%d" % c["level"]) / path.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(path)
        ids.append(c["id"])
    return ids


def spent(prefix, shards):
    total = 0.0
    for rows in (LADDER / "results").glob(prefix + "-*/results.jsonl"):
        if rows.exists():
            for line in rows.read_text().splitlines():
                u = json.loads(line).get("usage") or {}
                total += (u.get("prompt_tokens", 0) * 0.15 + u.get("completion_tokens", 0) * 0.6) / 1e6
    return total


def finished(prefix, reps):
    """Ids already run `reps` times without a harness error in any shard folder of this prefix, whatever the shard
    count was then, so a later run with another --shards does not redo them."""
    seen = {}
    for rows in (LADDER / "results").glob(prefix + "-*/results.jsonl"):
        for line in rows.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                seen.setdefault(r["id"], set()).add(r["seed"])
    return {i for i, seeds in seen.items() if len(seeds) >= reps}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shards", type=int, default=10)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--budget-usd", type=float, required=True, help="ceiling for all shards together, this prefix")
    p.add_argument("--prefix", default="traj-deepseek")
    p.add_argument("--provider", choices=sorted(TEACHER), default="nous")
    o = p.parse_args()
    done = finished(o.prefix, o.reps)
    ids = [i for i in build_suite() if i not in done]
    left = o.budget_usd - spent(o.prefix, o.shards)
    print("%d training commissions still to run (%d done); $%.2f of the $%.2f ceiling left" % (len(ids), len(done), left, o.budget_usd), flush=True)
    if left <= 0:
        sys.exit("budget spent")
    env = dict(os.environ, LADDER_SUITE=str(SUITE))
    procs = []
    for n in range(o.shards):
        # by a hash of the id, so a commission stays in its shard when later runs add commissions
        part = [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % o.shards == n]
        if not part:
            continue
        log = (HERE / "runs" / ("%s-%d.log" % (o.prefix, n))).open("a")
        procs.append(subprocess.Popen(
            [sys.executable, "-u", "run.py", "run", "--reps", str(o.reps), "--run-id", "%s-%d" % (o.prefix, n),
             "--ids", ",".join(part), "--budget-usd", "%.3f" % (o.budget_usd / o.shards)] + TEACHER[o.provider],
            cwd=LADDER, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [pr.wait() for pr in procs]
    print("shards done, exit codes %s; spent so far $%.2f" % (codes, spent(o.prefix, o.shards)), flush=True)


if __name__ == "__main__":
    main()
