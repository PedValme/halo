#!/usr/bin/env python3
"""Run a ladder suite against one served model in parallel shards, then merge the shards into one results folder that
reads like a single run.py run (results.jsonl, episodes/, report.txt).

    python3 eval_parallel.py --model r1-300 --run-id 2026-12-08-vllm-r1-300 --shards 6 --reps 3 \
        --base-url <url> --key-file ~/.config/modal-ladder/key [--suite ../homelab-ladder/commissions | dev]

Each shard is one run.py process on a disjoint set of commissions (by a hash of the id), with its own run id, so no
two processes append to one file; run.py's resume makes a rerun finish only what is missing. The server must take
that many requests at once (the vLLM server on Modal does; a home llama.cpp server takes one).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LADDER = HERE.parent / "task-ladder"
SUITES = {"eval": HERE.parent / "homelab-ladder" / "commissions", "dev": HERE / "runs" / "dev-suite"}


def dev_suite():
    """run.py reads a suite as L<level>/*.json; the development set is kept as dev/<kind>/*.json."""
    for path in sorted((HERE / "commissions" / "dev").glob("*/*.json")):
        link = SUITES["dev"] / ("L%d" % json.loads(path.read_text())["level"]) / path.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(path)
    return SUITES["dev"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--suite", default="eval", help="eval, dev or a folder laid out as L<level>/*.json")
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--base-url", required=True)
    p.add_argument("--key-file", required=True)
    o = p.parse_args()
    suite = dev_suite() if o.suite == "dev" else Path(SUITES.get(o.suite, o.suite)).resolve()
    ids = sorted(json.loads(f.read_text())["id"] for f in suite.glob("L*/*.json"))
    env = dict(os.environ, LADDER_SUITE=str(suite))
    procs = []
    for n in range(o.shards):
        part = [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % o.shards == n]
        if part:
            log = (HERE / "runs" / ("%s-%d.log" % (o.run_id, n))).open("a")
            procs.append(subprocess.Popen(
                [sys.executable, "-u", "run.py", "run", "--model", o.model, "--reps", str(o.reps), "--run-id",
                 "%s-shard%d" % (o.run_id, n), "--ids", ",".join(part), "--base-url", o.base_url,
                 "--key-file", o.key_file], cwd=LADDER, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [pr.wait() for pr in procs]
    out = LADDER / "results" / o.run_id
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in sorted((LADDER / "results").glob(o.run_id + "-shard*")):
        rows += (shard / "results.jsonl").read_text().splitlines() if (shard / "results.jsonl").exists() else []
        for ep in (shard / "episodes").glob("*.json"):
            shutil.copy2(ep, out / "episodes" / ep.name)
        if (shard / "meta.json").exists():
            shutil.copy2(shard / "meta.json", out / "meta.json")
    (out / "results.jsonl").write_text("\n".join(rows) + "\n")
    report = subprocess.run([sys.executable, "run.py", "report", str(out)], cwd=LADDER, env=env, capture_output=True,
                            text=True).stdout
    (out / "report.txt").write_text(report)
    print("shards exit %s; %d rows merged into %s" % (codes, len(rows), out))


if __name__ == "__main__":
    main()
