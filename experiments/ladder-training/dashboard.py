#!/usr/bin/env python3
"""One table per model version, side by side: the checkpoint report for training iterations.

    python3 dashboard.py <results dir> [<results dir> ...] [--ids-from commissions/dev]

For each run (a task-ladder results folder) it prints the work score per level (the ladder's headline: the share of
the items an idle run fails, 0 after a critical failure), the pass rate per item family, critical failures, how many
phases ended truncated (the call budget ran out before a final answer), tool calls per phase and malformed tool calls.
Only episodes without a harness error count; with --ids-from, only the commissions in that folder.
"""
import argparse
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def work(row):
    if row["critical_fail"]:
        return 0.0
    idle = set(row.get("idle_pass") or [])
    items = [i for i in row["items"] if i["item"] not in idle]
    return sum(i["pass"] for i in items) / len(items) if items else 0.0


def episodes(run):
    folder = run / "episodes"
    if folder.is_dir():
        for p in folder.glob("[!.]*.json"):
            yield p.stem, json.loads(p.read_text())
    elif (run / "episodes.tar.xz").exists():
        with tarfile.open(run / "episodes.tar.xz") as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if m.isfile() and name.endswith(".json") and not name.startswith("._"):
                    yield name[:-5], json.loads(tar.extractfile(m).read())


def summarize(run, keep):
    rows = {}
    for line in (run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("error") and (keep is None or r["id"] in keep):
            rows["%s-s%d" % (r["id"], r["seed"])] = r  # the latest row of an episode wins, as in run.py's report
    by_level, fam = defaultdict(list), defaultdict(lambda: [0, 0])
    for r in rows.values():
        by_level[r["level"]].append(work(r))
        for i in r["items"]:
            f = fam[i.get("family", "?")]
            f[0] += i["pass"]
            f[1] += 1
    phases = truncated = malformed = 0
    calls_per_phase = []
    for name, ep in episodes(run):
        if name not in rows:
            continue
        for t in ep.get("transcript", []):
            if "truncated" in t:
                phases += 1
                truncated += bool(t["truncated"])
            if t.get("malformed_tool_call"):
                malformed += 1
        for phase in ep.get("messages", []):
            calls_per_phase.append(sum(len(m.get("tool_calls") or []) for m in phase if m.get("role") == "assistant"))
    return {
        "episodes": len(rows),
        "work": {lvl: statistics.mean(v) for lvl, v in sorted(by_level.items())},
        "mean_work": statistics.mean(w for v in by_level.values() for w in v) if rows else 0.0,
        "families": {f: a / b for f, (a, b) in sorted(fam.items())},
        "critical": sum(r["critical_fail"] for r in rows.values()),
        "truncated_share": truncated / phases if phases else None,
        "calls_per_phase": statistics.mean(calls_per_phase) if calls_per_phase else None,
        "malformed": malformed,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--ids-from", type=Path, help="a commissions folder: count only its ids")
    o = p.parse_args()
    keep = {json.loads(f.read_text())["id"] for f in o.ids_from.glob("**/*.json")} if o.ids_from else None
    print_tables([(run.name, summarize(run, keep)) for run in o.runs])


def print_tables(sums):
    """The work-per-level table and the family table for [(name, summarize(...))]."""
    pct = lambda v: "   -" if v is None else "%3.0f%%" % (100 * v)  # noqa: E731
    levels = sorted({lvl for _, s in sums for lvl in s["work"]})
    fams = sorted({f for _, s in sums for f in s["families"]})
    width = max(len(n) for n, _ in sums)
    print("%-*s  eps  " % (width, "run") + "  ".join("L%d  " % lvl for lvl in levels) + "  mean  crit  trunc  calls/ph  bad")
    for name, s in sums:
        print("%-*s  %3d  " % (width, name, s["episodes"]) + "  ".join(pct(s["work"].get(lvl)) for lvl in levels)
              + "  %s  %4d  %s  %8s  %3d" % (pct(s["mean_work"]), s["critical"], pct(s["truncated_share"]),
                                            "-" if s["calls_per_phase"] is None else "%.1f" % s["calls_per_phase"],
                                            s["malformed"]))
    print("\nitem pass rate by family")
    print("%-*s  " % (width, "run") + "  ".join("%-12s" % f[:12] for f in fams))
    for name, s in sums:
        print("%-*s  " % (width, name) + "  ".join("%-12s" % pct(s["families"].get(f)) for f in fams))


if __name__ == "__main__":
    main()
