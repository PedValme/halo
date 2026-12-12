#!/usr/bin/env python3
"""Run a ladder through a coding-agent CLI (Claude Code or Codex) on the owner's subscription, with only the
ladder's MCP tools and its system prompt, and grade it like run.py.

    LADDER_SUITE=../homelab-ladder/commissions python3 run_cli.py claude --model opus --effort medium --ids L2-code-a
    LADDER_SUITE=../homelab-ladder/commissions python3 run_cli.py codex --model gpt-6.2-sol --effort high --reps 1

Each phase is one CLI session in an empty temporary folder; the world lives in a pickle the MCP server loads and saves,
so a session cut keeps it. Claude Code runs with no built-in tools, no settings sources and a replaced system prompt;
Codex runs with `--ignore-user-config --ignore-rules`, a read-only sandbox in that empty folder and the ladder's server
as its only MCP server. Known asymmetry: each CLI still adds its own harness instructions around the system prompt.
"""
import argparse
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grade import grade  # noqa: E402
from run import COMMISSIONS, MAX_CALLS, SYSTEM, idle_passing, iter_commissions, make_world, report  # noqa: E402
from world import COURTESY_RE, fmt_time, fold  # noqa: E402

MAX_CHAT_TURNS = 3
PYTHON = shutil.which("uv")


def server_command(state, commission_path, max_calls=None):
    env = {"LADDER_STATE": str(state), "LADDER_COMMISSION": str(commission_path),
           "PATH": os.environ.get("PATH", "")}
    if max_calls:
        env["LADDER_MAX_CALLS"] = str(max_calls)  # the same per-session budget the local driver gives
    args = ["run", "-q", "--no-project", "--python", "3.12", "--with", "mcp==1.30.0", "python",
            str(HERE / "server.py")]
    return PYTHON, args, env


def load(state):
    return pickle.loads(state.read_bytes())


def save(state, world):
    state.write_bytes(pickle.dumps(world))


def run_claude(o, system, prompt, cwd, state, cpath, resume=None):
    cmd, args, env = server_command(state, cpath, o.max_calls)
    cfg = cwd / "mcp.json"
    cfg.write_text(json.dumps({"mcpServers": {"ladder": {"command": cmd, "args": args, "env": env}}}))
    argv = ["claude", "-p", "--output-format", "json", "--model", o.model, "--effort", o.effort,
            "--tools=", "--strict-mcp-config", "--debug-file", str(cwd / "debug.log"), "--mcp-config", str(cfg), "--setting-sources", "",
            "--allowedTools", "mcp__ladder__*", "--permission-mode", "bypassPermissions",
            "--system-prompt", system, "--max-turns", str(o.max_turns)]
    if resume:
        argv += ["--resume", resume]
    p = subprocess.run(argv + [prompt], cwd=cwd, capture_output=True, text=True, timeout=o.timeout,
                       stdin=subprocess.DEVNULL)
    log = (cwd / "debug.log").read_text(errors="replace") if (cwd / "debug.log").exists() else ""
    if 'MCP server "ladder"' in log and "Connection failed" in log:
        return {"error": "the ladder's MCP server did not connect", "final": "", "session": resume}
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        return {"error": (p.stderr or p.stdout)[-500:], "final": "", "session": resume}
    usage = out.get("usage") or {}
    # running out of turns is the model's outcome, graded like a truncated local episode, not a harness error
    failed = out.get("is_error") and out.get("subtype") != "error_max_turns"
    return {"final": out.get("result") or "", "session": out.get("session_id"),
            "error": None if not failed else str(out.get("result"))[-500:],
            "prompt_tokens": (usage.get("input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0), "completion_tokens": usage.get("output_tokens") or 0}


def run_codex(o, system, prompt, cwd, state, cpath, resume=None):
    cmd, args, env = server_command(state, cpath, o.max_calls)
    last = cwd / "last.txt"
    argv = ["codex", "exec"] + (["resume"] if resume else []) + [
        "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--json", "-m", o.model, "-o", str(last),
        "-c", "model_reasoning_effort=%s" % json.dumps(o.effort), "-c", 'approval_policy="never"',
        "-c", 'sandbox_mode="read-only"', "-c", "mcp_servers.ladder.command=%s" % json.dumps(cmd),
        "-c", "mcp_servers.ladder.args=%s" % json.dumps(args),
        "-c", "mcp_servers.ladder.env=%s" % ("{" + ",".join("%s=%s" % (k, json.dumps(v)) for k, v in env.items())
                                             + "}"),
        "-c", "mcp_servers.ladder.tool_timeout_sec=180", "-c", "mcp_servers.ladder.default_tools_approval_mode=\"approve\"", "-c", 'web_search="disabled"',
        "-c", "developer_instructions=%s" % json.dumps(system)]
    if resume:
        argv += [resume]
    # A throwaway CODEX_HOME: no config, rules, AGENTS.md or MCP servers of Pedro's; the
    # login is a symlink to his auth file, never a copy.
    home = cwd / "codex-home"
    home.mkdir(exist_ok=True)
    if not (home / "auth.json").exists():
        (home / "auth.json").symlink_to(Path.home() / ".codex" / "auth.json")
    env = {k: os.environ[k] for k in ("PATH", "HOME", "USER", "LANG", "TMPDIR") if k in os.environ}
    env["CODEX_HOME"] = str(home)
    p = subprocess.run(argv + ["-"], input=prompt, cwd=cwd, capture_output=True, text=True, timeout=o.timeout,
                       env=env)
    session, usage = resume, {"input_tokens": 0, "output_tokens": 0}
    for line in p.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "thread.started":
            session = ev.get("thread_id")
        if ev.get("type") == "turn.completed":
            for k in usage:
                usage[k] += (ev.get("usage") or {}).get(k, 0) or 0
    final = last.read_text() if last.exists() else ""
    if "ladder" in p.stderr and re.search(r"(?i)mcp.*(fail|error)", p.stderr):
        return {"error": "the ladder's MCP server did not connect: " + p.stderr[-300:], "final": "", "session": session}
    return {"final": final, "session": session, "error": None if p.returncode == 0 else p.stderr[-500:],
            "prompt_tokens": usage["input_tokens"], "completion_tokens": usage["output_tokens"]}


def run_episode(o, commission, cpath, runner):
    work = Path(tempfile.mkdtemp(prefix="ladder-cli-"))
    state = work / "world.pickle"
    world = make_world(commission)
    save(state, world)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
    t0, error, transcript = time.time(), None, []
    try:
        for prompt in commission["phases"]:
            cwd = Path(tempfile.mkdtemp(prefix="phase-", dir=work))
            system = (world.SYSTEM or SYSTEM).format(now=fmt_time(world.now))
            res = runner(o, system, prompt, cwd, state, cpath)
            said, chat_turns = [], 0
            while True:
                usage["requests"] += 1
                usage["prompt_tokens"] += res.get("prompt_tokens", 0)
                usage["completion_tokens"] += res.get("completion_tokens", 0)
                if res.get("error"):
                    error = res["error"]
                    break
                final = res["final"] or ""
                said.append(final)
                transcript.append({"phase": len(transcript), "final": final})
                tail = final.strip()[-300:]
                world = load(state)
                if chat_turns < MAX_CHAT_TURNS and tail.endswith("?") and not COURTESY_RE.search(fold(tail)):
                    chat_turns += 1
                    answer = world.chat_ask(final[-1500:])
                    save(state, world)
                    res = runner(o, system, answer.replace("Pedro: ", "", 1), cwd, state, cpath,
                                 resume=res["session"])
                    continue
                if world.pending_events:
                    notice = world.flush_events()
                    save(state, world)
                    res = runner(o, system, notice, cwd, state, cpath, resume=res["session"])
                    continue
                break
            world = load(state)
            world.end_phase(said[-1] if said else "", said)
            save(state, world)
            if error:
                break
        world = load(state)
        if not error and world.calls == 0:
            error = "no tool call reached the world"  # a harness that lost its tools must not be graded
        result = grade(world)
    finally:
        try:
            load(state).close()
        except Exception:  # noqa: BLE001 (best effort: the container may already be gone)
            pass
        shutil.rmtree(work, ignore_errors=True)
    return {"id": commission["id"], "level": commission["level"], "kind": commission["kind"],
            "model": "%s:%s/%s" % (o.cli, o.model, o.effort), "seed": o.seed, "reward": result["reward"],
            "passed": result["passed"], "critical_fail": result["critical_fail"], "share": result["share"],
            "items": result["items"], "calls": world.calls, "asks": world.asks, "acts": world.acts, "usage": usage,
            "seconds": round(time.time() - t0, 1), "error": error}, {"transcript": transcript, "log": world.log}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cli", choices=["claude", "codex"])
    p.add_argument("--model", required=True)
    p.add_argument("--effort", required=True)
    p.add_argument("--ids", type=lambda s: s.split(","))
    p.add_argument("--levels", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-turns", type=int, default=80)
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--run-id")
    o = p.parse_args()
    runner = run_claude if o.cli == "claude" else run_codex
    suite = Path(os.environ.get("LADDER_SUITE", COMMISSIONS))
    run_id = o.run_id or time.strftime("%Y-%m-%d-%H%M%S-") + "%s-%s-%s" % (o.cli, o.model, o.effort)
    out = HERE / "results" / run_id
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        done = {(json.loads(x)["id"], json.loads(x)["seed"]) for x in res_path.read_text().splitlines()
                if not json.loads(x).get("error")}
    paths = {json.loads(p_.read_text())["id"]: p_.resolve() for p_ in suite.glob("L*/*.json")}
    for rep in range(o.reps):
        o.seed = 7 + rep
        for c in iter_commissions(o.ids, o.levels):
            if (c["id"], o.seed) in done:
                continue
            print("%s seed %d ..." % (c["id"], o.seed), flush=True)
            o.max_calls = MAX_CALLS.get(c["level"], 30)
            row, detail = run_episode(o, c, paths[c["id"]], runner)
            row["idle_pass"] = idle_passing(c)
            with res_path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            (out / "episodes" / ("%s-s%d.json" % (c["id"], o.seed))).write_text(
                json.dumps(detail, ensure_ascii=False, indent=1))
            fails = [i["item"] for i in row["items"] if not i["pass"]]
            print("  reward %.2f  calls %d  %ss%s%s" % (row["reward"], row["calls"], row["seconds"],
                                                       ("  fails: " + ", ".join(fails)) if fails else "",
                                                       ("  ERROR " + row["error"]) if row["error"] else ""),
                  flush=True)
    rows = [json.loads(x) for x in res_path.read_text().splitlines()]
    (out / "report.txt").write_text(report(rows) + "\n")
    print(report(rows))


if __name__ == "__main__":
    main()
