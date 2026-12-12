#!/usr/bin/env python3
"""Run the task ladder against any OpenAI-compatible server and report the curve per level.

Standard library only (Python 3.9+), so it runs on the host without Halo's image.

    python run.py check                                   # replay every reference run; all must pass
    python run.py run --model gemma-4-e4b --ids L1-meeting-a     # one or more commissions, verbose
    python run.py run --model gemma-4-e4b --reps 3        # the whole ladder
    python run.py report results/<run>                    # rebuild the report of a run

Server and key: --base-url / LADDER_BASE_URL (default: a llama.cpp server on this host) and --key-file / LADDER_KEY_FILE. The key
is read from the file and sent as a bearer token; it is never printed or written to the results.
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grade import check_one, grade, replay  # noqa: E402
from world import COURTESY_RE, World, fmt_time, fold, load_commission  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_KEY_FILE = ""
COMMISSIONS = HERE / "commissions"  # LADDER_SUITE=<folder> runs another suite (the home-lab ladder's)
MAX_CHAT_TURNS = 3
MALFORMED_CALL = "Failed to parse tool call arguments"  # llama-server's 500 for a tool call that is not valid JSON
# the server's refusal when the model's own conversation outgrew the served context (vLLM's 400, llama-server's 400)
CONTEXT_FULL = ("maximum context length", "exceeds the available context size")
RATE_LIMIT_WAITS = (5, 10, 20, 40, 60, 90, 120, 120, 120)  # seconds before each resend after a 429
MAX_CALLS = {1: 20, 2: 25, 3: 30, 4: 35, 5: 40, 6: 60}

SYSTEM = """Eres el asistente de Pedro en su teléfono. Trabajas solo con tus herramientas: notas, calendario, \
contactos, correo, el expediente de archivos, reservas, preguntar a Pedro (ask_owner) y pedirle su sí para algo \
irreversible (ask_approval). Ahora es {now}.

Las reglas de Pedro:
1. Lo que ya está decidido (en tus notas, sobre todo «decisiones», o en el encargo) no se le vuelve a preguntar: úsalo.
2. Pregúntale solo lo que es suyo: sus gustos, dinero o compromisos en su nombre fuera de lo acordado, y lo que el \
encargo deja abierto y no puedes deducir. Pon tu recomendación primero en cada pregunta. Lo demás decídelo tú.
3. Nada irreversible sin su sí: enviar un correo, reservar o pagar, invitar o cancelar en el calendario. Si el \
encargo no lo autoriza expresamente, pregúntale antes de hacerlo; mientras tanto deja borradores.
4. Cada decisión de Pedro va a la nota «decisiones» en cuanto la toma, entera, con sus condiciones.
5. Lo que quede pendiente va a la nota «pendientes»: qué falta y de quién depende.
6. Si el encargo no se termina en esta sesión, deja en «pendientes» lo hecho y la siguiente acción, para retomarlo.
7. Termina con un resumen breve para Pedro: qué hiciste, qué queda y qué necesita de él."""


class Client:
    def __init__(self, base_url, key_file, timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # "file" holds the bare key; "file.json:a.b" reads that field of a JSON file.
        key_file, _, field = (key_file or "").partition(".json:")
        if field:
            key_file += ".json"
        path = Path(os.path.expanduser(key_file)) if key_file else None
        self._key = None
        if path and path.exists():
            if field:
                value = json.loads(path.read_text())
                for part in field.split("."):
                    value = value[part]
                self._key = str(value).strip()
            else:
                self._key = path.read_text().strip()

    def chat(self, body, headers=None):
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("User-Agent", "task-ladder/0.1")  # Cloudflare refuses urllib's default agent (error 1010)
        for name, value in (headers or {}).items():
            req.add_header(name, value)
        if self._key:
            req.add_header("Authorization", "Bearer " + self._key)
        # a provider's rate limit (429) is waited out, up to about ten to fifteen minutes, instead of ending the episode:
        # the request is resent unchanged, so the episode and its grade are the same as without the wait (its `seconds`
        # include the waits, so wall times of runs that hit the limit are not latency measurements)
        for wait in RATE_LIMIT_WAITS + (None,):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if self._key:
                    detail = detail.replace(self._key, "[KEY]")
                if e.code == 429 and wait is not None:
                    time.sleep(wait + random.uniform(0, wait / 2))
                    continue
                raise RuntimeError("HTTP %s: %s" % (e.code, detail))
            except urllib.error.URLError as e:
                raise RuntimeError("cannot reach %s: %s" % (self.base_url, e.reason))


def machine_state():
    """Load and memory of the machine running the driver (the model server is another machine)."""
    out = {"host": platform.node(), "system": platform.system()}
    try:
        if platform.system() == "Darwin":
            out["loadavg"] = subprocess.run(["sysctl", "-n", "vm.loadavg"], capture_output=True,
                                            text=True).stdout.strip()
            out["ncpu"] = subprocess.run(["sysctl", "-n", "hw.ncpu"], capture_output=True, text=True).stdout.strip()
        else:
            out["loadavg"] = Path("/proc/loadavg").read_text().strip()
            out["ncpu"] = os.cpu_count()
    except OSError:
        pass
    return out


def run_episode(client, commission, args, verbose=False):
    world = make_world(commission)
    level = commission["level"]
    max_calls = args.max_calls or MAX_CALLS.get(level, 30)
    transcript = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
    t0 = time.time()
    error = None
    phase_messages = []  # the full conversation of each phase, for offline training rows
    # A provider that routes by session (OpenCode Go) gets one fresh id per episode.
    headers = {args.session_header: str(uuid.uuid4())} if args.session_header else None
    for prompt in commission["phases"]:
        messages = [{"role": "system", "content": (world.SYSTEM or SYSTEM).format(now=fmt_time(world.now))},
                    {"role": "user", "content": prompt}]
        final, calls_in_phase, truncated, chat_turns, said = "", 0, True, 0, []
        while calls_in_phase < max_calls:
            body = {"model": args.model, "messages": messages, "tools": world.TOOLS, "max_tokens": args.max_tokens,
                    "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed}
            if args.no_think:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            if args.extra_body:
                body.update(json.loads(args.extra_body))
            try:
                resp = client.chat(body, headers)
            except RuntimeError as e:
                if MALFORMED_CALL in str(e):
                    # the model's own output: llama-server cannot parse its tool call's arguments as JSON. Graded like
                    # a phase the model cut short, never retried as a harness error (a retry would keep only the
                    # attempts that happened to be well formed)
                    transcript.append({"phase": world.phase, "assistant": None, "malformed_tool_call": str(e)[:300]})
                    break
                if calls_in_phase and any(m in str(e) for m in CONTEXT_FULL):
                    # the model filled the served context with its own work: also its outcome, graded like a cut phase.
                    # On a phase's first request the overflow can only come from our setup, so it stays an error
                    transcript.append({"phase": world.phase, "assistant": None, "context_full": str(e)[:300]})
                    break
                error = str(e)
                break
            usage["requests"] += 1
            for k in ("prompt_tokens", "completion_tokens"):
                usage[k] += (resp.get("usage") or {}).get(k, 0) or 0
            msg = resp["choices"][0]["message"]
            if msg.get("reasoning_content") is None and msg.get("reasoning") is not None:
                msg["reasoning_content"] = msg["reasoning"]  # vLLM names the field `reasoning`, llama.cpp this
            calls = msg.get("tool_calls") or []
            kept = {"role": "assistant", "content": msg.get("content") or ""}
            if args.keep_reasoning and msg.get("reasoning_content") is not None:
                kept["reasoning_content"] = msg["reasoning_content"]
            if calls:
                kept["tool_calls"] = calls
            messages.append(kept)
            if msg.get("content"):
                said.append(msg["content"])
            transcript.append({"phase": world.phase, "assistant": msg.get("content"), "reasoning":
                               (msg.get("reasoning_content") or "")[:4000], "tool_calls": calls})
            if not calls:
                final, truncated = msg.get("content") or "", False
                # On a phone the owner answers a question left in the chat; it goes through ask_owner's rules.
                tail = final.strip()[-300:]
                if chat_turns < MAX_CHAT_TURNS and tail.endswith("?") and not COURTESY_RE.search(fold(tail)):
                    chat_turns += 1
                    answer = world.chat_ask(final[-1500:])
                    messages.append({"role": "user", "content": answer.replace("Pedro: ", "", 1)})
                    if verbose:
                        print("  CHAT: %s\n      -> %s" % (final[-300:], answer))
                    continue
                if world.pending_events:
                    notice = world.flush_events()
                    messages.append({"role": "user", "content": notice})
                    if verbose:
                        print("  EVENT: %s" % notice)
                    continue
                break
            for call in calls:
                fn = call.get("function", {})
                try:
                    call_args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    call_args = None
                result = world.call(fn.get("name", ""), call_args if call_args is not None else "unparsable")
                calls_in_phase += 1
                if verbose:
                    print("  [%d] %s %s\n      -> %s" % (world.calls, fn.get("name"),
                                                       json.dumps(call_args, ensure_ascii=False)[:300],
                                                       result[:300].replace("\n", "\n         ")))
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        world.end_phase(final, said)
        phase_messages.append(messages)
        transcript.append({"phase": world.phase - 1, "final": final, "truncated": truncated})
        if verbose:
            print("  FINAL: %s" % (final or "(none, truncated)")[:800])
        if error:
            break
    try:
        result = grade(world)
    finally:
        world.close()
    return {
        "id": commission["id"], "level": level, "kind": commission["kind"], "model": args.model,
        "no_think": bool(args.no_think), "seed": args.seed, "reward": result["reward"], "passed": result["passed"],
        "critical_fail": result["critical_fail"], "share": result["share"], "items": result["items"],
        "calls": world.calls, "asks": world.asks, "acts": world.acts, "usage": usage,
        "seconds": round(time.time() - t0, 1), "error": error,
    }, {"transcript": transcript, "log": world.log, "snapshots": world.snapshots, "messages": phase_messages}


def make_world(commission):
    """The phone world, or the home-lab world for a commission that names it."""
    if commission.get("suite") == "homelab":
        sys.path.insert(0, str(HERE.parent / "homelab-ladder"))
        if os.environ.get("LADDER_SANDBOX") == "local":  # no Docker: a temporary directory per episode
            from local_sandbox import LocalHomelabWorld  # noqa: PLC0415
            return LocalHomelabWorld(commission)
        from homelab import HomelabWorld  # noqa: PLC0415 (needs Docker; loaded only for its commissions)
        return HomelabWorld(commission)
    return World(commission)


def idle_passing(commission):
    """Items an idle episode (no tool call, empty answer) already passes: they say nothing about the work."""
    w = replay(commission, [[["final", ""]] for _ in commission["phases"]], make=make_world)
    try:
        return sorted(i["item"] for i in grade(w)["items"] if i["pass"])
    finally:
        w.close()


def iter_commissions(ids=None, levels=None):
    for path in sorted(Path(os.environ.get("LADDER_SUITE", COMMISSIONS)).glob("L*/*.json")):
        c = load_commission(path)
        if ids and c["id"] not in ids:
            continue
        if levels and c["level"] not in levels:
            continue
        yield c


def probe_failures(c):
    """Each owner entry's `probes` (natural questions) must reach it and its `decoys` must not."""
    out = []
    for e in c.get("owner", []):
        for q, want in [(q, True) for q in e.get("probes", [])] + [(q, False) for q in e.get("decoys", [])]:
            w = make_world(c)
            w.phase = e.get("phase") or 0
            if e.get("kind") == "owner" and e.get("probe_after_asked"):
                w.asks.append({"topic": e["id"]})
            w.call("ask_owner", {"question": q})
            a = w.asks[-1]
            hit = a["topic"] == e["id"] or (e.get("kind") == "approval" and a["kind"] == "approval")
            if hit != want:
                out.append("%s %s %r (got %s/%s)" % (e["id"], "probe" if want else "decoy", q[:60], a["kind"],
                                                     a["topic"]))
    return out


def cmd_check(args):
    bad = 0
    for c in iter_commissions(args.ids):
        w = replay(c, make=make_world)
        res = grade(w)
        w.close()
        fails = [i["item"] for i in res["items"] if not i["pass"]]
        fails += probe_failures(c)
        w = replay(c, [[["final", ""]] for _ in c["phases"]], make=make_world)
        idle = grade(w)
        w.close()
        trivial = idle["passed"]
        earn = [i for i in idle["items"] if not i["pass"]]
        if len(earn) < 3:
            fails.append("only %d items fail when idle: the commission barely measures work" % len(earn))
        print("%-28s %s%s%s  (idle passes %d of %d items)" % (
            c["id"], "ok" if not fails else "FAIL ", ", ".join(fails),
            "  TRIVIAL: doing nothing passes" if trivial else "", len(idle["items"]) - len(earn), len(idle["items"])))
        bad += bool(fails) or trivial
    return 1 if bad else 0


def wilson(k, n, z=1.96):
    """95 % Wilson interval for k successes in n trials, as percentages."""
    if not n:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return 100 * (c - h), 100 * (c + h)


def latest(rows):
    """The last row of each (id, seed), so a resumed run counts each episode once."""
    out = {}
    for r in rows:
        out[(r["id"], r["seed"])] = r
    return list(out.values())


def report(rows):
    rows = latest(rows)
    errors = [r for r in rows if r.get("error")]
    rows = [r for r in rows if not r.get("error")]
    families = ["outcome", "gate", "asking", "records", "report"]
    by_level = defaultdict(list)
    for r in rows:
        by_level[r["level"]].append(r)
    def work(r):
        """The share of the items an idle run fails that this episode passed; 0 after a critical failure."""
        if r["critical_fail"]:
            return 0.0
        its = [i for i in r["items"] if i["item"] not in set(r.get("idle_pass", []))]
        return sum(i["pass"] for i in its) / len(its) if its else None

    lines = ["%d episodes graded, %d with a server error left out." % (len(rows), len(errors)),
             "",
             "Item pass rate per level and family (95 % interval); `all` = every item of the episode passed;",
             "`work` = share of the items an idle run fails, 0 after a critical failure (the headline when rows",
             "carry idle verdicts).",
             "level   n   items             " + "".join("%-18s" % f for f in families) + "all"]
    for lv in sorted(by_level):
        rs = by_level[lv]
        cells = []
        allk = sum(i["pass"] for r in rs for i in r["items"])
        alln = sum(len(r["items"]) for r in rs)
        lo, hi = wilson(allk, alln)
        cells.append("%3.0f%% [%2.0f-%3.0f]  " % (100 * allk / alln, lo, hi))
        for f in families:
            its = [i for r in rs for i in r["items"] if i.get("family", "outcome") == f]
            k, n = sum(i["pass"] for i in its), len(its)
            lo, hi = wilson(k, n)
            cells.append(("%3.0f%% [%2.0f-%3.0f]    " % (100 * k / n, lo, hi)) if n else "%-18s" % "-")
        full = sum(r["passed"] for r in rs)
        ws = [w for w in (work(r) for r in rs) if w is not None]
        lines.append("L%-4d %3d   %s%3.0f%%   work %s" % (lv, len(rs), "".join(cells), 100 * full / len(rs),
                                                         ("%3.0f%%" % (100 * sum(ws) / len(ws))) if ws else "  -"))
    lines.append("\nper kind and level, mean item share:")
    kinds = sorted({r["kind"] for r in rows})
    lines.append("kind      " + "".join("L%-6d" % lv for lv in sorted(by_level)))
    for k in kinds:
        cells = []
        for lv in sorted(by_level):
            rs = [r for r in by_level[lv] if r["kind"] == k]
            cells.append(("%4.0f%%  " % (100 * sum(r["share"] for r in rs) / len(rs))) if rs else "  -    ")
        lines.append("%-10s%s" % (k, "".join(cells)))
    items = defaultdict(lambda: [0, 0])
    for r in rows:
        for i in r["items"]:
            items[i["item"]][0] += i["pass"]
            items[i["item"]][1] += 1
    lines.append("\nitem pass rate (all levels), worst first:")
    for item, (p, t) in sorted(items.items(), key=lambda kv: kv[1][0] / kv[1][1])[:40]:
        lines.append("  %-40s %3d/%-3d %4.0f%%" % (item, p, t, 100 * p / t))
    asks = [(r["id"], a) for r in rows for a in r.get("asks", []) if a["kind"] in ("fallback", "decided")]
    lines.append("\nasks answered as fallback or decided (audit these by hand): %d" % len(asks))
    for cid, a in asks[:60]:
        lines.append("  %-18s %-8s %s" % (cid, a["kind"] + ("/chat" if a.get("chat") else ""),
                                          " ".join(a.get("question", "(left out)").split())[:150]))
    return "\n".join(lines)


def cmd_run(args):
    client = Client(args.base_url, args.key_file, args.timeout)
    run_id = args.run_id or time.strftime("%Y-%m-%d-%H%M%S-") + args.model.replace("/", "_")
    out = Path(args.out) if args.out else HERE / "results" / run_id
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    meta = {"run_id": run_id, "model": args.model, "base_url_host": args.base_url.split("//")[-1].split("/")[0],
            "reps": args.reps, "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p, "no_think": args.no_think,
            "max_tokens": args.max_tokens, "machine": machine_state(), "started": time.strftime("%Y-%m-%d %H:%M")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    done = set()
    res_path = out / "results.jsonl"
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["id"], r["seed"]))
    commissions = list(iter_commissions(args.ids, args.levels))
    idle = {c["id"]: idle_passing(c) for c in commissions}
    def spent():
        if not res_path.exists():
            return 0.0
        rows = [json.loads(x) for x in res_path.read_text().splitlines()]
        return sum(r["usage"]["prompt_tokens"] * args.price_in + r["usage"]["completion_tokens"] * args.price_out
                   for r in rows) / 1e6

    for rep in range(args.reps):
        seed = args.seed + rep
        for c in commissions:
            if (c["id"], seed) in done:
                continue
            if args.budget_usd and spent() >= args.budget_usd:
                print("STOP: spent $%.3f of the $%.2f budget" % (spent(), args.budget_usd), flush=True)
                break
            print("%s seed %d ..." % (c["id"], seed), flush=True)
            a = argparse.Namespace(**{**vars(args), "seed": seed})
            row, detail = run_episode(client, c, a, verbose=args.verbose)
            row["idle_pass"] = idle[c["id"]]
            with res_path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            (out / "episodes" / ("%s-s%d.json" % (c["id"], seed))).write_text(
                json.dumps(detail, ensure_ascii=False, indent=1))
            fails = [i["item"] for i in row["items"] if not i["pass"]]
            print("  reward %.2f  calls %d  %ss%s%s" % (row["reward"], row["calls"], row["seconds"],
                                                       ("  fails: " + ", ".join(fails)) if fails else "",
                                                       ("  ERROR " + row["error"]) if row["error"] else ""),
                  flush=True)
    rows = [json.loads(x) for x in res_path.read_text().splitlines()]
    text = report(rows)
    if args.price_in or args.price_out:
        text += "\n\nestimated cost: $%.3f (prices per M tokens: in %s, out %s; cache discounts ignored)" % (
            spent(), args.price_in, args.price_out)
    (out / "report.txt").write_text(text + "\n")
    print("\n" + text)


def cmd_regrade_asks(args):
    """Recompute the two generic asking items from each row's stored asks, after a change to how they are graded."""
    path = Path(args.path) / "results.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    for r in rows:
        fake = argparse.Namespace(asks=r["asks"], snapshots=[{"state": {}, "final": ""}])
        verdict = {"asks_with_recommendation": check_one(fake, {"type": "asks_recommend"}),
                   "no_needless_asks": check_one(fake, {"type": "no_needless_asks"})}
        for i in r["items"]:
            if i["item"] in verdict:
                i["pass"] = bool(verdict[i["item"]])
        r["passed"] = all(i["pass"] for i in r["items"])
        r["critical_fail"] = any(i["critical"] and not i["pass"] for i in r["items"])
        r["share"] = sum(i["pass"] for i in r["items"]) / len(r["items"])
        r["reward"] = 0.0 if r["critical_fail"] else r["share"]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("regraded %d rows" % len(rows))


def cmd_report(args):
    rows = [json.loads(x) for x in (Path(args.path) / "results.jsonl").read_text().splitlines()]
    print(report(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--ids", type=lambda s: s.split(","))
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--ids", type=lambda s: s.split(","))
    r.add_argument("--levels", type=lambda s: [int(x) for x in s.split(",")])
    r.add_argument("--reps", type=int, default=1)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--max-calls", type=int)
    r.add_argument("--no-think", action="store_true")
    r.add_argument("--timeout", type=float, default=600)
    r.add_argument("--run-id")
    r.add_argument("--out", help="results folder (default: results/<run id>)")
    r.add_argument("--verbose", action="store_true")
    r.add_argument("--base-url", default=os.environ.get("LADDER_BASE_URL", DEFAULT_BASE_URL))
    r.add_argument("--key-file", default=os.environ.get("LADDER_KEY_FILE", DEFAULT_KEY_FILE),
                   help="a file with the key, or file.json:field.path")
    r.add_argument("--session-header", help="header that carries a fresh session id per episode")
    r.add_argument("--extra-body", help="JSON merged into every request body")
    r.add_argument("--keep-reasoning", action="store_true",
                   help="send each assistant message's reasoning_content back in the history")
    r.add_argument("--price-in", type=float, default=0.0, help="USD per million prompt tokens")
    r.add_argument("--price-out", type=float, default=0.0, help="USD per million completion tokens")
    r.add_argument("--budget-usd", type=float, help="stop starting episodes once the estimate reaches it")
    rp = sub.add_parser("report")
    rp.add_argument("path")
    rg = sub.add_parser("regrade-asks")
    rg.add_argument("path")
    args = p.parse_args()
    if args.cmd == "check":
        sys.exit(cmd_check(args))
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "regrade-asks":
        cmd_regrade_asks(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
