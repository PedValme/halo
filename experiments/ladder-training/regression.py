#!/usr/bin/env python3
"""General-capability regression check: Gemma 4 26B-A4B base vs. our LoRA fine-tune(s), on IFEval and MMLU-Pro.

The post-training tracks' judges run a general check for regressions; this is ours, run first. EleutherAI's
lm-evaluation-harness talks to an OpenAI-compatible chat endpoint (vLLM serving the base and the adapters, the way
serve_modal.py serves them) and a table of scores with 95 % intervals, plus the paired base -> adapter differences,
comes out at the end.

    # on a machine with a GPU and vLLM (inside the Halo image: `whitehalo shell -- python3 ...`)
    python3 regression.py run --adapter r1-300=/path/to/checkpoint-300 --out-dir regression-out

    # against a server that already runs (e.g. the Modal one; the key goes in OPENAI_API_KEY, never on the line)
    python3 regression.py eval --base-url https://<server>/v1 --adapter-name r1-300 --out-dir regression-out

    # as a Hugging Face Job on one H200 (needs HF_TOKEN in the environment; --dry-run shows the spec, costs nothing)
    python3 regression.py launch --adapter r1-300=/path/to/checkpoint-300 --smoke --dry-run
    python3 regression.py launch --adapter r1-300=/path/to/checkpoint-300
    # a merged bf16 model on the Hub, a chosen MMLU-Pro seed and a 3 h limit (the r7 gate)
    python3 regression.py launch --merged r7=<org>/<merged repo> --seed 20261208 --timeout 3h --dry-run
    # the same without uploading the model: the job merges a local adapter into the base on its own disk
    python3 regression.py launch --merge-adapter r7=out/r7/<adapter folder> --seed 20261208 --timeout 3h --dry-run

    # against a llama.cpp router (one request at a time; the router serves the base as
    # gemma-4-26b-a4b-qat and the fine-tune as gemma-4-26b-a4b-qat-ft, so those are the names to pass). The key is read
    # from a file inside the command, never printed. --chat-template-kwargs is merged into every request body and is
    # recorded in the report; use a separate --out-dir per mode (a run refuses to mix settings in one out-dir).
    OPENAI_API_KEY=$(cat <key file>) python3 regression.py eval \\
        --base-url http://<llama.cpp host>:<port>/v1 --base-name gemma-4-26b-a4b-qat \\
        --adapter-name gemma-4-26b-a4b-qat-ft --concurrency 1 --ifeval-limit 100 --per-category 5 \\
        --chat-template-kwargs '{"enable_thinking": false}' --out-dir regression-local-nothink

    python3 regression.py select      # the fixed MMLU-Pro subset (indices per category), no GPU
    python3 regression.py report DIR  # rebuild the table from a finished run

What is measured, and why it is not broken by thought tokens
- IFEval, all 541 prompts, zero-shot; MMLU-Pro, 20 questions per category (14 categories, 280), 5-shot as multi-turn
  chat (`--fewshot_as_multiturn` is passed explicitly; lm-eval 0.4.13's `run` CLI also enables it by itself with
  `--apply_chat_template`, while the Python `evaluate()` default is False), picked with a fixed seed from the test split, the same questions for every model. Both are generative.
- The server renders the chat template the adapters were trained with (thinking on, as served in serve_modal.py) and
  runs vLLM's `gemma4` reasoning parser, so the thought channel goes to the message's reasoning field and
  `message.content`, the only field lm-eval reads, holds the answer. As a second guard lm-eval is given
  `think_end_token=<channel|>`, which would drop anything up to that marker if a thought leaked.
- lm-eval reaches the server through a pass-through proxy that records each completion's `finish_reason`, token count
  and field sizes, so the report counts empty answers, answers cut at `--max-gen-toks` (`finish_reason: length`; a
  cut inside the thought leaves `content` empty and scores as wrong, which is right for a regression check) and leaks.
- Stop strings are replaced by one that never occurs: vLLM checks them against the thought too, and the tasks' own
  ("Question:", "Q:") can appear in a thought and cut it.
- Sampling as Google's model card recommends for Gemma 4 with thinking (temperature 1.0, top_p 0.95, top_k 64; the
  server adds min_p 0.05, as serve_modal.py serves). Greedy decoding loops inside the thought until the budget runs
  out. lm-eval sends the same seed with every request, so a rerun on the same server repeats closely; the report's
  intervals are about the questions drawn, not about sampling noise.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------------------
# What serve_modal.py serves is decided in ladder_serving.py (stdlib only): the model and revision, the chat template,
# the vLLM flags and the k_proj -> v_proj LoRA copy. It is imported here, never duplicated. The served name of the
# base is serve_modal.py's BASE_NAME, read as a literal because that module imports `modal`.
# ---------------------------------------------------------------------------------------------------------------
sys.path.insert(0, str(HERE))
from ladder_serving import (BASE_MODEL, BASE_REVISION, TEMPLATE, VLLM_IMAGE, add_shared_value_lora,  # noqa: E402
                            vllm_serve_args)

SERVE_MODAL = HERE / "serve_modal.py"


def served_base_name(path=SERVE_MODAL):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "BASE_NAME":
            return ast.literal_eval(node.value)
    raise RuntimeError("serve_modal.py no longer defines BASE_NAME")


# ---------------------------------------------------------------------------------------------------------------
# The fixed MMLU-Pro subset
# ---------------------------------------------------------------------------------------------------------------
# Rows per category in TIGER-Lab/MMLU-Pro's test split (counted 2026-12-08, 12032 rows). lm-eval's mmlu_pro_<cat>
# task filters the split by category, so a question's index is its position among that category's rows.
MMLU_PRO_TEST_COUNTS = {
    "biology": 717, "business": 789, "chemistry": 1132, "computer science": 410, "economics": 844,
    "engineering": 969, "health": 818, "history": 381, "law": 1101, "math": 1351, "other": 924,
    "philosophy": 499, "physics": 1299, "psychology": 798,
}
SEED = 20261208
PER_CATEGORY = 20
THINK_END = "<channel|>"
THINK_MARKS = ("<|channel>", "<channel|>")
NEVER_STOP = "<|no-stop-string|>"
# Per answer, thought included. At 4096 the base cut half its IFEval thoughts (it drafts and re-checks the answer
# inside the thought) and the adapter, which thinks longer, most of its MMLU-Pro ones; the report's truncated column
# says whether this budget still cuts.
MAX_GEN_TOKS = 16384
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}  # Gemma 4 model card, thinking on


def mmlu_pro_task(category):
    return "mmlu_pro_" + category.replace(" ", "_")


def select_mmlu_pro(seed=SEED, per_category=PER_CATEGORY, counts=MMLU_PRO_TEST_COUNTS):
    """{lm-eval task: sorted question indices}. String seeds are hashed with SHA-512, the same on every Python."""
    return {mmlu_pro_task(cat): sorted(random.Random("%s:%s" % (seed, cat)).sample(range(n), per_category))
            for cat, n in sorted(counts.items())}


# ---------------------------------------------------------------------------------------------------------------
# Statistics: Wilson intervals, cluster and paired bootstrap, no numpy
# ---------------------------------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _pct(xs, q):
    xs = sorted(xs)
    i = q * (len(xs) - 1)
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def bootstrap(items, stat, reps=2000, seed=0):
    """95 % percentile interval of stat(resampled items); items are resampled whole (a prompt with its instructions)."""
    rng = random.Random(seed)
    n = len(items)
    vals = [stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(reps)]
    return _pct(vals, 0.025), _pct(vals, 0.975)


# a metric's per-question record is (correct, total): (0/1, 1) for a question, (k, m) for a prompt with m instructions
def ratio(items):
    t = sum(m for _, m in items)
    return sum(k for k, _ in items) / t if t else float("nan")


def paired_delta(a, b, reps=2000, seed=0):
    """b - a over questions both models answered: (delta, lo, hi, n). Pairs are resampled together."""
    keys = sorted(set(a) & set(b))
    pairs = [(a[k], b[k]) for k in keys]
    if not pairs:
        return float("nan"), float("nan"), float("nan"), 0
    d = lambda ps: ratio([x[1] for x in ps]) - ratio([x[0] for x in ps])  # noqa: E731
    lo, hi = bootstrap(pairs, d, reps, seed)
    return d(pairs), lo, hi, len(pairs)


# ---------------------------------------------------------------------------------------------------------------
# lm-eval runs and their output
# ---------------------------------------------------------------------------------------------------------------
SUITES = ("ifeval", "mmlu_pro")
# (suite, lm-eval metric key, label, how it is aggregated)
METRICS = [
    ("ifeval", "prompt_level_strict_acc", "IFEval prompt-level strict", "prompt"),
    ("ifeval", "prompt_level_loose_acc", "IFEval prompt-level loose", "prompt"),
    ("ifeval", "inst_level_strict_acc", "IFEval instruction-level strict", "inst"),
    ("ifeval", "inst_level_loose_acc", "IFEval instruction-level loose", "inst"),
    ("mmlu_pro", "exact_match", "MMLU-Pro (fixed subset)", "prompt"),
]


def ensure_lm_eval(venv_dir, version="0.4.13"):
    """A python that can run `-m lm_eval`. It lives in its own venv: lm-eval's pins must not touch vLLM's."""
    probe = [sys.executable, "-c", "import lm_eval, langdetect, immutabledict"]
    if subprocess.run(probe, capture_output=True).returncode == 0:
        return sys.executable
    py = Path(venv_dir) / "bin" / "python"
    spec = "lm_eval[api,ifeval]==%s" % version
    if not py.exists():
        uv = shutil.which("uv")
        if uv:
            subprocess.run([uv, "venv", "-q", "--python", sys.executable, str(venv_dir)], check=True)
        else:
            subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    uv = shutil.which("uv")
    cmd = [uv, "pip", "install", "-q", "--python", str(py), spec] if uv else [str(py), "-m", "pip", "install", "-q", spec]
    subprocess.run(cmd, check=True)
    return str(py)


def gen_kwargs(max_gen_toks, temperature, top_p, top_k):
    """lm-eval's --gen_kwargs; keys it does not know (top_p, top_k) go into the request body as they are."""
    sampled = temperature > 0
    kw = "max_gen_toks=%d,temperature=%s,do_sample=%s" % (max_gen_toks, temperature, sampled)
    kw += ",top_p=%s,top_k=%d" % (top_p, top_k) if sampled else ""
    return kw + ",until=" + NEVER_STOP


def parse_json_object(text, flag):
    """A flag's JSON object, or None."""
    if text is None:
        return None
    try:
        value = json.loads(text)
    except ValueError as e:
        raise SystemExit("%s is not JSON: %s" % (flag, e))
    if not isinstance(value, dict):
        raise SystemExit("%s wants a JSON object, got %r" % (flag, text))
    return value


def request_extras(template_kwargs, extra_body):
    """What the proxy merges into a request body: --extra-body at the top level, then chat_template_kwargs."""
    if template_kwargs is not None and "chat_template_kwargs" in (extra_body or {}):
        raise SystemExit("chat_template_kwargs is in --extra-body and --chat-template-kwargs: give it once")
    return {**(extra_body or {}), **({"chat_template_kwargs": template_kwargs} if template_kwargs is not None else {})}


def lm_eval_cmd(py, suite, model, base_url, out_dir, samples_file, concurrency, gen, limit):
    chat_url = base_url.rstrip("/") + "/chat/completions"
    margs = ["model=%s" % model, "base_url=%s" % chat_url, "num_concurrent=%d" % concurrency, "max_retries=3",
             "timeout=3600", "tokenized_requests=False", "tokenizer_backend=None", "think_end_token=%s" % THINK_END]
    cmd = [py, "-m", "lm_eval", "run", "--model", "local-chat-completions", "--model_args", ",".join(margs),
           "--apply_chat_template", "--fewshot_as_multiturn", "--log_samples", "--output_path", str(out_dir),
           "--seed", "0,1234,1234,1234", "--gen_kwargs", gen]
    if suite == "ifeval":
        cmd += ["--tasks", "ifeval"] + (["--limit", str(limit)] if limit else [])
    else:
        sel = json.loads(Path(samples_file).read_text())
        cmd += ["--tasks", ",".join(sel), "--samples", Path(samples_file).read_text().strip()]
    return cmd


class RecordingProxy(ThreadingHTTPServer):
    """Forwards /v1/* to `upstream` (a /v1 URL) and appends one JSON line per chat completion to `self.sink`.

    lm-eval keeps only `message.content`; the line keeps what says why an answer is empty or cut: finish_reason, the
    completion's token count, the sizes of content and reasoning, and the thought's tail when the budget cut it."""
    daemon_threads = True

    def __init__(self, upstream):
        super().__init__(("127.0.0.1", 0), _ProxyHandler)
        self.upstream = upstream.rstrip("/")
        self.extras = {}  # merged into every forwarded request body, top level
        self.sink = None
        self.lock = threading.Lock()

    @property
    def url(self):
        return "http://127.0.0.1:%d/v1" % self.server_address[1]

    def record(self, body):
        u = body.get("usage") or {}
        for c in body.get("choices") or []:
            m = c.get("message") or {}
            content = m.get("content") or ""
            reasoning = m.get("reasoning") or m.get("reasoning_content") or ""
            rec = {"model": body.get("model"), "finish_reason": c.get("finish_reason"),
                   "completion_tokens": u.get("completion_tokens"), "content_chars": len(content.strip()),
                   "reasoning_chars": len(reasoning), "leaked": any(t in content for t in THINK_MARKS)}
            if c.get("finish_reason") == "length":
                rec["tail"] = (reasoning or content)[-600:]
            with self.lock:
                if self.sink:
                    with open(self.sink, "a") as f:
                        f.write(json.dumps(rec) + "\n")


class _ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("content-type", "authorization")}
        if self.server.extras:
            data = json.dumps({**json.loads(data), **self.server.extras}).encode()
        req = urllib.request.Request(self.server.upstream + self.path[len("/v1"):], data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                status, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            status, body = e.code, e.read()
        if status == 200 and self.path.endswith("/chat/completions"):
            with contextlib.suppress(ValueError):
                self.server.record(json.loads(body))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def write_run_meta(out, meta, rerun):
    """run_meta.json records how the run was set up. Models are kept apart by folder, but not the settings, so a
    second run into the same out-dir with other settings must say --rerun (which redoes every suite it lists)."""
    f = Path(out) / "run_meta.json"
    if f.exists():
        old = json.loads(f.read_text())
        bodies = old.get("extra_body", {})
        if not rerun:
            diff = sorted(k for k in meta if k not in ("concurrency", "extra_body") and old.get(k) != meta[k])
            diff += ["extra_body of " + m for m, b in meta["extra_body"].items() if m in bodies and bodies[m] != b]
            if diff:
                raise SystemExit("%s was run with other settings (%s); use another --out-dir or --adapter-label, or "
                                 "--rerun to redo it" % (out, ", ".join(diff)))
        meta["extra_body"] = {**bodies, **meta["extra_body"]}
        if "merged_adapters" in old:  # written by cmd_run after a merge, not part of the settings compared above
            meta["merged_adapters"] = {**old["merged_adapters"], **meta.get("merged_adapters", {})}
    f.write_text(json.dumps(meta, indent=1))


def run_lm_eval(args, models, base_url, served=None):
    """models are the labels (folders, report rows), the base first; served maps a label to the server's model name.
    --extra-body goes to the adapters only: the base has no LoRA to scale."""
    served = served or {}
    out = Path(args.out_dir)
    # The venv goes on local disk, never in out_dir: on a Job /out is a bucket volume, where indexing lm-eval's
    # ~15,000 task files at every start is slow enough to stall a run.
    py = args.lm_eval_python or ensure_lm_eval(Path(args.work_dir) / "lm-eval-venv")
    per_cat = 1 if args.smoke else args.per_category
    samples_file = out / "mmlu_pro_samples.json"
    samples_file.write_text(json.dumps(select_mmlu_pro(args.seed, per_cat), indent=1))
    timings_file = out / "timings.json"
    timings = json.loads(timings_file.read_text()) if timings_file.exists() else {}
    gen = gen_kwargs(args.max_gen_toks, args.temperature, args.top_p, args.top_k)
    template_kwargs = parse_json_object(args.chat_template_kwargs, "--chat-template-kwargs")
    extra_body = parse_json_object(args.extra_body, "--extra-body")
    ifeval_limit = args.ifeval_limit or (8 if args.smoke else None)
    write_run_meta(out, {"chat_template_kwargs": template_kwargs, "extra_body": {m: extra_body for m in models[1:]},
                         "ifeval_limit": ifeval_limit,
                         "mmlu_pro_per_category": per_cat, "mmlu_pro_seed": args.seed, "gen_kwargs": gen,
                         "concurrency": args.concurrency}, args.rerun)
    proxy = RecordingProxy(base_url)
    proxy.extras = request_extras(template_kwargs, None)
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    try:
        for model in models:
            for suite in SUITES:
                tag = "%s/%s" % (model, suite)
                if tag in timings and not args.rerun:
                    print("skip %s (done in %ds; --rerun to redo)" % (tag, timings[tag]), flush=True)
                    continue
                dest = out / "lm-eval" / model / suite
                dest.mkdir(parents=True, exist_ok=True)
                proxy.extras = request_extras(template_kwargs, extra_body if model != models[0] else None)
                proxy.sink = dest / "requests.jsonl"
                proxy.sink.write_text("")
                cmd = lm_eval_cmd(py, suite, served.get(model, model), proxy.url, dest, samples_file, args.concurrency, gen,
                                  ifeval_limit)
                print("== %s: lm-eval started (%s)" % (tag, gen), flush=True)
                t0 = time.time()
                subprocess.run(cmd, check=True)
                timings[tag] = int(time.time() - t0)
                timings_file.write_text(json.dumps(timings, indent=1))
                print("== %s: %ds" % (tag, timings[tag]), flush=True)
    finally:
        proxy.shutdown()
    return timings


def load_samples(out_dir, model, suite):
    """{metric: {(task, doc_id): (correct, total)}} plus the answer-health counts, from lm-eval's samples files."""
    root = Path(out_dir) / "lm-eval" / model / suite
    files = sorted(root.rglob("samples_*.jsonl"))
    if not files:
        raise FileNotFoundError("no samples under %s: the lm-eval run did not finish" % root)
    metrics = {m: {} for s, m, _, _ in METRICS if s == suite}
    health = {"n": 0, "empty": 0, "leaked": 0}
    for f in files:
        task = f.name[len("samples_"):].rsplit("_", 1)[0] if suite != "ifeval" else "ifeval"
        for line in f.read_text().splitlines():
            rec = json.loads(line)
            key = (task, rec["doc_id"])
            for m in metrics:
                v = rec[m]
                metrics[m][key] = (sum(map(bool, v)), len(v)) if isinstance(v, list) else (int(bool(v)), 1)
            resp = rec["resps"][0][0] if rec.get("resps") else ""
            health["n"] += 1
            health["empty"] += not resp.strip()
            health["leaked"] += any(t in resp for t in THINK_MARKS)
    health.update(load_requests(root / "requests.jsonl"))
    return metrics, health


def load_requests(path):
    """Counts from the proxy's records: answers cut at the budget, leaks in the raw content (lm-eval's
    think_end_token strips them before its samples), and completion tokens (median, max)."""
    if not path.exists():
        return {"requests": None, "truncated": None, "tokens_median": None, "tokens_max": None}
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    toks = sorted(r["completion_tokens"] or 0 for r in recs)
    return {"requests": len(recs), "truncated": sum(r["finish_reason"] == "length" for r in recs),
            "leaked": sum(r["leaked"] for r in recs),
            "tokens_median": toks[len(toks) // 2] if toks else None, "tokens_max": toks[-1] if toks else None}


def pct(x):
    return "%5.1f" % (100 * x)


def build_report(out_dir, models, base, reps=2000):
    data = {}
    for model in models:
        data[model] = {}
        for suite in SUITES:
            data[model][suite] = load_samples(out_dir, model, suite)
    rows, report = [], {"models": {}, "delta": {}}
    for suite, key, label, kind in METRICS:
        for model in models:
            items = list(data[model][suite][0][key].values())
            val = ratio(items)
            if kind == "prompt":
                lo, hi = wilson(sum(k for k, _ in items), len(items))
            else:
                lo, hi = bootstrap(items, ratio, reps)
            rows.append((label, model, val, lo, hi, len(items)))
            report["models"].setdefault(model, {})[key] = {"value": val, "ci95": [lo, hi], "n": len(items)}
    lines = ["## Scores (95 % interval: Wilson for question-level accuracy, bootstrap over prompts for instruction-level)",
             "", "| metric | model | score % | 95 % CI | n |", "|---|---|---:|---|---:|"]
    for label, model, val, lo, hi, n in rows:
        lines.append("| %s | %s | %s | %s to %s | %d |" % (label, model, pct(val), pct(lo), pct(hi), n))
    flagged = []
    if base in models and len(models) > 1:
        lines += ["", "## Change from %s (paired bootstrap over the same questions)" % base, "",
                  "| metric | model | delta, points | 95 % CI | verdict |", "|---|---|---:|---|---|"]
        for suite, key, label, _ in METRICS:
            for model in models:
                if model == base:
                    continue
                d, lo, hi, n = paired_delta(data[base][suite][0][key], data[model][suite][0][key], reps)
                verdict = "REGRESSION" if hi < 0 else ("improvement" if lo > 0 else "no clear change")
                if hi < 0:
                    flagged.append("%s / %s" % (label, model))
                lines.append("| %s | %s | %+.1f | %+.1f to %+.1f | %s |" % (label, model, 100 * d, 100 * lo, 100 * hi,
                                                                          verdict))
                report["delta"].setdefault(model, {})[key] = {"delta": d, "ci95": [lo, hi], "n": n, "verdict": verdict}
    lines += ["", "## Answer health (truncated: cut at the token budget, finish_reason length; a cut inside the thought "
              "leaves the answer empty; leaked: a thought marker in the answer)", "",
              "| model | suite | responses | empty | truncated | thought leaked | completion tokens, median / max |",
              "|---|---|---:|---:|---:|---:|---|"]
    na = lambda v: "n/a" if v is None else str(v)  # noqa: E731
    for model in models:
        for suite in SUITES:
            h = data[model][suite][1]
            report["models"][model].setdefault("health", {})[suite] = h
            lines.append("| %s | %s | %d | %d | %s | %d | %s / %s |" % (
                model, suite, h["n"], h["empty"], na(h["truncated"]), h["leaked"], na(h["tokens_median"]),
                na(h["tokens_max"])))
    lines += ["", "Regressions flagged: %s" % (", ".join(flagged) if flagged else "none")]
    meta_file = Path(out_dir) / "run_meta.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        report["meta"] = meta
        lines += ["", "Run settings: chat_template_kwargs %s; IFEval limit %s; MMLU-Pro %s per category (seed %s); "
                  "concurrency %s" % (json.dumps(meta.get("chat_template_kwargs")) if meta.get("chat_template_kwargs")
                                       is not None else "server default", meta.get("ifeval_limit") or "all 541",
                                       meta.get("mmlu_pro_per_category"), meta.get("mmlu_pro_seed"),
                                       meta.get("concurrency"))]
        lines += ["Extra request body (top level, adapters only): %s" % (
            "; ".join("%s %s" % (m, json.dumps(b)) for m, b in sorted(meta.get("extra_body", {}).items()) if b)
            or "none")]
    text = "\n".join(lines)
    out = Path(out_dir)
    (out / "report.md").write_text(text + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return text


# ---------------------------------------------------------------------------------------------------------------
# The server: vLLM with the base and the adapters, as serve_modal.py starts it
# ---------------------------------------------------------------------------------------------------------------
def parse_adapters(items, flag="--adapter"):
    out = {}
    for it in items or []:
        name, sep, src = it.partition("=")
        if not sep or not name or not src:
            raise SystemExit("%s wants NAME=PATH (a checkpoint folder, or a Hub repo as org/repo), got %r" % (flag, it))
        out[name] = src
    return out


def fetch_adapter(src, dest):
    """A local PEFT folder, or a Hub repo (HF_TOKEN from the environment); returns the folder."""
    p = Path(src).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(src, local_dir=str(dest)))


def prepare_adapters(adapters, work_dir):
    loras = []
    for name, src in adapters.items():
        folder = fetch_adapter(src, Path(work_dir) / "downloads" / name)
        cfg = json.loads((folder / "adapter_config.json").read_text())
        if cfg.get("r", 0) > 64:
            raise SystemExit("%s has rank %s; the server takes up to 64 (--max-lora-rank)" % (name, cfg.get("r")))
        served = Path(work_dir) / "adapters" / name
        n = add_shared_value_lora(folder, served)
        print("%s: rank %s, v_proj LoRA copied from k_proj on %d k_eq_v layers" % (name, cfg.get("r"), n), flush=True)
        loras.append({"name": name, "path": str(served)})
    return loras


def wait_healthy(url, proc, limit_s=45 * 60):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            raise SystemExit("vllm exited with %s before it was ready" % proc.returncode)
        try:
            with urllib.request.urlopen(url + "/health", timeout=10) as r:
                if r.status == 200:
                    print("vllm ready after %ds" % (time.time() - t0), flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(10)
    raise SystemExit("vllm not ready after %ds" % limit_s)


def find_template(explicit):
    if explicit:
        return Path(explicit)
    for root in (HERE.parents[1], HERE):
        if (root / TEMPLATE).exists():
            return root / TEMPLATE
    raise SystemExit("chat template %s not found next to the checkout; pass --template" % TEMPLATE)


# ---------------------------------------------------------------------------------------------------------------
# Hugging Face Job
# ---------------------------------------------------------------------------------------------------------------
JOB_IMAGE = VLLM_IMAGE  # the image serve_modal.py serves from: its vLLM knows gemma4
JOB_FLAVOR = "h200"  # 1x H200 141 GB, $5.00/h (HF Jobs hardware table)
JOB_TIMEOUT = "2h"


def stage_files(adapters, template, merge_adapters=None):
    """Files the job needs, as (source, path inside the staging folder). Adapters given as Hub repos are not staged.
    A --merge-adapter folder is always local and staged under merge-adapters/NAME (only the adapter, never a model)."""
    files = [(Path(__file__).resolve(), "regression.py"), (SERVE_MODAL, "serve_modal.py"),
             (HERE / "ladder_serving.py", "ladder_serving.py"), (template, TEMPLATE)]
    if merge_adapters:
        files.append((HERE / "merge_adapter.py", "merge_adapter.py"))
    for name, src in (merge_adapters or {}).items():
        p = Path(src).expanduser()
        if not p.is_dir():
            raise SystemExit("--merge-adapter %s=%s: wants a local PEFT adapter folder" % (name, src))
        files += [(p / f, "merge-adapters/%s/%s" % (name, f)) for f in ("adapter_model.safetensors", "adapter_config.json")]
    for name, src in adapters.items():
        p = Path(src).expanduser()
        if p.is_dir():
            files += [(p / f, "adapters/%s/%s" % (name, f)) for f in ("adapter_model.safetensors", "adapter_config.json")]
    return files


def job_spec(args, adapters):
    inner = ["python3", "/work/regression.py", "run", "--out-dir", "/out", "--work-dir", "/tmp/work"]
    for name, src in adapters.items():
        inner += ["--adapter", "%s=%s" % (name, "/work/adapters/%s" % name if Path(src).expanduser().is_dir() else src)]
    for name, src in parse_adapters(args.merged, flag="--merged").items():
        if Path(src).expanduser().exists():
            raise SystemExit("--merged %s=%s: a job downloads a merged model from the Hub; upload it and pass org/repo"
                             % (name, src))
        inner += ["--merged", "%s=%s" % (name, src)]
    for name in parse_adapters(getattr(args, "merge_adapter", None), flag="--merge-adapter"):
        inner += ["--merge-adapter", "%s=/work/merge-adapters/%s" % (name, name)]
    inner += ["--template", "/work/" + TEMPLATE, "--serve-modal", "/work/serve_modal.py",
              "--concurrency", str(args.concurrency), "--max-gen-toks", str(args.max_gen_toks), "--seed", str(args.seed)]
    inner += ["--smoke"] if args.smoke else []
    return {
        "image": args.image, "flavor": args.flavor, "timeout": args.timeout, "scheduling_timeout": "30m",
        "command": inner, "secrets": {"HF_TOKEN": "<from the HF_TOKEN environment variable>"},
        "env": {"PYTHONUNBUFFERED": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"},
        "labels": {"project": "halo-competition", "purpose": "regression-check"},
        "name": args.name,
    }


def cli_equivalent(spec):
    import shlex
    return " ".join(["hf", "jobs", "run", "--detach", "--name", spec["name"], "--flavor", spec["flavor"],
                     "--timeout", spec["timeout"], "--secrets", "HF_TOKEN", "-e", "PYTHONUNBUFFERED=1",
                     "-v", "./<staging>:/work", "-v", "./<out>:/out:rw", spec["image"], "--"]
                    + [shlex.quote(c) for c in spec["command"]])


def cmd_launch(args):
    adapters = parse_adapters(args.adapter)
    spec = job_spec(args, adapters)
    files = stage_files(adapters, find_template(args.template),
                        parse_adapters(getattr(args, "merge_adapter", None), flag="--merge-adapter"))
    print(json.dumps({"job": spec, "staged_files": [dst for _, dst in files]}, indent=1))
    print("\nequivalent CLI:\n  " + cli_equivalent(spec))
    if args.dry_run:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; export it (it is only sent as an encrypted job secret)")
    from huggingface_hub import run_job, sync_job_volume
    with tempfile.TemporaryDirectory() as tmp:
        stage, out = Path(tmp) / "stage", Path(tmp) / "out"
        out.mkdir()
        for src, dst in files:
            (stage / dst).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, stage / dst)
        volumes = [sync_job_volume(str(stage), "/work"), sync_job_volume(str(out), "/out", read_only=False)]
    job = run_job(image=spec["image"], command=spec["command"], flavor=spec["flavor"], timeout=spec["timeout"],
                  scheduling_timeout=spec["scheduling_timeout"], env=spec["env"], secrets={"HF_TOKEN": token},
                  labels=spec["labels"], name=spec["name"], volumes=volumes)
    print("\njob %s\n%s\nlogs:  hf jobs logs %s -f\nthe report is printed at the end of the logs; /out of the job is the"
          " bucket volume %s" % (job.id, job.url, job.id, volumes[1].source))


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------
def cmd_select(args):
    sel = select_mmlu_pro(args.seed, args.per_category)
    print(json.dumps(sel, indent=1 if args.verbose else None))
    print("# %d questions in %d categories, seed %s" % (sum(map(len, sel.values())), len(sel), args.seed),
          file=sys.stderr)


def cmd_eval(args):
    base = args.base_name or served_base_name(args.serve_modal)
    names = list(args.adapter_name or [])
    labels = list(args.adapter_label or names)
    if len(labels) != len(names) or len(set(labels + [base])) != len(labels) + 1:
        raise SystemExit("--adapter-label wants one distinct label per --adapter-name, none equal to the base's name")
    models = [base] + labels
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    run_lm_eval(args, models, args.base_url, dict(zip(labels, names)))
    print(build_report(args.out_dir, models, base))


@contextlib.contextmanager
def serving(model, served_name, loras, args, out, revision=None):
    """vLLM serving `model` as `served_name` (plus loras) on args.port until the block ends; yields the /v1 URL."""
    cmd = ["vllm", "serve"] + vllm_serve_args(
        model, served_name, str(find_template(args.template)), args.port, revision=revision,
        loras=[{**m, "base_model_name": served_name} for m in loras], max_num_seqs=args.max_num_seqs)
    print("starting: " + " ".join(cmd[:4]) + " ...", flush=True)
    log = open(Path(out) / "vllm.log", "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        url = "http://127.0.0.1:%d" % args.port
        wait_healthy(url, proc)
        yield url + "/v1"
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


def merge_adapter_locally(name, src, work_dir, out):
    """Fold the adapter at `src` into the pinned base under work_dir; records its hashes in run_meta.json and
    merge-<name>.json. Returns the merged folder."""
    from huggingface_hub import snapshot_download
    import merge_adapter
    folder = fetch_adapter(src, Path(work_dir) / "downloads" / name)
    base_dir = snapshot_download(BASE_MODEL, revision=BASE_REVISION)  # the hub cache the base's own server filled
    dest = Path(work_dir) / "merged" / name
    t0 = time.time()
    summary = merge_adapter.merge(base_dir, folder, dest)
    print("%s: folded %d modules (scaling %s) into %s in %ds, digest %s" % (
        name, summary["n_folded"], summary["scaling"], BASE_REVISION[:8], time.time() - t0, summary["digest"]),
        flush=True)
    (Path(out) / ("merge-%s.json" % name)).write_text(json.dumps(summary, indent=1))
    meta_file = Path(out) / "run_meta.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    meta.setdefault("merged_adapters", {})[name] = {k: v for k, v in summary.items() if k != "tensors"} | {
        "base": BASE_MODEL, "base_revision": BASE_REVISION}
    meta_file.write_text(json.dumps(meta, indent=1))
    return dest


def cmd_run(args):
    base = served_base_name(args.serve_modal)
    adapters = parse_adapters(args.adapter)
    merged = parse_adapters(args.merged, flag="--merged")
    to_merge = parse_adapters(getattr(args, "merge_adapter", None), flag="--merge-adapter")
    clash = sorted(set(merged) & (set(adapters) | {base} | set(to_merge)) | set(to_merge) & (set(adapters) | {base}))
    if clash:
        raise SystemExit("--merged / --merge-adapter names %s are taken by the base, an adapter or each other" % clash)
    out, work = Path(args.out_dir), Path(args.work_dir)
    out.mkdir(parents=True, exist_ok=True)
    loras = prepare_adapters(adapters, work)
    models = [base] + [m["name"] for m in loras]
    with serving(BASE_MODEL, base, loras, args, out, revision=BASE_REVISION) as url:
        run_lm_eval(args, models, url)
    for name, src in merged.items():  # a merged model is a whole checkpoint: one vLLM server each, after the base's
        with serving(src, name, [], args, out) as url:
            run_lm_eval(args, [name], url)
    for name, src in to_merge.items():  # the adapter is folded into the pinned base on local disk, then served alone
        merged_dir = merge_adapter_locally(name, src, work, out)
        try:
            with serving(str(merged_dir), name, [], args, out) as url:
                run_lm_eval(args, [name], url)
        finally:
            shutil.rmtree(merged_dir, ignore_errors=True)
    print(build_report(out, models + list(merged) + list(to_merge), base))


def cmd_report(args):
    out = Path(args.dir)
    names = sorted(p.name for p in (out / "lm-eval").iterdir() if p.is_dir())
    base = args.base_name or served_base_name(args.serve_modal)
    models = [base] + [n for n in names if n != base]
    print(build_report(out, models, base))


def add_eval_args(p):
    p.add_argument("--out-dir", default="regression-out")
    p.add_argument("--seed", type=int, default=SEED, help="MMLU-Pro subset seed (default %(default)s)")
    p.add_argument("--per-category", type=int, default=PER_CATEGORY)
    p.add_argument("--concurrency", type=int, default=48, help="requests in flight (vLLM takes --max-num-seqs)")
    p.add_argument("--max-gen-toks", type=int, default=MAX_GEN_TOKS, help="per answer, thought included")
    p.add_argument("--temperature", type=float, default=SAMPLING["temperature"], help="0 is greedy (no top_p/top_k)")
    p.add_argument("--top-p", type=float, default=SAMPLING["top_p"])
    p.add_argument("--top-k", type=int, default=SAMPLING["top_k"])
    p.add_argument("--smoke", action="store_true", help="8 IFEval prompts and 1 MMLU-Pro question per category")
    p.add_argument("--ifeval-limit", type=int, help="only IFEval's first N prompts (lm-eval --limit, deterministic); "
                   "default all 541 (8 with --smoke)")
    p.add_argument("--extra-body", metavar="JSON", help="top-level fields merged into the adapters' requests, e.g. "
                   "'{\"lora\": [{\"id\": 0, \"scale\": 0.5}]}' (llama.cpp's per-request LoRA scale; none = 1.0); "
                   "recorded in the report")
    p.add_argument("--chat-template-kwargs", metavar="JSON", help="merged into every request as chat_template_kwargs, "
                   "e.g. '{\"enable_thinking\": false}'; recorded in the report")
    p.add_argument("--rerun", action="store_true", help="redo suites already recorded in timings.json")
    p.add_argument("--lm-eval-python", help="a python that already has lm_eval[api,ifeval]; default: its own venv")
    p.add_argument("--work-dir", default=str(Path(tempfile.gettempdir()) / "regression-work"),
                   help="local scratch: lm-eval's venv and downloaded adapters")
    p.add_argument("--serve-modal", default=str(SERVE_MODAL))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("select", help="print the fixed MMLU-Pro subset")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--per-category", type=int, default=PER_CATEGORY)
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=cmd_select)

    p = sub.add_parser("run", help="start vLLM here (base + adapters), evaluate every model, write the report")
    add_eval_args(p)
    p.add_argument("--adapter", action="append", metavar="NAME=PATH", help="repeatable; PATH is a PEFT checkpoint "
                   "folder or a Hub repo (org/repo)")
    p.add_argument("--template", help="the gemma4-reasoning-effort.jinja (default: found in the checkout)")
    p.add_argument("--merged", action="append", metavar="NAME=PATH", help="repeatable; a merged model (a full "
                   "checkpoint folder or a Hub repo), served alone by its own vLLM after the base's run")
    p.add_argument("--merge-adapter", action="append", metavar="NAME=PATH", help="repeatable; a PEFT adapter folder "
                   "folded into the pinned base on local disk (merge_adapter.py), then served alone like --merged")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-num-seqs", type=int, default=64)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("eval", help="evaluate models on a server that already runs (key in OPENAI_API_KEY)")
    add_eval_args(p)
    p.add_argument("--base-url", required=True, help="the server's /v1 URL")
    p.add_argument("--adapter-name", action="append", help="served name of an adapter; the base is always evaluated")
    p.add_argument("--adapter-label", action="append", help="name in the out-dir and the report for each "
                   "--adapter-name, in order (default: the served name); lets runs of one served model at different "
                   "request settings, e.g. a LoRA scale in --extra-body, sit side by side in one out-dir")
    p.add_argument("--base-name", help="served name of the base (default: BASE_NAME of serve_modal.py; llama.cpp's "
                   "router: gemma-4-26b-a4b-qat, with the fine-tune as gemma-4-26b-a4b-qat-ft)")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("report", help="rebuild the table from a finished out-dir")
    p.add_argument("dir")
    p.add_argument("--base-name", help="served name of the base (default: BASE_NAME of serve_modal.py)")
    p.add_argument("--serve-modal", default=str(SERVE_MODAL))
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("launch", help="submit the whole `run` as a Hugging Face Job on one H200")
    p.add_argument("--adapter", action="append", metavar="NAME=PATH", help="repeatable; a local checkpoint folder is "
                   "uploaded with the job, a Hub repo (org/repo) is downloaded by it")
    p.add_argument("--merged", action="append", metavar="NAME=REPO", help="repeatable; a merged model on the Hub "
                   "(org/repo; private works with HF_TOKEN), evaluated after the base by its own vLLM")
    p.add_argument("--merge-adapter", action="append", metavar="NAME=PATH", help="repeatable; a local PEFT adapter "
                   "folder: only the adapter is uploaded, the job folds it into the pinned base on its disk "
                   "(nothing of 52 GB goes to the Hub) and evaluates the merged model after the base")
    p.add_argument("--seed", type=int, default=SEED, help="MMLU-Pro subset seed (default %(default)s)")
    p.add_argument("--image", default=JOB_IMAGE)
    p.add_argument("--flavor", default=JOB_FLAVOR)
    p.add_argument("--timeout", default=JOB_TIMEOUT, help="the job's limit, e.g. 3h (default %(default)s)")
    p.add_argument("--name", default="halo-regression-check")
    p.add_argument("--concurrency", type=int, default=48)
    p.add_argument("--max-gen-toks", type=int, default=MAX_GEN_TOKS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--template")
    p.add_argument("--serve-modal", default=str(SERVE_MODAL))
    p.add_argument("--dry-run", action="store_true", help="print the job and stop; nothing is uploaded or billed")
    p.set_defaults(fn=cmd_launch)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
