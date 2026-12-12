#!/usr/bin/env python3
"""Score a model on the home-lab ladder with one command: serve it on vLLM, run every commission, print the work score.

    # the base model, then the trained adapter on it (each run scores seeds 7, 8 and 9)
    # (--revision defaults to the pinned base snapshot when --model is the base model; a Hub adapter is pinned with
    # --adapter-revision <commit sha>, which a local adapter folder does not take)
    python3 experiments/ladder-training/eval_ladder.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
        --revision f1e06dc520982d9b9edd76859fdb7ab209449949
    python3 experiments/ladder-training/eval_ladder.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
        --revision f1e06dc520982d9b9edd76859fdb7ab209449949 --adapter <hf repo> --adapter-revision <commit sha>
    python3 experiments/ladder-training/eval_ladder.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
        --adapter <local folder of the adapter>
    # a merged checkpoint, or a server already running
    python3 experiments/ladder-training/eval_ladder.py --model <hf repo or local folder>
    python3 experiments/ladder-training/eval_ladder.py --base-url http://localhost:8000/v1 --served-name <name>

Run it from the repository root on a GPU host with Docker (Halo's own requirement). It needs only Python 3.9+'s
standard library on the host:
- the server: Halo's public vLLM image (ladder_serving.VLLM_IMAGE) with the flags of ladder_serving.py (always with
  --enable-lora, adapter or not, as serve_modal.py served the base numbers we compare with); `--server local` uses
  the `vllm` on PATH instead (inside that image: bound to 127.0.0.1, VLLM_ENFORCE_STRICT_TOOL_CALLING=0, a warning
  if its version is not 0.32.0); --base-url skips it and scores a server already running;
- the sandbox each episode's workspace runs in: a prebuilt image pinned by digest (--sandbox-image
  <name>@sha256:<digest>, pulled once; SANDBOX_IMAGE_PINNED is the default once it is published), else the image
  `ladder-sandbox:1`, built here from experiments/homelab-ladder/sandbox/Dockerfile when missing; without Docker, a
  temporary directory per episode (--sandbox local, experiments/homelab-ladder/local_sandbox.py), which is not
  isolation;
- the commissions: --suite eval|dev|fresh reads the plain files when the checkout has them, and otherwise downloads
  that suite's encoded archive from the public Hub dataset pinned in fixtures.lock.json (no token), checks its
  SHA-256 and decodes it into a temporary folder (fixtures.py); --fixtures hub forces the download;
- no token of ours: models download from the Hub with the caller's own HF_TOKEN when a repo is gated.

It writes <out>/results.jsonl, episodes/, report.txt (run.py's report with intervals) and summary.json, and prints the
headline: the work score per level (the share of the items an idle run fails that the episode passed, 0 after a
critical failure), its mean over every episode, and the item pass rate per family.
"""
import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LADDER = HERE.parent / "task-ladder"
HOMELAB = HERE.parent / "homelab-ladder"
sys.path.insert(0, str(HOMELAB))

import dashboard  # noqa: E402
import fixtures  # noqa: E402
from eval_parallel import SUITES, dev_suite  # noqa: E402
from ladder_serving import BASE_MODEL, BASE_REVISION, TEMPLATE, VLLM_IMAGE, add_shared_value_lora, vllm_serve_args  # noqa: E402

SANDBOX_IMAGE = "ladder-sandbox:1"  # built from the Dockerfile when no pinned image is given
SANDBOX_IMAGE_PINNED = "ghcr.io/pedvalme/ladder-sandbox@sha256:d5eb15912dc12aca8421f35410aa46700c50876a8ad699c27a232fb145c1f5fc"
SERVED_BASE = "gemma-4-26b-a4b-bf16"
SERVED_ADAPTER = "ladder-adapter"
CONTAINER_PORT = 8000
STARTUP_LIMIT_S = 45 * 60  # a cold host downloads ~52 GB of weights before vLLM answers


def log(msg):
    print("[eval_ladder %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def docker_ok():
    return shutil.which("docker") is not None and subprocess.run(
        ["docker", "info"], capture_output=True).returncode == 0


def in_container():
    return Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()


def resolve_sandbox_image(image):
    """Pull a pinned image when it is missing and hand it to homelab.py through LADDER_SANDBOX_IMAGE."""
    if "@sha256:" not in image:
        raise SystemExit("--sandbox-image must be pinned by digest (<name>@sha256:<digest>), got %r" % image)
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        log("pulling %s" % image)
        subprocess.run(["docker", "pull", "-q", image], check=True)
    os.environ["LADDER_SANDBOX_IMAGE"] = image
    return image


def resolve_sandbox(choice, image=None):
    """docker when the daemon answers; local only when asked, or inside a disposable container."""
    if choice in ("auto", "docker") and docker_ok():
        if image:
            resolve_sandbox_image(image)
        elif subprocess.run(["docker", "image", "inspect", SANDBOX_IMAGE], capture_output=True).returncode:
            log("building %s from %s" % (SANDBOX_IMAGE, HOMELAB / "sandbox"))
            subprocess.run(["docker", "build", "-q", "-t", SANDBOX_IMAGE, str(HOMELAB / "sandbox")], check=True)
        return "docker"
    if choice == "docker":
        raise SystemExit("--sandbox docker: the Docker daemon does not answer")
    if choice == "auto" and not in_container():
        raise SystemExit("Docker does not answer and this is not a disposable container: the local sandbox would run "
                         "the model's shell commands on this machine as you. Start Docker, or pass --sandbox local "
                         "to accept that.")
    from local_sandbox import check_tools  # noqa: PLC0415 (only for the local sandbox)
    check_tools()
    log("WARNING: local sandbox. No isolation from this host: the model's shell commands run as you; different uid "
        "and profile than the image; no CPU/memory/disk caps; file contents are not path-mapped (only command text "
        "and output are); numbers may differ from Docker. Docker is the recommended path.")
    return "local"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fetch_adapter(adapter, work, server, revision=None):
    """A local folder as it is; otherwise a Hub repo at `revision`, downloaded into `work` (inside vLLM's image
    under docker)."""
    if Path(adapter).is_dir():
        if revision:
            log("--adapter-revision ignored: %s is a local folder" % adapter)
        return Path(adapter).resolve()
    dest = work / "adapter-download"
    dest.mkdir(parents=True, exist_ok=True)
    code = ("from huggingface_hub import snapshot_download; snapshot_download(%r, revision=%r, local_dir=%r, "
            "allow_patterns=['adapter_config.json', 'adapter_model.safetensors'])")
    if server == "docker":
        subprocess.run(["docker", "run", "--rm", "-e", "HF_TOKEN", "-v", "%s:/out" % dest, "--entrypoint", "python3",
                        VLLM_IMAGE, "-c", code % (adapter, revision, "/out")], check=True)
    else:
        subprocess.run([sys.executable, "-c", code % (adapter, revision, str(dest))], check=True)
    return dest


def local_vllm_env():
    """Environment for a local `vllm`; warns when it is not the version the ladder was measured on."""
    ver = subprocess.run(["vllm", "--version"], capture_output=True, text=True)
    found = (ver.stdout.strip().splitlines() or ["?"])[-1] if ver.returncode == 0 else "unknown"
    want = VLLM_IMAGE.rsplit("vllm-", 1)[-1]
    if found != want:
        log("WARNING: local vllm is %s, the ladder was measured on %s (%s): numbers may differ" % (found, want, VLLM_IMAGE))
    return dict(os.environ, VLLM_ENFORCE_STRICT_TOOL_CALLING="0")


def start_server(o, work):
    """Start vLLM on this host; returns (base url, model name to request, stop function)."""
    server = "docker" if o.server == "auto" else o.server
    if server == "docker" and not docker_ok():
        raise SystemExit("Docker does not answer: start it, or run inside %s with --server local, or pass --base-url"
                         % VLLM_IMAGE)
    if server == "local" and not shutil.which("vllm"):
        raise SystemExit("--server local: no `vllm` on PATH")
    port = o.port or free_port()
    model_path = Path(o.model)
    local_model = model_path.is_dir()
    revision = None if local_model else o.revision  # a local folder has no Hub revision
    loras, name = [], SERVED_BASE
    adapter_dir = None
    if o.adapter:
        src = fetch_adapter(o.adapter, work, server, o.adapter_revision)
        adapter_dir = work / "served-adapter"
        log("adapter %s: v_proj LoRA copied from k_proj on %d k_eq_v layers"
            % (o.adapter, add_shared_value_lora(src, adapter_dir)))
        name = SERVED_ADAPTER
    if server == "docker":
        hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
        hf_home.mkdir(parents=True, exist_ok=True)
        mounts = ["-v", "%s:/hf" % hf_home, "-v", "%s:/ladder/template.jinja:ro" % (REPO / TEMPLATE)]
        model = o.model
        if local_model:
            mounts += ["-v", "%s:/ladder/model:ro" % model_path.resolve()]
            model = "/ladder/model"
        if adapter_dir:
            mounts += ["-v", "%s:/ladder/adapter:ro" % adapter_dir]
            loras = [{"name": SERVED_ADAPTER, "path": "/ladder/adapter", "base_model_name": SERVED_BASE}]
        container = "ladder-vllm-%s" % uuid.uuid4().hex[:8]
        cmd = ["docker", "run", "-d", "--rm", "--name", container, "--gpus", o.gpus, "--ipc=host",
               "-p", "127.0.0.1:%d:%d" % (port, CONTAINER_PORT), "-e", "HF_HOME=/hf", "-e", "HF_TOKEN", *mounts,
               "--entrypoint", "vllm", VLLM_IMAGE, "serve",
               *vllm_serve_args(model, SERVED_BASE, "/ladder/template.jinja", CONTAINER_PORT, revision=revision,
                                loras=loras, enable_lora=True, gpu_memory_utilization=o.gpu_memory_utilization,
                                tensor_parallel_size=o.tensor_parallel_size)]
        log("starting vLLM in %s (%s) on port %d" % (VLLM_IMAGE, container, port))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

        def alive():
            return subprocess.run(["docker", "inspect", container], capture_output=True).returncode == 0

        def logs():
            res = subprocess.run(["docker", "logs", "--tail", "60", container], capture_output=True, text=True)
            return res.stdout + res.stderr

        def stop():
            subprocess.run(["docker", "logs", container], stdout=(work / "vllm.log").open("w"),
                           stderr=subprocess.STDOUT)
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
    else:
        if adapter_dir:
            loras = [{"name": SERVED_ADAPTER, "path": str(adapter_dir), "base_model_name": SERVED_BASE}]
        vlog = (work / "vllm.log").open("w")
        proc = subprocess.Popen(["vllm", "serve", *vllm_serve_args(
            str(model_path.resolve()) if local_model else o.model, SERVED_BASE, str(REPO / TEMPLATE), port,
            revision=revision, loras=loras, enable_lora=True, gpu_memory_utilization=o.gpu_memory_utilization,
            tensor_parallel_size=o.tensor_parallel_size, host="127.0.0.1")], env=local_vllm_env(), stdout=vlog,
            stderr=subprocess.STDOUT)
        log("starting vLLM on port %d (log: %s)" % (port, work / "vllm.log"))

        def alive():
            return proc.poll() is None

        def logs():
            return (work / "vllm.log").read_text(errors="replace")[-4000:]

        def stop():
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    url = "http://127.0.0.1:%d" % port
    t0 = time.time()
    try:
        while time.time() - t0 < STARTUP_LIMIT_S:
            if not alive():
                raise SystemExit("vLLM exited while starting:\n" + logs())
            try:
                with urllib.request.urlopen(url + "/health", timeout=10) as r:
                    if r.status == 200:
                        log("vLLM ready after %ds" % (time.time() - t0))
                        return url + "/v1", name, stop
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(10)
        raise SystemExit("vLLM did not answer /health after %ds:\n%s" % (STARTUP_LIMIT_S, logs()))
    except BaseException:
        stop()
        raise


def served_name(base_url, key_file):
    """The first model a running server lists, for --base-url without --served-name."""
    req = urllib.request.Request(base_url.rstrip("/") + "/models")
    if key_file and Path(key_file).expanduser().exists():
        req.add_header("Authorization", "Bearer " + Path(key_file).expanduser().read_text().strip())
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["data"][0]["id"]


def resolve_suite(name, source, stack):
    """(folder of L<level>/*.json, label) for --suite: a named suite from the checkout's plain files when present,
    else downloaded and verified from the Hub into a temporary folder that `stack` removes; any other value is a
    folder."""
    if name not in fixtures.SUITE_NAMES:
        return Path(name).resolve(), str(Path(name).resolve())
    local = fixtures.LOCAL[name]
    if source == "auto" and fixtures.has_commissions(local):
        return (dev_suite() if name == "dev" else Path(SUITES.get(name, local)).resolve()), name
    lock = fixtures.load_lock()
    dest = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ladder-%s-" % name)))
    log("fetching suite %s from %s at %s" % (name, lock.get("repo"), lock.get("revision")))
    fixtures.fetch(name, dest, lock)
    return dest, "%s@%s:%s" % (lock["repo"], lock["revision"], lock["suites"][name]["file"])


def check_shards(out, n):
    """A resumed --out must use the --shards it started with: commissions are assigned to shards by it."""
    marker = out / "shards.json"
    if marker.exists() and json.loads(marker.read_text()).get("shards") != n:
        raise SystemExit("%s was started with --shards %s: resume with that value, or use a new --out"
                         % (out, json.loads(marker.read_text()).get("shards")))
    marker.write_text(json.dumps({"shards": n}))


def run_shards(o, suite, base_url, model, sandbox, out):
    """One run.py process per shard on a disjoint set of commissions; merged into `out` as a single run."""
    ids = sorted(json.loads(f.read_text())["id"] for f in suite.glob("L*/*.json"))
    env = dict(os.environ, LADDER_SUITE=str(suite), LADDER_SANDBOX=sandbox)
    shards = out / "shards"
    procs = []
    for n in range(o.shards):
        part = [i for i in ids if int(hashlib.sha1(i.encode()).hexdigest(), 16) % o.shards == n]
        if part:
            (shards / str(n)).mkdir(parents=True, exist_ok=True)
            procs.append(subprocess.Popen(
                [sys.executable, "-u", "run.py", "run", "--model", model, "--reps", str(o.seeds), "--seed",
                 str(o.seed), "--out", str(shards / str(n)), "--ids", ",".join(part), "--base-url", base_url,
                 "--key-file", o.key_file or ""], cwd=LADDER, env=env,
                stdout=(shards / ("%d.log" % n)).open("a"), stderr=subprocess.STDOUT))
    log("%d commissions x %d seeds in %d shards (logs: %s)" % (len(ids), o.seeds, len(procs), shards))
    try:
        codes = [p.wait() for p in procs]
    except BaseException:  # Ctrl-C: do not leave the shards running against a server that is about to stop
        for p in procs:
            p.send_signal(signal.SIGINT)  # run.py closes its sandbox on KeyboardInterrupt
        time.sleep(5)
        for p in procs:
            if p.poll() is None:
                p.kill()
        raise
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in sorted(p for p in shards.iterdir() if p.is_dir()):
        if (shard / "results.jsonl").exists():
            rows += (shard / "results.jsonl").read_text().splitlines()
        for ep in (shard / "episodes").glob("*.json"):
            shutil.copy2(ep, out / "episodes" / ep.name)
    (out / "results.jsonl").write_text("".join(r + "\n" for r in rows))
    report = subprocess.run([sys.executable, "run.py", "report", str(out)], cwd=LADDER, env=env, capture_output=True,
                            text=True).stdout
    (out / "report.txt").write_text(report)
    return codes, len(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", help="Hub id or local folder of the base or merged model (not with --base-url)")
    p.add_argument("--revision", help="Hub revision of --model (default: the pinned base snapshot when --model is the base "
                                       "model; ignored for a local folder)")
    p.add_argument("--adapter-revision", help="Hub commit of --adapter, to pin it (not for a local folder)")
    p.add_argument("--adapter", help="Hub id or local folder of a PEFT adapter on --model")
    p.add_argument("--base-url", help="score a server already running (OpenAI-compatible /v1) instead of starting one")
    p.add_argument("--served-name", help="with --base-url: the model name to request (default: the first it lists)")
    p.add_argument("--key-file", help="with --base-url: a file with the server's bearer key")
    p.add_argument("--suite", default="eval", help="eval (the 60 commissions), dev, fresh, or a folder laid out as "
                                                    "L<level>/*.json")
    p.add_argument("--fixtures", choices=["auto", "hub"], default="auto",
                   help="auto: a named suite's plain files when the checkout has them, else the pinned Hub archive; "
                        "hub: always the pinned Hub archive")
    p.add_argument("--seeds", type=int, default=3, help="episodes per commission, seeds --seed, --seed+1, ...")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--shards", type=int, default=6, help="episodes in flight at once against the server "
                                                       "(our measured runs used 6; a resume needs the same value)")
    p.add_argument("--out", type=Path, help="results folder (default: experiments/ladder-training/runs/eval-<time>)")
    p.add_argument("--server", choices=["auto", "docker", "local"], default="auto",
                   help="vLLM in its Docker image (auto = docker), or the `vllm` on PATH, "
                        "only when asked; run it inside the image")
    p.add_argument("--sandbox", choices=["auto", "docker", "local"], default="auto",
                   help="docker (default, recommended): the ladder-sandbox image. local: a temporary directory per "
                        "episode with NO isolation from this host, another uid and profile, no resource caps, file "
                        "contents not path-mapped, numbers that may differ from Docker; for a disposable container only")
    p.add_argument("--sandbox-image", default=SANDBOX_IMAGE_PINNED,
                   help="a prebuilt sandbox image pinned by digest (<name>@sha256:<digest>), pulled if missing, "
                        "instead of building ladder-sandbox:1 here")
    p.add_argument("--port", type=int)
    p.add_argument("--gpus", default="all", help="docker --gpus value for the server")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    o = p.parse_args()
    if bool(o.model) == bool(o.base_url):
        p.error("give --model (start a server) or --base-url (use a running one)")
    if o.base_url and o.adapter:
        p.error("--adapter starts a server; with --base-url name the served adapter with --served-name")
    if o.model == BASE_MODEL and not o.revision:
        o.revision = BASE_REVISION
    if o.adapter_revision and not o.adapter:
        p.error("--adapter-revision needs --adapter")
    t0 = time.time()
    out = (o.out or HERE / "runs" / ("eval-" + time.strftime("%Y%m%d-%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stack = contextlib.ExitStack()
    suite, suite_label = resolve_suite(o.suite, o.fixtures, stack)
    if not any(suite.glob("L*/*.json")):
        raise SystemExit("no commissions in %s (L<level>/*.json)" % suite)
    check_shards(out, o.shards)
    sandbox = resolve_sandbox(o.sandbox, o.sandbox_image)
    stop = None
    try:
        if o.base_url:
            base_url, model = o.base_url, o.served_name or served_name(o.base_url, o.key_file)
        else:
            base_url, model, stop = start_server(o, out)
        log("scoring %s at %s" % (model, base_url))
        codes, n_ids = run_shards(o, suite, base_url, model, sandbox, out)
    finally:
        if stop:
            stop()
        stack.close()
    summary = dashboard.summarize(out, None)
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    last = {(r["id"], r["seed"]): r for r in rows}  # a later row (a resume) replaces an earlier error
    errors = sum(1 for r in last.values() if r.get("error"))
    meta = {"model": o.model, "revision": o.revision, "adapter": o.adapter, "adapter_revision": o.adapter_revision, "base_url": o.base_url,
            "served_name": model, "suite": suite_label, "seeds": list(range(o.seed, o.seed + o.seeds)),
            "commissions": n_ids, "episodes_expected": n_ids * o.seeds, "episodes_graded": summary["episodes"],
            "episodes_with_error": errors, "sandbox": sandbox,
            "sandbox_image": os.environ.get("LADDER_SANDBOX_IMAGE", SANDBOX_IMAGE) if sandbox == "docker" else None, "shard_exit_codes": codes,
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "summary.json").write_text(json.dumps({**meta, **summary}, indent=1, default=str))
    label = o.adapter or o.model or model
    print()
    dashboard.print_tables([(label, summary)])
    print("\nwork score (mean over %d graded episodes of %d): %.1f%%   results: %s"
          % (summary["episodes"], n_ids * o.seeds, 100 * summary["mean_work"], out))
    if summary["episodes"] < n_ids * o.seeds:
        print("WARNING: %d episodes missing or with a server error; rerun with the same --out to finish them"
              % (n_ids * o.seeds - summary["episodes"]))
        sys.exit(1)


if __name__ == "__main__":
    main()
