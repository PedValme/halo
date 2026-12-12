"""OpenAI-compatible vLLM server on Modal for the ladder eval: Gemma 4 26B-A4B in bf16 plus the ladder LoRA adapters.

    uv run --no-project --with modal==1.7.0 python experiments/ladder-training/serve_modal.py key   # once: key + secret
    modal deploy experiments/ladder-training/serve_modal.py                # the server; prints its URL
    uv run ... serve_modal.py warm            # wake it and wait until /health answers (a cold server answers 503)
    uv run ... serve_modal.py render [request.json]   # the prompt the server renders for one request
    modal app stop halo-gemma4-ladder-serve   # stop it (it also scales to zero after SCALEDOWN_MIN idle minutes)

Then, from experiments/task-ladder:

    python3 run.py run --model gemma-4-26b-a4b-bf16 --base-url <url>/v1 --key-file ~/.config/modal-ladder/key ...
    python3 run.py run --model r1-300 ...                                  # an adapter, by its name

What it serves: the base checkpoint the adapters were trained on (bf16, from the `halo-runs` volume's HF cache that
train_modal.py fills) as `gemma-4-26b-a4b-bf16`, and each adapter `<run>/checkpoint-<step>` under
checkpoints/gemma4-26b-a4b-ladder-lora/ as `<run>-<step>`. LADDER_ADAPTERS picks them at deploy time: a comma list of
names (default `r1-300,r1-200,r1-100`) or `all` for every checkpoint on the volume.

How it matches training and the local llama.cpp baseline:
- the chat template is Halo's gemma4-reasoning-effort.jinja, the file training rendered rows with; thinking is on
  unless a request sends `chat_template_kwargs.enable_thinking: false`, and no `reasoning_effort` line is written
  unless a request sends one (training rows had none);
- tool calls are parsed by vLLM's `gemma4` tool parser into OpenAI `tool_calls`, and the thought channel by the
  `gemma4` reasoning parser into the message's reasoning field;
- sampling defaults are llama.cpp's for this GGUF (top_k 64 from generation_config.json, min_p 0.05, the server's
  default), so a request with temperature and top_p only samples from the same filtered distribution.

Auth: vLLM checks `Authorization: Bearer <key>` on /v1 (VLLM_API_KEY from the Modal secret `ladder-vllm-key`, never
on the command line, which vLLM logs). The key lives only in ~/.config/modal-ladder/key (0600) and in that secret.
/health is open, so `warm` needs no key.

Cost guard: one H200 at most, scaled to zero after SCALEDOWN_MIN idle minutes.
"""
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

# the flags and the v_proj fix, shared with eval_ladder.py
from ladder_serving import BASE_MODEL as MODEL
from ladder_serving import BASE_REVISION as REVISION
from ladder_serving import TEMPLATE, VLLM_IMAGE, add_shared_value_lora, vllm_serve_args

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")
BASE_NAME = "gemma-4-26b-a4b-bf16"
ADAPTER_ROOT = "/mnt/halo/checkpoints/gemma4-26b-a4b-ladder-lora"
ADAPTERS = os.environ.get("LADDER_ADAPTERS", "r1-300,r1-200,r1-100")
# 26B params in bf16 are ~52 GB of weights; at 32k context and ~10 concurrent episodes the KV cache and the LoRA slots
# need tens of GB more, which an 80 GB part leaves too thin, so one H200 (141 GB)
GPU = "H200"
SCALEDOWN_MIN = 10
KEY_FILE = Path("~/.config/modal-ladder/key").expanduser()
SECRET = "ladder-vllm-key"  # fabrica:permitido: nombre del secreto de Modal, no su valor
PORT = 8000

app = modal.App(os.environ.get("LADDER_APP", "halo-gemma4-ladder-serve"))  # a second app serves other adapters side by side
# The image's Python (vLLM's, /usr/bin/python3) has no pip for Modal's runtime, so Modal runs on an added 3.12 that
# carries only the modal package; `vllm` keeps its own interpreter through its shebang.
image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .pip_install("modal==1.7.0")
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})
    .add_local_file(REPO_ROOT / TEMPLATE, "/checkout/" + TEMPLATE)
    .add_local_python_source("ladder_serving")
)
volume = modal.Volume.from_name("halo-runs", version=2)


def adapter_modules(names):
    """`<run>-<step>` -> checkpoints/.../<run>/checkpoint-<step>; `all` lists every adapter on the volume."""
    root = Path(ADAPTER_ROOT)
    if names.strip() == "all":
        found = sorted(p.parent for p in root.glob("*/checkpoint-*/adapter_config.json"))
        pairs = [("%s-%s" % (p.parent.name, p.name.removeprefix("checkpoint-")), p) for p in found]
    else:
        pairs = []
        for name in filter(None, (n.strip() for n in names.split(","))):
            run, _, step = name.rpartition("-")
            pairs.append((name, root / run / ("checkpoint-" + step)))
    missing = [str(p) for _, p in pairs if not (p / "adapter_config.json").exists()]
    if missing:
        raise FileNotFoundError("adapters not on the volume: %s" % ", ".join(missing))
    return [{"name": n, "path": str(p), "base_model_name": BASE_NAME} for n, p in pairs]


@app.server(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name(SECRET)],
            env={"LADDER_ADAPTERS": ADAPTERS}, port=PORT, unauthenticated=True, max_containers=1,
            scaledown_window=SCALEDOWN_MIN * 60, startup_timeout=30 * 60, exit_grace_period=60)
class Server:
    @modal.enter()
    def start(self):
        loras = adapter_modules(os.environ["LADDER_ADAPTERS"])
        for m in loras:
            served = "/tmp/adapters/" + m["name"]
            print("%s: v_proj LoRA copied from k_proj on %d k_eq_v layers" % (
                m["name"], add_shared_value_lora(m["path"], served)))
            m["path"] = served
        cmd = ["vllm", "serve", *vllm_serve_args(MODEL, BASE_NAME, "/checkout/" + TEMPLATE, PORT, revision=REVISION,
                                                 loras=loras)]
        print("serving %s as %s with adapters %s" % (MODEL, BASE_NAME, ", ".join(m["name"] for m in loras)))
        self.proc = subprocess.Popen(cmd)  # VLLM_API_KEY comes from the secret's environment, not the command line

    @modal.exit()
    def stop(self):
        self.proc.terminate()
        self.proc.wait(30)


def ensure_key():
    """Create the key file (0600) and the Modal secret once; never print the key."""
    if KEY_FILE.exists():
        print("key file exists: %s (the secret %s is left as it is)" % (KEY_FILE, SECRET))
        return
    KEY_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    try:
        modal.Secret.objects.delete(SECRET)
    except modal.exception.NotFoundError:
        pass
    modal.Secret.objects.create(SECRET, {"VLLM_API_KEY": key})
    print("wrote %s (0600) and the Modal secret %s" % (KEY_FILE, SECRET))


def _get(url, timeout=30, body=None, key=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 method="POST" if body is not None else "GET")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode()


def warm(url, limit_s=30 * 60):
    """Poll /health until the server answers 200; a cold Modal Server answers 503 while it starts."""
    t0 = time.time()
    while time.time() - t0 < limit_s:
        try:
            if _get(url + "/health", timeout=60)[0] == 200:
                print("ready after %ds: %s/v1" % (time.time() - t0, url))
                return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(10)
    print("not ready after %ds" % limit_s)
    return False


def render(url, request_file=None):
    """Print the prompt the server renders for one request (messages + tools), through /tokenize and /detokenize."""
    key = KEY_FILE.read_text().strip()
    body = json.loads(Path(request_file).read_text()) if request_file else {
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "List /tmp."}],
        "tools": [{"type": "function", "function": {"name": "sh", "description": "Run a shell command.",
                                                    "parameters": {"type": "object", "required": ["cmd"],
                                                                   "properties": {"cmd": {"type": "string"}}}}}]}
    tok = {"model": BASE_NAME, "messages": body["messages"], "tools": body.get("tools"),
           "add_generation_prompt": True}
    ids = json.loads(_get(url + "/tokenize", body=tok, key=key)[1])["tokens"]
    text = json.loads(_get(url + "/detokenize", body={"model": BASE_NAME, "tokens": ids}, key=key)[1])["prompt"]
    print(json.dumps({"tokens": len(ids), "prompt": text}, ensure_ascii=False))


def main(argv):
    """key (key file + secret), url, warm (wait until it serves), render [request.json] (the prompt for one request).

    A plain script, not `modal run`: that would resolve the server's secret before `key` could create it."""
    action = argv[0] if argv else "warm"
    if action == "key":
        ensure_key()
        return
    url = modal.Server.from_name(app.name, "Server").get_url().rstrip("/")
    if action == "url":
        print(url + "/v1")
    elif action == "warm":
        raise SystemExit(0 if warm(url) else 1)
    elif action == "render":
        render(url, argv[1] if len(argv) > 1 else None)
    else:
        raise SystemExit("unknown action %r" % action)


if __name__ == "__main__":
    main(sys.argv[1:])
