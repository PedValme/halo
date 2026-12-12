"""LoRA SFT of Gemma 4 26B-A4B on home-lab ladder rows, on Modal, with this checkout's Halo (not the image's 1.3.0).

    modal run experiments/ladder-training/train_modal.py --rows <rows.jsonl> --stage prepare   # CPU: model, check
    modal run experiments/ladder-training/train_modal.py --rows <rows.jsonl> --stage train --max-steps 30
    modal volume get halo-runs <adapter path printed by train> <local dir>

`prepare` downloads the base model into the `halo-runs` volume's HF cache (CPU only, so the GPU job does not pay for
the download) and runs `to_sft.py check` on the rows in the Halo image. `train` uploads the rows, runs
`scripts/training/sft.py` under torchrun on 8 GPUs with gemma4-26b-a4b-ladder-lora-ep8.yaml, samples GPU memory, and
leaves the PEFT adapter in checkpoint-<step>/ on the volume. The base model is public (Apache-2.0): no HF token.

Cost guard: `train` times out after TRAIN_TIMEOUT_MIN minutes, one container, no retries.
"""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")
RUN = "2026-12-07-homelab-deepseek-v4.1-flash"
MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
CONFIG = "experiments/ladder-training/gemma4-26b-a4b-ladder-lora-ep8.yaml"
ROWS = Path("/mnt/halo/ladder-training/rows")  # a save_to_disk dataset: train, and test when held-out rows are given
OUT = "/mnt/halo/checkpoints/gemma4-26b-a4b-ladder-lora"
LOGS = Path("/mnt/halo/ladder-training/logs")
GPU = "H200:8"  # 26B-A4B at 32k: the 262k-vocabulary logits of a full packed row do not leave room on 80 GB parts
TRAIN_TIMEOUT_MIN = 120  # a full run of ~300 steps at 32k takes ~40 min plus load and saves

app = modal.App("halo-gemma4-ladder-lora")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/checkout",
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo",
    })
    .add_local_dir(REPO_ROOT, "/checkout", ignore=[".git", "experiments", "notes", "**/__pycache__"])
    .add_local_dir(REPO_ROOT / "experiments/ladder-training", "/checkout/experiments/ladder-training",
                   ignore=["out", "runs", "commissions", "**/__pycache__"])  # live logs and data change during upload
    .add_local_dir(REPO_ROOT / "experiments/homelab-ladder", "/checkout/experiments/homelab-ladder",
                   ignore=["**/__pycache__"])
    .add_local_dir(REPO_ROOT / "experiments/task-ladder", "/checkout/experiments/task-ladder",
                   ignore=["results", "**/__pycache__"])
    .add_local_dir(REPO_ROOT / "experiments/task-ladder/results" / RUN,
                   "/checkout/experiments/task-ladder/results/" + RUN, ignore=["episodes"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(cmd, log_path, env=None):
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, cwd="/checkout", stdout=log, stderr=subprocess.STDOUT, text=True,
                              env={**os.environ, **(env or {})})
    return proc.returncode, round(time.time() - t0)


def _tail(path, n=40):
    return Path(path).read_text(errors="replace").splitlines()[-n:]


@app.function(image=image, cpu=8, memory=32768, volumes={"/mnt/halo": volume}, timeout=60 * 60, retries=0)
def prepare(rows: str, compare: bool = True) -> dict:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 (only in the image)

    LOGS.mkdir(parents=True, exist_ok=True)
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    path = snapshot_download(MODEL)
    download_s = round(time.time() - t0)
    volume.commit()
    data = Path("/mnt/halo/tmp/check-rows.jsonl")
    data.write_text(rows)
    cmd = ["python", "experiments/ladder-training/to_sft.py", "check", "--data", str(data), "--model", path]
    rc, seconds = _run(cmd + (["--compare"] if compare else []), LOGS / "check.log", {"HF_HUB_OFFLINE": "1"})
    volume.commit()
    return {"model_path": path, "download_s": download_s, "check_rc": rc, "check_s": seconds,
            "check_log": str(LOGS / "check.log"), "check_tail": _tail(LOGS / "check.log", 12)}


def _sample_gpus(samples, stop):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        samples.append([[int(x) for x in line.split(",")] for line in out.strip().splitlines()])
        stop.wait(5)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, timeout=TRAIN_TIMEOUT_MIN * 60,
              max_containers=1, retries=0)
def train(rows: str, max_steps: int, overrides: list[str], run: str = "smoke", test_rows: str = "") -> dict:
    LOGS.mkdir(parents=True, exist_ok=True)
    for sub in ("tmp", "hf/datasets"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    # Halo reads a local directory only as a `save_to_disk` dataset: the rows become its train split and the
    # held-out rows (the development set's teacher trajectories), when given, its test split, so eval loss measures
    # rows from commissions training never saw
    raw = Path("/tmp/rows")
    raw.mkdir(exist_ok=True)
    (raw / "train.jsonl").write_text(rows)
    files = {"train": str(raw / "train.jsonl")}
    if test_rows:
        (raw / "test.jsonl").write_text(test_rows)
        files["test"] = str(raw / "test.jsonl")
    shutil.rmtree(ROWS, ignore_errors=True)
    subprocess.run(["python", "-c", "import json, sys; from datasets import load_dataset; "
                    "load_dataset('json', data_files=json.loads(sys.argv[1])).save_to_disk(sys.argv[2])",
                    json.dumps(files), str(ROWS)], check=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    samples, stop = [], threading.Event()
    sampler = threading.Thread(target=_sample_gpus, args=(samples, stop), daemon=True)
    sampler.start()
    cmd = ["torchrun", "--nproc_per_node=8", "scripts/training/sft.py", CONFIG, "--max_steps=%d" % max_steps, "--output_dir=%s/%s" % (OUT, run),
           *([] if any(o.startswith("--save_steps=") for o in overrides) else ["--save_steps=%d" % max_steps]),
           *overrides]  # Halo refuses a key given twice, so an override's --save_steps replaces the default
    log_path = LOGS / ("train-%s.log" % run)  # one log per run, so a later run never overwrites an earlier curve
    rc, seconds = _run(cmd, log_path, {"HF_HUB_OFFLINE": "1"})
    stop.set()
    sampler.join()
    log = log_path.read_text(errors="replace")
    steps = [json.loads(m.replace("'", '"')) for m in re.findall(r"\{'loss': [^}]*\}", log)]
    final = re.findall(r"\{'train_runtime'[^}]*\}", log)
    adapter = "%s/%s/checkpoint-%d" % (OUT, run, max_steps)  # each run its own folder: Halo refuses a non-empty one
    files = sorted(p.name for p in Path(adapter).glob("*")) if Path(adapter).is_dir() else []
    summary = {
        "rc": rc, "seconds": seconds, "gpu": gpu, "command": " ".join(cmd),
        "losses": [s.get("loss") for s in steps], "steps_logged": steps[-3:],
        "final": final[-1] if final else None,
        "peak_memory_mib_per_gpu": [max(s[i][0] for s in samples) for i in range(len(samples[0]))] if samples else [],
        "mean_util_pct": round(sum(g[1] for s in samples for g in s) / max(1, sum(len(s) for s in samples)), 1),
        "adapter_dir": adapter, "adapter_files": files,
        "log_tail": _tail(log_path, 40),
        "eval_losses": re.findall(r"'eval_loss': '([0-9.]+)'", log),
    }
    (LOGS / ("train-summary-%s.json" % run)).write_text(json.dumps(summary, indent=1))
    volume.commit()
    return summary


def _rows(path):
    return Path(path).read_text()


@app.local_entrypoint()
def main(rows: str, stage: str = "prepare", max_steps: int = 30, overrides: str = "", compare: bool = True,
         run: str = "smoke", test_rows: str = ""):
    """stage: prepare (CPU download and check) or train (8 GPUs)."""
    if stage == "prepare":
        result = prepare.remote(_rows(rows), compare=compare)
    else:
        result = train.remote(_rows(rows), max_steps, overrides.split(), run, _rows(test_rows) if test_rows else "")
        print("adapter on volume halo-runs at:", result["adapter_dir"].removeprefix("/mnt/halo/"))
    print(json.dumps(result, indent=1, ensure_ascii=False))
