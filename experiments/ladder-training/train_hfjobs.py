"""LoRA SFT of Gemma 4 26B-A4B on ladder rows, on Hugging Face Jobs, with this checkout's Halo (not the image's 1.3.0).

The HF Jobs twin of train_modal.py. `launch` (here) stages the checkout's tracked halo/, scripts/ and jinja-templates/,
the config (one tarball), this file and the rows into a private `jobs-artifacts` bucket folder mounted read-only at
/stage, mounts a read-write bucket folder at /out, and starts `job` (this file, inside the Halo image). The job
unpacks the tarball to /checkout on local disk, since Python imports over the bucket's FUSE mount crawl, and runs with
PYTHONPATH=/checkout so the checkout's Halo shadows the image's /workspace copy.

    # the real run: 8x H200, EP8 config as written, saves at 150 and 230, 60 min timeout
    HF_TOKEN=... python3 experiments/ladder-training/train_hfjobs.py launch --rows out/r7/rows.jsonl --run r7 \
        --max-steps 230 --save-steps 150 --overrides=--train_on_last_assistant_only=true
    # the EP8 smoke: 8x H200, the same EP8 config, 512 real rows, 4 steps, saves at 2 and 4, 20 min timeout
    HF_TOKEN=... python3 experiments/ladder-training/train_hfjobs.py launch --rows out/r7/rows.jsonl --run r7-smoke \
        --smoke-ep8 --overrides=--train_on_last_assistant_only=true
    # the one-GPU smoke: 1x H200, EP off, 16 short rows, 2 steps, short max_length, 20 min timeout
    HF_TOKEN=... python3 experiments/ladder-training/train_hfjobs.py launch --rows out/r4/rows.jsonl --smoke
    --dry-run prints the job spec and its cost at the timeout, and stages and launches nothing.
    hf jobs logs <id>; then `hf buckets sync hf://buckets/<user>/jobs-artifacts/<run>-out <dir>` for the adapters

Every checkpoint the run saves (save_steps, plus the last step) is copied to /out as soon as its trainer_state.json, which
the trainer writes last, exists, and read back from the bucket mount by SHA-256; a job cut by its timeout keeps the
checkpoints saved before. A run silent for --silence-s (300 s) gets its Python stacks dumped and is killed. Rows are
not shuffled here: TRL's bfd packing bins them by length whatever their order and the trainer samples the packed rows
at random; mix_r7.py shuffles them anyway. The job prints a JSON summary as its last log line and writes it, the
training log and the checkpoints to /out.
The base model is public (Apache-2.0); HF_TOKEN goes only as an encrypted job secret and to the bucket sync.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
REVISION = "f1e06dc520982d9b9edd76859fdb7ab209449949"  # the hub's main when r4 trained; the job checks it
CONFIG = "experiments/ladder-training/gemma4-26b-a4b-ladder-lora-ep8.yaml"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
ROWS = Path("/mnt/halo/ladder-training/rows")  # the config's `dataset`: a save_to_disk dataset the job builds
OUT = "/mnt/halo/checkpoints/gemma4-26b-a4b-ladder-lora"
# worker processes add nothing at batch 1 and can wedge a rank; the loss trains only the last assistant turn, the
# span mix_r7.py's replay share is measured on
BASE_OVERRIDES = ["--dataloader_num_workers=0", "--train_on_last_assistant_only=true"]
SMOKE_OVERRIDES = ["--expert_parallel_size=1", "--max_length=8192"]
SMOKE_ROWS = 16
SMOKE_EP8 = {"rows": 512, "max_steps": 4, "save_steps": 2}  # enough real rows to pack 4 steps x 8 ranks
SILENCE_S = 300
PRICE_PER_HOUR = {"h200": 5.0, "h200x8": 40.0}  # HF Jobs hardware table, USD
STAGED = ["halo", "scripts", "jinja-templates", "pyproject.toml", CONFIG]
STAGE = Path("/stage")


# ---------------------------------------------------------------------------------------------------------------
# Inside the job
# ---------------------------------------------------------------------------------------------------------------
def _stamp(t0, what, timings):
    timings[what] = round(time.time() - t0, 1)
    print("[%7.1fs] %s" % (timings[what], what), flush=True)


def _sample_gpus(samples, stop):
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout
        samples.append([[int(x) for x in line.split(",")] for line in out.strip().splitlines()])
        stop.wait(5)


PARSE = """
import sys
import halo
from trl import SFTConfig
from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import SFTScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.parallelism_arguments import ParallelismArguments
print("halo from", halo.__file__)
p = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
p.parse_dict(p.load_values(sys.argv[1:]))
print("config parsed")
"""


def _parse_check(pythonpath, cwd, argv):
    env = {**os.environ, "PYTHONPATH": pythonpath}
    proc = subprocess.run(["python", "-c", PARSE, *argv], cwd=cwd, env=env, capture_output=True, text=True)
    lines = (proc.stdout + proc.stderr).strip().splitlines()
    return {"rc": proc.returncode, "halo": [x for x in lines if x.startswith("halo from")], "tail": lines[-4:]}


def expected_saves(max_steps, save_steps):
    """The steps the trainer saves at: every multiple of save_steps, and the last step."""
    return sorted({*range(save_steps, max_steps + 1, save_steps), max_steps})


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def persist_checkpoints(run_dir, dest, done):
    """Copy every complete checkpoint-<step> of run_dir not yet in `done` to dest, read each file back and compare its
    SHA-256. A checkpoint is complete once its trainer_state.json, written last, exists. Updates and returns done."""
    for ckpt in sorted(Path(run_dir).glob("checkpoint-*")):
        if done.get(ckpt.name, {}).get("readback_ok") or not (ckpt / "trainer_state.json").exists():
            continue
        target = Path(dest) / ckpt.name
        shutil.copytree(ckpt, target, dirs_exist_ok=True)
        files = sorted(p for p in ckpt.rglob("*") if p.is_file())
        bad = [str(p.relative_to(ckpt)) for p in files if _sha256(p) != _sha256(target / p.relative_to(ckpt))]
        done[ckpt.name] = {"files": len(files), "bytes": sum(p.stat().st_size for p in files), "readback_ok": not bad,
                           "mismatched": bad, "path": str(target)}
        print("[persist] %s -> %s: %d files, read back %s" % (ckpt.name, target, len(files), "ok" if not bad else bad),
              flush=True)
    return done


def run_watched(cmd, cwd, env, log_path, silence_s, on_tick=None, tick_s=10):
    """Run cmd, teeing its output to log_path and stdout. Silent for silence_s: dump its stacks and kill its whole
    process group. Returns (returncode, killed_for_silence)."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                start_new_session=True)
        last = [time.time()]
        longest = [0.0]

        def tee():
            for line in proc.stdout:
                longest[0] = max(longest[0], time.time() - last[0])
                last[0] = time.time()
                log.write(line)
                log.flush()
                sys.stdout.write(line)

        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        killed = False
        while proc.poll() is None:
            time.sleep(min(tick_s, 1 if silence_s < 30 else tick_s))
            if on_tick:
                on_tick()
            if time.time() - last[0] > silence_s:
                print("[watchdog] no output for %ds; stacks, then kill:" % silence_s, flush=True)
                subprocess.run(["bash", "-c", "ps -eo pid,ppid,stat,pcpu,rss,wchan:24,args | cut -c1-200; "
                                "py-spy dump --subprocesses --pid %d" % proc.pid])
                killed = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
        reader.join(10)
    print("[watchdog] longest silence %.0fs (kill at %ds)" % (longest[0], silence_s), flush=True)
    return proc.returncode, killed


def cmd_job(args):
    t0, timings = float(args.t_launch or time.time()), {}
    _stamp(t0, "container started (since launch)", timings)
    out = Path("/out")
    Path("/checkout").mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(STAGE / "checkout.tar.gz"), "-C", "/checkout"], check=True)
    _stamp(t0, "checkout unpacked", timings)
    for sub in ("tmp", "hf/datasets"):
        Path("/mnt/halo", sub).mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    print("gpus:", gpu, flush=True)
    overrides = args.overrides.split()
    argv = [CONFIG, *overrides]
    # Does Halo's parser (it refuses unknown keys) take the config, under the checkout's Halo and the image's 1.3.0?
    parse = {"checkout": _parse_check("/checkout", "/checkout", argv),
             "image_1.3.0": _parse_check("", "/workspace", ["/checkout/" + CONFIG, *overrides])}
    print("parse:", json.dumps(parse, indent=1), flush=True)
    _stamp(t0, "config parsed", timings)

    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 (the image has it)
    # Downloaded as main: a download by commit hash writes no refs/main, and Halo's offline load reads main
    main_sha = HfApi().model_info(MODEL).sha
    if main_sha != REVISION:
        raise SystemExit("the hub's main of %s is %s, not %s: pin the run first" % (MODEL, main_sha, REVISION))
    path = snapshot_download(MODEL)
    _stamp(t0, "model downloaded", timings)

    raw = Path("/tmp/rows")
    files = {"train": str(STAGE / "rows/train.jsonl")}
    if (STAGE / "rows/test.jsonl").exists():
        files["test"] = str(STAGE / "rows/test.jsonl")
    shutil.rmtree(ROWS, ignore_errors=True)
    raw.mkdir(exist_ok=True)
    subprocess.run(["python", "-c", "import json, sys; from datasets import load_dataset; "
                    "load_dataset('json', data_files=json.loads(sys.argv[1])).save_to_disk(sys.argv[2])",
                    json.dumps(files), str(ROWS)], check=True)
    _stamp(t0, "rows dataset built", timings)

    samples, stop = [], threading.Event()
    sampler = threading.Thread(target=_sample_gpus, args=(samples, stop), daemon=True)
    sampler.start()
    run_dir = "%s/%s" % (OUT, args.run)
    cmd = ["torchrun", "--standalone", "--nproc_per_node=%d" % args.nproc, "scripts/training/sft.py", CONFIG,
           "--max_steps=%d" % args.max_steps, "--save_steps=%d" % args.save_steps, "--output_dir=%s" % run_dir,
           *overrides]
    out.mkdir(exist_ok=True)
    log_path = Path("/tmp/train-%s.log" % args.run)
    env = {**os.environ, "PYTHONPATH": "/checkout", "HF_HUB_OFFLINE": "1"}
    persisted = {}
    t_train = time.time()
    rc, killed = run_watched(cmd, "/checkout", env, log_path, args.silence_s,
                             on_tick=lambda: persist_checkpoints(run_dir, out / args.run, persisted))
    persist_checkpoints(run_dir, out / args.run, persisted)
    _stamp(t0, "training exited rc=%d%s" % (rc, " (killed: silent)" if killed else ""), timings)
    stop.set()
    sampler.join()
    text = log_path.read_text(errors="replace")
    steps = [json.loads(m.replace("'", '"')) for m in re.findall(r"\{'loss': [^}]*\}", text)]
    final = re.findall(r"\{'train_runtime'[^}]*\}", text)
    shutil.copy2(log_path, out / log_path.name)
    expected = ["checkpoint-%d" % n for n in expected_saves(args.max_steps, args.save_steps)]
    missing = [c for c in expected if c not in persisted]
    unreadable = [c for c, v in persisted.items() if not v["readback_ok"]]
    summary = {
        "rc": rc, "killed_for_silence": killed, "gpu": gpu, "command": " ".join(cmd), "model_path": path,
        "hub_main": main_sha, "revision_is_main": main_sha == REVISION, "parse": parse, "timings_s": timings,
        "train_wall_s": round(time.time() - t_train), "losses": [s.get("loss") for s in steps],
        "steps_logged": steps[-3:], "final": final[-1] if final else None,
        "peak_memory_mib_per_gpu": [max(s[i][0] for s in samples) for i in range(len(samples[0]))] if samples else [],
        "checkpoints": persisted, "checkpoints_expected": expected, "checkpoints_missing": missing,
        "checkpoints_unreadable": unreadable, "log_tail": text.splitlines()[-25:],
    }
    (out / ("summary-%s.json" % args.run)).write_text(json.dumps(summary, indent=1))
    _stamp(t0, "done", timings)
    print("SUMMARY " + json.dumps(summary), flush=True)
    return rc or (1 if missing or unreadable else 0)


# ---------------------------------------------------------------------------------------------------------------
# Here: stage and launch
# ---------------------------------------------------------------------------------------------------------------
def _smoke_rows(path, n):
    lines = Path(path).read_text().splitlines()
    return "\n".join(sorted(lines, key=len)[:n]) + "\n"  # the shortest rows fit the smoke's max_length


def _sample_rows(path, n, seed=0):
    lines = [x for x in Path(path).read_text().splitlines() if x.strip()]
    return "\n".join(random.Random(seed).sample(lines, min(n, len(lines)))) + "\n"


def _hours(timeout):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd])", timeout)
    if not m:
        raise SystemExit("--timeout wants a number and s, m, h or d, e.g. 60m; got %r" % timeout)
    return float(m.group(1)) * {"s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}[m.group(2)]


def resolve_run(args):
    """Apply the smoke modes and defaults to args in place; refuse overrides the launcher owns."""
    owned = [o for o in args.overrides.split() if o.split("=")[0] in ("--max_steps", "--save_steps", "--output_dir")]
    if owned:
        raise SystemExit("%s: give them as --max-steps / --save-steps, the launcher sets them" % " ".join(owned))
    if args.smoke and args.smoke_ep8:
        raise SystemExit("--smoke and --smoke-ep8 are two different smokes; give one")
    extra = [o for o in BASE_OVERRIDES if o.split("=")[0] not in {x.split("=")[0] for x in args.overrides.split()}]
    if args.smoke:
        args.flavor, args.nproc, args.max_steps = "h200", 1, 2
        args.save_steps = args.save_steps or 1
        extra += SMOKE_OVERRIDES
    if args.smoke_ep8:
        args.flavor, args.nproc = "h200x8", 8
        args.max_steps, args.save_steps = SMOKE_EP8["max_steps"], SMOKE_EP8["save_steps"]
    args.timeout = args.timeout or ("20m" if args.smoke or args.smoke_ep8 else "60m")
    args.save_steps = args.save_steps or args.max_steps
    args.overrides = " ".join(extra + args.overrides.split())
    return args


def build_spec(args):
    inner = ["python", str(STAGE / "train_hfjobs.py"), "job", "--run", args.run, "--nproc", str(args.nproc),
             "--max-steps", str(args.max_steps), "--save-steps", str(args.save_steps), "--silence-s",
             str(args.silence_s), "--overrides=" + args.overrides, "--t-launch", "%.0f" % time.time()]
    smoke = "-smoke" if args.smoke else "-smoke-ep8" if args.smoke_ep8 else ""
    return {"image": args.image, "flavor": args.flavor, "timeout": args.timeout, "command": inner,
            "env": {"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/checkout", "HALO_IN_CONTAINER": "1",
                    "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                    "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp",
                    "HALO_DATA_ROOT": "/mnt/halo"},
            "labels": {"project": "halo-competition", "purpose": "ladder-train" + smoke},
            "name": "ladder-train-%s" % args.run}


def train_rows_text(args):
    rows = Path(args.rows).expanduser()
    if args.smoke:
        return _smoke_rows(rows, SMOKE_ROWS)
    if args.smoke_ep8:
        return _sample_rows(rows, SMOKE_EP8["rows"])
    return rows.read_text()


def cmd_launch(args):
    root = HERE.parents[1]
    spec = build_spec(resolve_run(args))
    print(json.dumps(spec, indent=1))
    price = PRICE_PER_HOUR.get(args.flavor)
    print("rows: %s (%d staged); saves at steps %s; cost if it runs to the %s timeout: %s" % (
        args.rows, train_rows_text(args).count("\n"), expected_saves(args.max_steps, args.save_steps), args.timeout,
        "$%.0f" % (price * _hours(args.timeout)) if price else "unknown flavor price"))
    if args.dry_run:
        return 0
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set; export it (it is only sent as an encrypted job secret)")
    from huggingface_hub import run_job, sync_job_volume  # noqa: PLC0415
    tracked = subprocess.run(["git", "-C", str(root), "ls-files", "--", *STAGED], capture_output=True, text=True,
                             check=True).stdout.split()
    with tempfile.TemporaryDirectory() as tmp:
        stage, out = Path(tmp) / "stage", Path(tmp) / "out"
        out.mkdir()
        (stage / "rows").mkdir(parents=True)
        with tarfile.open(stage / "checkout.tar.gz", "w:gz") as tar:  # the working tree's content, as Modal uploads
            for rel in tracked:
                tar.add(root / rel, arcname=rel)
        shutil.copy2(Path(__file__).resolve(), stage / "train_hfjobs.py")
        (stage / "rows/train.jsonl").write_text(train_rows_text(args))
        if args.test_rows:
            shutil.copy2(Path(args.test_rows).expanduser(), stage / "rows/test.jsonl")
        t = time.time()
        volumes = [sync_job_volume(str(stage), str(STAGE), remote_name="ladder-train-%s-stage" % args.run, token=token),
                   sync_job_volume(str(out), "/out", remote_name="ladder-train-%s-out" % args.run, read_only=False,
                                   token=token)]
        print("staged in %.0fs" % (time.time() - t))
    job = run_job(image=spec["image"], command=spec["command"], flavor=spec["flavor"], timeout=spec["timeout"],
                  env=spec["env"], secrets={"HF_TOKEN": token}, labels=spec["labels"], name=spec["name"],
                  volumes=volumes, token=token, scheduling_timeout=args.scheduling_timeout)
    print("\njob %s\n%s\nlogs: hf jobs logs %s\n/out is the bucket folder %s" % (job.id, job.url, job.id,
                                                                                volumes[1].source))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch", help="stage the checkout and rows, start the HF Job")
    p.add_argument("--rows", required=True)
    p.add_argument("--test-rows")
    p.add_argument("--run", default="smoke")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--save-steps", type=int, help="save every N steps (and at the last step); default: last step only")
    p.add_argument("--overrides", default="", help="extra --key=value for sft.py, space-separated; write it as --overrides=... (argparse "
                   "takes a lone value starting with -- for an option)")
    p.add_argument("--flavor", default="h200x8")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--timeout", help="default 60m (20m for either smoke)")
    p.add_argument("--scheduling-timeout", default="1h",
                   help="how long to wait for a free machine; waiting is not billed (h200x8 is often scarce)")
    p.add_argument("--silence-s", type=int, default=SILENCE_S, help="kill the run after this long with no output")
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--smoke", action="store_true", help="1x H200, EP off, %d short rows, 2 steps" % SMOKE_ROWS)
    p.add_argument("--smoke-ep8", action="store_true",
                   help="8x H200, the EP8 config, %(rows)d sampled real rows, %(max_steps)d steps, saves every "
                        "%(save_steps)d" % SMOKE_EP8)
    p.add_argument("--dry-run", action="store_true", help="print the spec and its cost; stage and launch nothing")
    p.set_defaults(fn=cmd_launch)
    p = sub.add_parser("job", help="inside the job: check, download, build the rows, train")
    p.add_argument("--run", default="smoke")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--save-steps", type=int, default=30)
    p.add_argument("--overrides", default="")
    p.add_argument("--t-launch")
    p.add_argument("--silence-s", type=int, default=SILENCE_S)
    p.set_defaults(fn=cmd_job)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
