"""train_hfjobs.py: run settings, checkpoint persistence and the silence watchdog (local processes, no network)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regression  # noqa: E402
import train_hfjobs  # noqa: E402


def launch_args(**kw):
    base = {"rows": "rows.jsonl", "test_rows": None, "run": "r7", "max_steps": 30, "save_steps": None, "overrides": "",
            "flavor": "h200x8", "nproc": 8, "timeout": None, "silence_s": 300, "image": train_hfjobs.IMAGE,
            "smoke": False, "smoke_ep8": False, "dry_run": True}
    return argparse.Namespace(**{**base, **kw})


def test_expected_saves():
    assert train_hfjobs.expected_saves(230, 150) == [150, 230]
    assert train_hfjobs.expected_saves(4, 2) == [2, 4]
    assert train_hfjobs.expected_saves(330, 110) == [110, 220, 330]


def test_r7_run_settings():
    a = train_hfjobs.resolve_run(launch_args(max_steps=230, save_steps=150,
                                             overrides="--train_on_last_assistant_only=true"))
    spec = train_hfjobs.build_spec(a)
    assert spec["flavor"] == "h200x8" and spec["timeout"] == "60m"
    cmd = spec["command"]
    assert cmd[cmd.index("--max-steps") + 1] == "230" and cmd[cmd.index("--save-steps") + 1] == "150"
    assert cmd[cmd.index("--silence-s") + 1] == "300"
    assert "--overrides=--dataloader_num_workers=0 --train_on_last_assistant_only=true" in cmd


def test_smoke_ep8_is_the_real_eight_rank_config(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(2000)))
    a = train_hfjobs.resolve_run(launch_args(rows=str(rows), smoke_ep8=True, max_steps=230, save_steps=150))
    assert (a.flavor, a.nproc, a.max_steps, a.save_steps, a.timeout) == ("h200x8", 8, 4, 2, "20m")
    assert "expert_parallel_size" not in a.overrides and "max_length" not in a.overrides
    staged = train_hfjobs.train_rows_text(a).splitlines()
    assert len(staged) == 512 == len(set(staged)) and staged != rows.read_text().splitlines()[:512]


def test_launcher_owned_keys_and_user_dataloader_setting():
    with pytest.raises(SystemExit):
        train_hfjobs.resolve_run(launch_args(overrides="--save_steps=10"))
    a = train_hfjobs.resolve_run(launch_args(overrides="--dataloader_num_workers=1"))
    # Halo refuses a key given twice: the user's value replaces the launcher's, the others stay
    assert a.overrides.split() == ["--train_on_last_assistant_only=true", "--dataloader_num_workers=1"]
    assert "--train_on_last_assistant_only=true" in train_hfjobs.resolve_run(launch_args()).overrides.split()
    assert train_hfjobs.resolve_run(launch_args(smoke=True)).timeout == "20m"
    assert train_hfjobs._hours("60m") == 1 and train_hfjobs._hours("3h") == 3


def test_persist_copies_complete_checkpoints_once(tmp_path):
    run, dest = tmp_path / "run", tmp_path / "bucket"
    (run / "checkpoint-2").mkdir(parents=True)
    (run / "checkpoint-2" / "adapter_model.safetensors").write_bytes(b"\x01" * 1000)
    (run / "checkpoint-4").mkdir()
    (run / "checkpoint-4" / "adapter_model.safetensors").write_bytes(b"\x02" * 10)  # still being written
    done = train_hfjobs.persist_checkpoints(run, dest, {})
    assert done == {}
    (run / "checkpoint-2" / "trainer_state.json").write_text("{}")
    done = train_hfjobs.persist_checkpoints(run, dest, done)
    assert list(done) == ["checkpoint-2"] and done["checkpoint-2"]["readback_ok"]
    assert (dest / "checkpoint-2" / "adapter_model.safetensors").read_bytes() == b"\x01" * 1000
    (run / "checkpoint-4" / "trainer_state.json").write_text("{}")
    done = train_hfjobs.persist_checkpoints(run, dest, done)
    assert sorted(done) == ["checkpoint-2", "checkpoint-4"] and done["checkpoint-4"]["files"] == 2


def test_watchdog_kills_a_silent_run(tmp_path):
    t = time.time()
    rc, killed = train_hfjobs.run_watched(
        [sys.executable, "-c", "import time; print('up', flush=True); time.sleep(120)"], str(tmp_path),
        dict(os.environ), tmp_path / "log", silence_s=2)
    assert killed and rc != 0 and time.time() - t < 60
    assert (tmp_path / "log").read_text() == "up\n"
    rc, killed = train_hfjobs.run_watched([sys.executable, "-c", "print('ok'); raise SystemExit(3)"], str(tmp_path),
                                          dict(os.environ), tmp_path / "log2", silence_s=30)
    assert (rc, killed) == (3, False)


def regression_args(**kw):
    base = {"adapter": None, "merged": None, "image": regression.JOB_IMAGE, "flavor": "h200", "timeout": "3h",
            "name": "gate", "concurrency": 48, "max_gen_toks": 16384, "smoke": False, "seed": 777}
    return argparse.Namespace(**{**base, **kw})


def test_regression_job_takes_seed_timeout_and_a_merged_repo():
    spec = regression.job_spec(regression_args(merged=["r7=org/r7-merged"]), {})
    cmd = spec["command"]
    assert spec["timeout"] == "3h"
    assert cmd[cmd.index("--seed") + 1] == "777" and cmd[cmd.index("--merged") + 1] == "r7=org/r7-merged"
    with pytest.raises(SystemExit):
        regression.job_spec(regression_args(merged=["r7=%s" % Path(__file__).parent]), {})
    with pytest.raises(SystemExit):
        regression.parse_adapters(["no-equals"], flag="--merged")
