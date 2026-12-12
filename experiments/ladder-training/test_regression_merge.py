"""The regression launcher's --merge-adapter: only the adapter is staged, the job gets a /work path."""
import argparse
from pathlib import Path

import pytest

import regression


def args(**kw):
    base = dict(merged=None, merge_adapter=None, image="img", flavor="h200", timeout="3h", name="n", concurrency=1,
                max_gen_toks=10, seed=5, smoke=False)
    return argparse.Namespace(**{**base, **kw})


def test_merge_adapter_job_spec_and_staging(tmp_path):
    ad = tmp_path / "ad"
    ad.mkdir()
    (ad / "adapter_model.safetensors").write_bytes(b"x")
    (ad / "adapter_config.json").write_text("{}")
    spec = regression.job_spec(args(merge_adapter=["r7=%s" % ad]), {})
    cmd = spec["command"]
    assert cmd[cmd.index("--merge-adapter") + 1] == "r7=/work/merge-adapters/r7"
    staged = [dst for _, dst in regression.stage_files({}, tmp_path / "t.jinja", {"r7": str(ad)})]
    assert "merge_adapter.py" in staged and "merge-adapters/r7/adapter_model.safetensors" in staged
    with pytest.raises(SystemExit):
        regression.stage_files({}, tmp_path / "t.jinja", {"r7": "org/not-local"})


def test_run_meta_keeps_merged_adapters(tmp_path):
    meta = {"chat_template_kwargs": None, "extra_body": {}, "ifeval_limit": None, "mmlu_pro_per_category": 1,
            "mmlu_pro_seed": 1, "gen_kwargs": {}, "concurrency": 1}
    regression.write_run_meta(tmp_path, dict(meta), False)
    f = tmp_path / "run_meta.json"
    import json
    d = json.loads(f.read_text())
    d["merged_adapters"] = {"r7": {"digest": "abc"}}
    f.write_text(json.dumps(d))
    regression.write_run_meta(tmp_path, dict(meta), False)
    assert json.loads(f.read_text())["merged_adapters"] == {"r7": {"digest": "abc"}}
