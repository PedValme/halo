"""CPU tests of merge_adapter.py on a tiny fake Gemma-like checkpoint (needs torch and safetensors)."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_adapter  # noqa: E402

PREFIX = "model.language_model.layers.%d.self_attn."
R, ALPHA, D = 4, 6.0, 16


def make_base(path, k_eq_v_layer=1):
    g = torch.Generator().manual_seed(0)
    shard1, shard2 = {}, {}
    for layer, shard in ((0, shard1), (1, shard2)):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if proj == "v_proj" and layer == k_eq_v_layer:
                continue  # attention_k_eq_v: V is computed with k_proj
            shard[PREFIX % layer + proj + ".weight"] = torch.randn(D, D, generator=g).to(torch.bfloat16)
    shard1["model.embed.weight"] = torch.randn(8, D, generator=g).to(torch.bfloat16)
    path.mkdir()
    safetensors_torch.save_file(shard1, str(path / "model-00001.safetensors"), metadata={"format": "pt"})
    safetensors_torch.save_file(shard2, str(path / "model-00002.safetensors"), metadata={"format": "pt"})
    index = {"weight_map": {**{k: "model-00001.safetensors" for k in shard1},
                            **{k: "model-00002.safetensors" for k in shard2}}}
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    (path / "config.json").write_text('{"model_type": "fake"}')
    (path / "tokenizer.json").write_text("{}")
    return {**shard1, **shard2}


def make_adapter(path, modules, **cfg):
    g = torch.Generator().manual_seed(1)
    tensors = {}
    for m in modules:
        tensors["base_model.model." + m + ".lora_A.weight"] = torch.randn(R, D, generator=g).to(torch.bfloat16)
        tensors["base_model.model." + m + ".lora_B.weight"] = torch.randn(D, R, generator=g).to(torch.bfloat16)
    path.mkdir()
    safetensors_torch.save_file(tensors, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps(
        {"peft_type": "LORA", "r": R, "lora_alpha": ALPHA, **cfg}))
    return tensors


def merged_modules():
    # layer 1 is a k_eq_v layer: the adapter has no v_proj there
    return [PREFIX % 0 + p for p in ("q_proj", "k_proj", "v_proj", "o_proj")] + \
           [PREFIX % 1 + p for p in ("q_proj", "k_proj", "o_proj")]


def test_fold_equals_w_plus_scaled_ba(tmp_path):
    base = make_base(tmp_path / "base")
    ad = make_adapter(tmp_path / "ad", merged_modules())
    summary = merge_adapter.merge(tmp_path / "base", tmp_path / "ad", tmp_path / "out")
    out = {}
    for f in (tmp_path / "out").glob("*.safetensors"):
        out.update(safetensors_torch.load_file(str(f)))
    assert summary["n_folded"] == 7 and summary["scaling"] == ALPHA / R
    assert set(out) == set(base)
    for key, w in base.items():
        module = key.removesuffix(".weight")
        if module in merged_modules():
            a = ad["base_model.model." + module + ".lora_A.weight"].float()
            b = ad["base_model.model." + module + ".lora_B.weight"].float()
            expected = (w.float() + (b @ a) * (ALPHA / R)).to(torch.bfloat16)
            assert out[key].dtype == torch.bfloat16
            assert torch.equal(out[key], expected)
            assert not torch.equal(out[key], w)
        else:
            assert torch.equal(out[key], w)  # the embedding is untouched
    assert len(summary["digest"]) == 64 and set(summary["tensors"]) == {m + ".weight" for m in merged_modules()}


def test_k_eq_v_layer_keeps_no_v_proj_and_k_proj_carries_the_lora(tmp_path):
    make_base(tmp_path / "base")
    make_adapter(tmp_path / "ad", merged_modules())
    merge_adapter.merge(tmp_path / "base", tmp_path / "ad", tmp_path / "out")
    out = {}
    for f in (tmp_path / "out").glob("*.safetensors"):
        out.update(safetensors_torch.load_file(str(f)))
    assert PREFIX % 1 + "v_proj.weight" not in out
    assert not torch.equal(out[PREFIX % 1 + "k_proj.weight"],
                           safetensors_torch.load_file(str(tmp_path / "base/model-00002.safetensors"))[
                               PREFIX % 1 + "k_proj.weight"])


def test_v_proj_lora_on_a_k_eq_v_layer_is_an_error_not_a_skip(tmp_path):
    make_base(tmp_path / "base")
    make_adapter(tmp_path / "ad", merged_modules() + [PREFIX % 1 + "v_proj"])
    with pytest.raises(ValueError, match="no weight for"):
        merge_adapter.merge(tmp_path / "base", tmp_path / "ad", tmp_path / "out")


def test_other_files_and_shard_layout_are_kept(tmp_path):
    make_base(tmp_path / "base")
    make_adapter(tmp_path / "ad", merged_modules())
    merge_adapter.merge(tmp_path / "base", tmp_path / "ad", tmp_path / "out")
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / "base" / name).read_bytes()
    assert sorted(p.name for p in (tmp_path / "out").glob("*.safetensors")) == ["model-00001.safetensors",
                                                                               "model-00002.safetensors"]


def test_rslora_scaling_and_refused_adapters(tmp_path):
    make_adapter(tmp_path / "rs", merged_modules(), use_rslora=True)
    assert merge_adapter.read_adapter(tmp_path / "rs")[1] == ALPHA / R ** 0.5
    make_adapter(tmp_path / "dora", merged_modules(), use_dora=True)
    with pytest.raises(ValueError, match="use_dora"):
        merge_adapter.read_adapter(tmp_path / "dora")
