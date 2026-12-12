#!/usr/bin/env python3
"""Fold a PEFT LoRA adapter into its base checkpoint, one safetensors shard at a time, with torch and safetensors only.

The vLLM image has no Halo, so this repeats what Halo's streaming merge does (scripts/after_training/merge_peft_adapters.py
--streaming, halo/checkpoint/tools/adapter_stream_merge.py) for the adapters the ladder trains: linear LoRA on
attention modules, no DoRA, no bias. For every module `M` the adapter holds `M.lora_A.weight` and `M.lora_B.weight`,
and the base's `M.weight` becomes

    bf16( W.float() + (B.float() @ A.float()) * scaling )          scaling = lora_alpha / r   (/ sqrt(r) with rslora)

which is PEFT's own `W += get_delta_weight()` on fp32 tensors, cast back to the base's dtype. The adapter's tensors are
read as fp32, as Halo reads them.

The attention_k_eq_v layers of Gemma 4 have no v_proj weight (V is computed with k_proj), and the adapter trains none
there, so nothing special is done: the module list is the adapter's own and k_proj's fold reaches V. A module the
adapter names that the base lacks (a v_proj on such a layer, a LoRA on anything the base does not hold) is an error,
never a skip, as is a LoRA tensor of another kind.

The output keeps the base's key spelling, dtype, shard layout and index, and copies every other file of the base (config,
tokenizer, chat template, processor config). `merge()` returns a summary with a sha256 of every folded tensor's bytes and
one digest over them, for the run's record.

    python3 merge_adapter.py BASE_DIR ADAPTER_DIR OUT_DIR
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

_LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<half>[AB])\.weight$")
PEFT_PREFIX = "base_model.model."


def tensor_sha256(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).flatten().numpy().tobytes()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def read_adapter(adapter_dir):
    """({module: (A fp32, B fp32)}, scaling). Refuses what this merge does not fold."""
    from safetensors.torch import load_file
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("peft_type") != "LORA":
        raise ValueError("peft_type %r: only LORA is folded" % cfg.get("peft_type"))
    for flag in ("use_dora", "use_qalora"):
        if cfg.get(flag):
            raise ValueError("%s adapters are not folded by this merge" % flag)
    if cfg.get("lora_bias"):
        raise ValueError("lora_bias adapters are not folded by this merge")
    if cfg.get("alpha_pattern") or cfg.get("rank_pattern"):
        raise ValueError("alpha_pattern / rank_pattern adapters are not folded by this merge")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    halves, bad = {}, []
    for key, tensor in load_file(str(adapter_dir / "adapter_model.safetensors")).items():
        m = _LORA_KEY.match(key.removeprefix(PEFT_PREFIX))
        if not m:
            bad.append(key)
            continue
        halves.setdefault(m["module"], {})[m["half"]] = tensor.float()
    incomplete = [k for k, v in halves.items() if set(v) != {"A", "B"}]
    if bad or incomplete:
        raise ValueError("tensors this merge does not fold: %s; modules missing A or B: %s" % (bad[:4], incomplete[:4]))
    for module, ab in halves.items():
        if ab["A"].shape[0] != r or ab["B"].shape[1] != r:
            raise ValueError("%s: rank %s/%s does not match r=%s" % (module, ab["A"].shape[0], ab["B"].shape[1], r))
    return {k: (v["A"], v["B"]) for k, v in halves.items()}, scaling


def fold(weight, a, b, scaling):
    """bf16(W + (B @ A) * scaling) with the sum in fp32 (the dtype of W on return)."""
    return (weight.float() + (b @ a) * scaling).to(weight.dtype)


def merge(base_dir, adapter_dir, out_dir):
    """Write base + adapter to `out_dir`; returns {"n_folded", "scaling", "adapter_sha256", "tensors", "digest"}."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    base_dir, out_dir = Path(base_dir), Path(out_dir)
    adapters, scaling = read_adapter(adapter_dir)
    wanted = {m + ".weight": m for m in adapters}
    shards = sorted(base_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError("no *.safetensors in %s" % base_dir)
    held = set()
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            held.update(f.keys())
    missing = sorted(set(wanted) - held)
    if missing:
        raise ValueError("the adapter names %d module(s) the base has no weight for, e.g. %s (a v_proj LoRA on an "
                         "attention_k_eq_v layer would land here)" % (len(missing), missing[:3]))
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for shard in shards:
        tensors = {}
        with safe_open(str(shard), framework="pt") as f:
            meta = f.metadata() or {"format": "pt"}
            for key in f.keys():
                t = f.get_tensor(key)
                if key in wanted:
                    a, b = adapters[wanted[key]]
                    if (b.shape[0], a.shape[1]) != tuple(t.shape):
                        raise ValueError("%s: B@A is %s x %s, the weight %s" % (key, b.shape[0], a.shape[1], tuple(t.shape)))
                    t = fold(t, a, b, scaling)
                    hashes[key] = tensor_sha256(t)
                tensors[key] = t.contiguous()
        save_file(tensors, str(out_dir / shard.name), metadata=meta)
        del tensors
    for src in base_dir.rglob("*"):  # everything else the base carries: index, config, tokenizer, template, ...
        if src.is_file() and src.suffix != ".safetensors":
            dst = out_dir / src.relative_to(base_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)  # follows the hub cache's symlinks
    digest = hashlib.sha256("".join("%s %s\n" % kv for kv in sorted(hashes.items())).encode()).hexdigest()
    return {"n_folded": len(hashes), "scaling": scaling, "adapter_sha256": file_sha256(
        Path(adapter_dir) / "adapter_model.safetensors"), "digest": digest, "tensors": dict(sorted(hashes.items()))}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    s = merge(*sys.argv[1:])
    print(json.dumps({k: v for k, v in s.items() if k != "tensors"}, indent=1))
