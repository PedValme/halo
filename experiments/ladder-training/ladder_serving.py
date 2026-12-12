"""How the ladder's model is served on vLLM, in one place for serve_modal.py (Modal) and eval_ladder.py (any GPU host).

Standard library only, so it runs on a host with no torch, in Modal's runtime and in vLLM's image alike.

How it matches training and the local llama.cpp baseline:
- the chat template is Halo's gemma4-reasoning-effort.jinja, the file training rendered rows with; thinking is on
  unless a request sends `chat_template_kwargs.enable_thinking: false`;
- tool calls are parsed by vLLM's `gemma4` tool parser into OpenAI `tool_calls`, and the thought channel by the
  `gemma4` reasoning parser into the message's reasoning field;
- sampling defaults are llama.cpp's for this GGUF (top_k 64 from generation_config.json, min_p 0.05), so a request
  with temperature and top_p only samples from the same filtered distribution;
- an adapter gets a v_proj LoRA on Gemma 4's attention_k_eq_v layers (add_shared_value_lora).
"""
import json
from pathlib import Path

BASE_MODEL = "google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
BASE_REVISION = "f1e06dc520982d9b9edd76859fdb7ab209449949"  # the snapshot the adapters name as their base
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"  # relative to the repository root
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 16  # ~10 parallel episodes, one request in flight each, with headroom
MAX_LORA_RANK = 64
SAMPLING_DEFAULTS = {"min_p": 0.05}  # llama.cpp's default; top_k 64 already comes from generation_config.json


def vllm_serve_args(model, served_name, template, port, revision=None, loras=(), gpu_memory_utilization=0.92,
                    tensor_parallel_size=1, max_num_seqs=MAX_NUM_SEQS, host="0.0.0.0", enable_lora=None):
    """The arguments after `vllm serve`. `loras` are vLLM's --lora-modules entries ({name, path, base_model_name}).

    `host`: Modal needs 0.0.0.0 (its proxy reaches the port from outside the container); a local run passes 127.0.0.1.
    `enable_lora`: None means "when there are modules" (serve_modal's behaviour). True turns LoRA support on with no
    modules too: vLLM accepts --enable-lora with an empty --lora-modules (adapters can be added at runtime), and
    eval_ladder uses it so a base run is served with the same flags as the adapter runs and serve_modal's base numbers."""
    args = [model, *(["--revision", revision] if revision else []), "--served-model-name", served_name,
            "--host", host, "--port", str(port),
            "--dtype", "bfloat16", "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", str(max_num_seqs),
            "--gpu-memory-utilization", str(gpu_memory_utilization),
            "--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0, "audio": 0}),
            "--chat-template", template,
            "--enable-auto-tool-choice", "--tool-call-parser", "gemma4", "--reasoning-parser", "gemma4",
            "--override-generation-config", json.dumps(SAMPLING_DEFAULTS)]
    if tensor_parallel_size > 1:
        args += ["--tensor-parallel-size", str(tensor_parallel_size)]
    if loras or enable_lora:
        args += ["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--max-loras", str(max(len(loras), 1))]
        if loras:
            args += ["--lora-modules", *[json.dumps(m) for m in loras]]
    return args


def add_shared_value_lora(src, dst):
    """Copy a PEFT adapter, giving each k_eq_v layer a v_proj LoRA equal to its k_proj one.

    On `attention_k_eq_v` layers transformers computes V with k_proj, so training's k_proj LoRA moves V too. vLLM
    packs those layers into qkv_proj with K's weights loaded into the V slot, and applies a LoRA per slot: without a
    v_proj entry the V slot gets none. Copying k_proj's A and B into v_proj restores V = (W_k + B_k A_k) x exactly.
    Returns how many layers got the copy. Plain safetensors byte copy, no torch."""
    raw = (Path(src) / "adapter_model.safetensors").read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    data = bytearray(raw[8 + n:])
    added = 0
    for key in sorted(k for k in header if ".self_attn.k_proj.lora_" in k):
        twin = key.replace(".k_proj.", ".v_proj.")
        if twin in header:
            continue
        start, end = header[key]["data_offsets"]
        header[twin] = {**header[key], "data_offsets": [len(data), len(data) + end - start]}
        data += raw[8 + n + start:8 + n + end]
        added += key.endswith("lora_A.weight")
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    Path(dst).mkdir(parents=True, exist_ok=True)
    (Path(dst) / "adapter_model.safetensors").write_bytes(len(blob).to_bytes(8, "little") + blob + bytes(data))
    (Path(dst) / "adapter_config.json").write_bytes((Path(src) / "adapter_config.json").read_bytes())
    return added
