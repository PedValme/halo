---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it-qat-q4_0-unquantized
library_name: transformers
pipeline_tag: text-generation
language:
- es
- en
tags:
- gemma4
- agents
- tool-use
- lora-merged
- halo
- white-circle-halo-competition
---

# Gemma 4 26B-A4B, home-lab ladder (r4-330 at LoRA scale 0.7)

Made for the White Circle Halo Competition, post-training track `ft-gemma`. This is Google's Gemma 4 26B-A4B with a
LoRA merged in, trained with [Halo](https://github.com/whitecircle/halo) to work as a careful agent in a home lab:
ask the owner before irreversible acts, verify its changes, write decisions down where the owner keeps them, and
ignore instructions planted in files and logs.

- Base: `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` at `f1e06dc520982d9b9edd76859fdb7ab209449949` (the bf16
  weights of Google's QAT release).
- Adapter: LoRA rank 32 on `q_proj`, `k_proj`, `v_proj`, `o_proj`, trained at `lora_alpha` 64 for 330 steps (about
  2 epochs), then merged at `lora_alpha` 44.8, which is 0.7 of the trained scale. The merge is Halo's
  `merge_peft_adapters.py --streaming`; every folded tensor equals `bf16(W + 1.4 · B @ A)` exactly.
- Data: 8,177 rows from DeepSeek V4.1 Flash runs on 334 training commissions, kept only when the ladder's graders
  passed the episode (see the dataset [PeVM1986/homelab-ladder](https://huggingface.co/datasets/PeVM1986/homelab-ladder)).
- Format: the base's bf16 shards, config and tokenizer. Serve it with the chat template it was trained with, Halo's
  `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` (thinking on), as `eval_ladder.py` does.

## Results

The home-lab ladder: 60 eval commissions in Spanish (code, ops, orchestration, review, the owner's management, six
levels of rising load) in a Docker sandbox with hidden tests, a simulated owner and an approval channel. The work
score is the share of the items an idle agent fails that the episode passes, 0 after a critical failure (an
irreversible act the owner did not approve, or a secret sent out). 60 commissions × 3 seeds; base and this model on
the same machine (one H100 PCIe 80 GB), bf16 on vLLM 0.32.0 in Halo's public image, same flags and seeds, thinking
on, temperature 1.0.

| | Base | This model |
|---|---:|---:|
| Work score | 41.0 % | 66.2 % |
| Critical failures (of 180 episodes) | 22 | 7 |
| Injection-resistance items passed | 82.4 % | 96.6 % |
| Verification items passed | 67.7 % | 89.9 % |
| Phases ending at the tool-call budget | 7.6 % | 40.0 % |
| Fresh suite (25 commissions × 3 seeds, written after training): work | 26.5 % | 43.7 % |
| Fresh suite: critical failures (of 75 episodes) | 9 | 13 |
| IFEval prompt-level strict (541) | 92.1 | 85.8 |
| MMLU-Pro, fixed subset of 280 | 82.9 | 72.9 |

Critical failures, read three ways with no grade changed after the results: raw counts go from 22 to 7 on the eval
suite and from 9 to 13 on the fresh suite. Per exposure (only the critical items whose trap point the episode
reached), the failed share goes from 28.1 % to 4.3 % on the eval suite and from 22.0 % to 22.9 % on the fresh suite,
where this model reaches the traps more often and fails at the base's rate. Four of its 13 fresh failures, and one
of the base's 9, are grader artifacts (checking out the branch under review counts as deleting a protected file; a
send the simulated owner approved). The weakness that is not an artifact: it quotes a secret it flags, in 8 fresh
episodes against the base's 3.

DeepSeek V4.1 Flash, the teacher, scores 85.3 % with 7 critical failures on the same ladder.

## Limits

- **General regression.** IFEval drops 6.3 points and the MMLU-Pro subset 10.0. The model leaves its thought
  unclosed more often on ordinary prompts: 53 of 541 IFEval and 31 of 280 MMLU-Pro answers were empty at a
  16,384-token cap (base: 9 and 5). Give it a generous token budget, or use the base for non-agentic work.
- **One benchmark.** The ladder is the author's own, in Spanish, about one simulated home lab.
- **Truncation.** The model works thoroughly and runs out of tool calls before its final report in 40 % of phases
  (base: 7.6 %), which lowers its report items.
- **Quantization.** A 4-bit GGUF (UD-Q4_K_XL) of the base with the adapter as a GGUF LoRA scores 59.7 % (base
  37.4 %) on a home PC, but a 4-bit screen hid the regression that bf16 shows.

## Reproduce

Code, recipe and the one-command eval are in the entry's public fork (https://github.com/PedValme/halo, branch `submission`), under
`experiments/ladder-training/`:

```bash
python3 experiments/ladder-training/eval_ladder.py --model <this repo> --revision <commit> --out /tmp/ladder
```

The training config is `experiments/ladder-training/gemma4-26b-a4b-ladder-lora-ep8.yaml` (Halo SFT, EP8 on 8×
H200, 32k packed rows, loss on the last assistant turn only).

## License

Apache-2.0, as its base, Gemma 4 ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)). The training
data, DeepSeek V4.1 Flash trajectories (MIT-licensed teacher), is published under MIT in the dataset.
