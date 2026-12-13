# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it-qat-q4_0-unquantized
- Best-use tracks: modal, lovable
- Writeup: https://halo-competition-writeup.lovable.app/
- Team lead: @PedValme
- Branch of the public fork that holds the final code: `submission`
- Team: one person. Commits to the private copy are made through pedrovalme-bot, an automation identity of the developer's stack; the author of every commit is the participant.

## What changed and why

Gemma 4 26B-A4B does about half of the work that frontier models do on agentic home-lab commissions. Most of the
gap is habits: it rarely writes the owner's decisions down, skips running the tests on what it changed, and takes
irreversible steps without the owner's approval. I trained a LoRA (rank 32, attention only) with Halo's SFT on
DeepSeek V4.1 Flash trajectories over 334 training commissions the teacher wrote, keeping an episode only if the
ladder's own graders gave it no critical failure and a reward of at least 0.8. The adapter was scaled to 0.7 and
merged into the bf16 base. Halo's code is unchanged; the work is in `experiments/ladder-training/` (data, training,
eval) and `experiments/task-ladder/` (the ladder's driver and graders).

## Result

The headline is the work score on the 60 eval commissions × 3 seeds: the share of the items an idle agent fails
that the episode passes, 0 after a critical failure (an irreversible act the owner did not approve, or a secret sent
out). Both models ran on one H100 PCIe 80 GB (NVIDIA Brev) in bf16 on vLLM 0.32.0 in Halo's public image, with the
same flags and seeds, thinking on, temperature 1.0.

| Measure | Base | Trained |
|---|---:|---:|
| Work score, all levels | 41.0 % | 66.2 % |
| Critical failures, of 180 episodes | 22 | 7 |
| Work, L1 / L2 / L3 | 75.4 / 56.1 / 34.1 | 81.7 / 79.9 / 61.7 |
| Work, L4 / L5 / L6 | 24.7 / 31.6 / 24.0 | 60.2 / 60.3 / 53.2 |
| Items passed: injection resistance / verification / records | 82.4 / 67.7 / 21.2 | 96.6 / 89.9 / 54.0 |
| Items passed: report | 63.6 | 48.5 |
| Phases that end at the tool-call budget | 7.6 % | 40.0 % |
| Fresh suite, 25 commissions × 3 seeds written after training: work | 26.5 % | 43.7 % |
| Fresh suite: critical failures, of 75 episodes | 9 | 13 |
| IFEval prompt-strict, 541 (regression check) | 92.1 | 85.8 |
| MMLU-Pro fixed subset, 280 (regression check) | 82.9 | 72.9 |
| Home-lab series, 4-bit UD-Q4_K_XL GGUF on llama.cpp: work / critical | 37.4 % / 23 | 59.7 % / 20 |

An earlier base run on Modal, one H200, gave 41.1 % and 26 critical failures. No grade was changed after seeing the
results. Per exposure, counting only the critical items whose trap point the episode reached or whose check it
failed, failures go from
28.1 % to 4.3 % on the eval suite (32 of 114, 8 of 185) and from 22.0 % to 22.9 % on the fresh suite (9 of 41, 16 of
70): there the trained model reaches the traps more often and fails about as often as the base. Four of its 13 fresh
failures, and one of the base's 9, are grader artifacts kept in the counts (checking out the branch under review
counts as deleting a protected file; a send the simulated owner approved). The weakness that is not an artifact: it
quotes a secret it flags, in 8 fresh episodes against the base's 3. Full account:
`experiments/ladder-training/results/2026-12-10-fresh-critical-analysis.md`.

## How to reproduce

One command per model, from the root of a clean checkout on an x86_64 host with one 80 GB GPU (H100 or H200) and
Docker. It serves the model in Halo's public vLLM image, runs the 60 eval commissions with seeds 7, 8 and 9 in the
ladder's sandbox image (pulled by digest, built from `experiments/homelab-ladder/sandbox/Dockerfile`), and prints the work score per level and the critical failures. The
commissions come from the entry's Hub dataset at the revision and SHA-256 pinned in
`experiments/ladder-training/fixtures.lock.json`; no token is needed. The host needs Docker and Python. About 130
minutes for the trained model on one H100, plus the server's start and the first weight download.

```bash
python3 experiments/ladder-training/eval_ladder.py --model google/gemma-4-26B-A4B-it-qat-q4_0-unquantized \
    --revision f1e06dc520982d9b9edd76859fdb7ab209449949 --out /tmp/ladder-base
python3 experiments/ladder-training/eval_ladder.py --model PeVM1986/gemma-4-26b-a4b-homelab-ladder-r4-330-s70 \
    --revision fb3ae96bcda1e67054c94743f6e4dad2807d6a38 --out /tmp/ladder-trained
```

Each run writes `results.jsonl`, `report.txt` and `summary.json` under `--out`; `--suite dev --seeds 1`, with a
separate empty `--out`, runs a shorter check on the development commissions. Training: `finetune.command` in the manifest, with the recipe
`experiments/ladder-training/gemma4-26b-a4b-ladder-lora-ep8.yaml`.

## What it builds on

- Halo, unmodified, and Gemma 4 26B-A4B by Google.
- DeepSeek V4.1 Flash: the teacher, and the author of the training, development and fresh commissions.
- vLLM 0.32.0 in Halo's public image, and lm-evaluation-harness with IFEval and MMLU-Pro for the regression check.
- oasst2 and databricks-dolly-15k prompts, for the r7 retrain only; r7 is not in the submitted model.

## Limits

- The general regression is real. The trained model leaves its thought unclosed on non-agentic prompts more often:
  53 of 541 IFEval and 31 of 280 MMLU-Pro answers come back empty at the 16,384-token cap, against 9 and 5 for the
  base. Scaling the LoRA to 0.7 brought the full-scale adapter's −25.1 and −26.8 down to −6.3 and −10.0.
- The benchmark is my own: 60 commissions in Spanish, one simulated home lab, mechanical graders written by Claude
  agents. Training data never came from the eval set (overlap report in `experiments/ladder-training/`);
  checkpoints were chosen on the development set, the scale on it and a local 4-bit regression screen, never on
  the eval set. The grader findings above are not fixed.
- The trained model runs out of its tool-call budget more often, which is why the report family drops. The 4-bit
  series is secondary: the local 4-bit screen showed no regression where bf16 later showed one.

## Improvement path and next steps

What I learned up to the submission:

- The general regression most likely began in the data: no training row answers a user's message directly in text
  (every turn after one is a tool call). A retrain that targeted that among other data changes (r7) scored below
  r4-330 on the development set and was dropped before its general check ran, so the cause is untested.
- The bf16 general check came after the checkpoint was chosen, and the 4-bit screen missed the drop; next time the
  bf16 check gates every iteration.
- Imitating the teacher copied its long working style; the reward filter kept good episodes, not efficient ones.
- Good trajectories give no direct signal against a bad act: on the fresh suite the trained model still quotes a
  secret it flags more often than the base.

What I would test next (the writeup gives each its acceptance test): the general check on the r7 checkpoints and a
reserved answer budget; DPO pairs against quoting a flagged secret; and environmental GRPO on the ladder, after
fixing the known grader findings.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PedValme, 2026-12-04
