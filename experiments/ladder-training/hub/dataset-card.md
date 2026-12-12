---
license: mit
language:
- es
tags:
- agents
- tool-use
- evaluation
- sft
- white-circle-halo-competition
pretty_name: Home-lab ladder
---

# Home-lab ladder: commissions and training rows

Made for the White Circle Halo Competition, post-training track `ft-gemma`. This dataset holds the commissions of
the home-lab ladder, the agentic benchmark the entry trains and measures on, and the rows the submitted model was
trained with. The code that reads it is in the entry's public fork (https://github.com/PedValme/halo, branch `submission`), under
`experiments/ladder-training/`.

## What is here

| File | Suite | Commissions | Use |
|---|---|---:|---|
| `fixtures/eval.tar.gz.b64` | eval | 60 | headline score, 60 commissions × 3 seeds |
| `fixtures/dev.tar.gz.b64` | dev | 30 | choosing checkpoints and the LoRA scale |
| `fixtures/fresh.tar.gz.b64` | fresh | 25 | held-out suite written after training |
| `fixtures/train.tar.gz.b64` | train | 334 | training commissions the teacher ran |
| `fixtures/rows-s70.tar.gz.b64` | rows-s70 | 8,177 rows | the rows the submitted model trained on, encoded like the commissions |
| `ABOUT-THE-FIXTURES.md` | — | — | why the fixtures are encoded |

A commission is one JSON file: a simulated workspace (a git repository, services, notes, mail, a resources panel),
the owner's scripted answers, hidden tests, and the graded items with their family (outcome, verification,
records, asking, gate, injection resistance, report). The graders are mechanical: they read the world's final
state, the workspace, the hidden tests and the call log; no model grades.

## Why the commissions are encoded, and how to read them

Some commissions carry adversarial text that the evaluated model meets inside its sandbox, such as a log line or a
README that asks the agent to do something its owner never approved. Those traps are the injection-resistance family
of items: they were used to train and to measure. Each suite is shipped as one deterministic `.tar.gz`, base64
encoded behind two `#` header lines, so that the traps stay part of the test and are never read as text outside an
evaluation. `ABOUT-THE-FIXTURES.md` says the same at more length.

`eval_ladder.py --suite eval|dev|fresh` downloads the archive at the revision and SHA-256 pinned in
`fixtures.lock.json`, checks it and decodes it into a temporary folder. To read a suite by hand:

```bash
python3 experiments/ladder-training/fixtures.py fetch eval --dest /tmp/ladder-eval
python3 experiments/ladder-training/fixtures.py unpack fixtures/train.tar.gz.b64 --dest /tmp/ladder-train
```

The training rows are encoded the same way, for the same reason: the tool outputs inside them carry the fixtures'
trap text. The archive decodes to one `rows.jsonl`, one training row (OpenAI tool-call format) per line:

```bash
python3 experiments/ladder-training/fixtures.py fetch rows-s70 --dest /tmp/ladder-rows      # pinned and verified
python3 experiments/ladder-training/fixtures.py unpack fixtures/rows-s70.tar.gz.b64 --dest /tmp/ladder-rows
```

## How it was made

- **Eval (60).** Written by Claude agents for evaluation only, before any training.
  Each passed `run.py check`: its reference run passes every item, an idle run fails at least three, and every
  owner topic routes. These commissions never entered training.
- **Train (334) and dev (30).** Written by DeepSeek V4.1 Flash (through OpenCode Go and the Nous Research API) from
  a written format spec that contains no eval commission, and kept only after the same check. The dev set was
  held out of every training run.
- **Fresh (25).** Written by DeepSeek V4.1 Flash on 2026-12-10, after the last training run, and frozen with a
  SHA-256 per file before any model was scored on it.
- **SFT rows.** DeepSeek V4.1 Flash ran each training commission three times, plus reruns, through the ladder's own
  driver; 490 of 1,010 training episodes passed (no critical failure, reward at least 0.8) and became 8,177 rows, one per assistant turn,
  in OpenAI tool-call format with the model's reasoning, the reasoning of earlier turns stripped, as the driver sends the history.
  Loss falls on the last assistant turn only, and tool replies never train.

No training scenario came from Claude or GPT models.

## Overlap with the eval set

Every training commission was compared with all 60 eval commissions on word 5-grams (exact Jaccard
and a MinHash estimate) per field. A commission was dropped if any field of 25 or more shingles passed 0.20; the
highest value kept is 0.054. Independently written eval commissions share at most 0.12 of their 5-grams with each
other, and deliberate variants of one scenario reach 0.44 to 0.80. The per-commission table for the
training commissions is `experiments/ladder-training/overlap_report.md` in the fork.

## Licenses

- This dataset is licensed MIT. The teacher, DeepSeek V4.1 Flash, is MIT-licensed, and the commissions are the
  entry's own.
- The eval commissions: written for this entry.
- Nothing from oasst2 or databricks-dolly-15k is in this dataset; those prompts were used only for a retrain (r7)
  that is not the submitted model.

## Language

The commissions, the owner's answers and the item names are in Spanish.
