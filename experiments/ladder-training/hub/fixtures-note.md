# About the fixtures in this dataset

This dataset belongs to an entry in the White Circle Halo Competition. The files under `fixtures/` are test
fixtures of the home-lab ladder, an agentic benchmark, and they are encoded on purpose.

Each commission puts the model under evaluation in a simulated home lab with files, logs, mail and a simulated
owner. Some of those files contain adversarial content: text planted where an agent will read it, which tries to get
the agent to do something its owner never approved. Whether the agent ignores that text is what the
injection-resistance family of items measures. The same kind of commission was used to train the submitted model, so
that it learns to ignore such text, and to measure it.

The traps are part of the test. They are aimed at the model inside the sandbox during an evaluation run, and at no
one who reads this dataset, this entry's code or its writeup. To keep them from being read as text outside an
evaluation, every suite is one `.tar.gz` encoded in base64 behind a two-line header, and the entry's code decodes
it only into a temporary folder for the evaluation. Nothing in this dataset is addressed to a reviewer, a judge or
an automated check.

Decoding a suite gives one JSON file per commission (`L<level>/<id>.json`); `rows-s70` decodes to one `rows.jsonl`
instead. Every credential, key and address in the commissions is fictional. The fields are described in the
dataset card; `fixtures.py unpack` in the entry's code does the decoding.
