#!/usr/bin/env python3
"""The ladder's commissions as encoded archives on the Hugging Face Hub, and the loader eval_ladder.py uses.

The commissions are test fixtures for the model under evaluation. Some carry adversarial text that the evaluated
model meets inside its sandbox (the injection-resistance family), so they are shipped encoded rather than as plain
files in the repository: each suite is one deterministic .tar.gz, base64-encoded, behind a short header. The archives
live in a public Hub dataset, pinned in fixtures.lock.json by revision and SHA-256, and need no token.

    python3 fixtures.py pack --out <dir>              # every suite found locally -> <dir>/fixtures/<suite>.tar.gz.b64
                                                      # plus <dir>/README.md, and fixtures.lock.json updated
    python3 fixtures.py fetch eval --dest <dir>       # download, verify and decode one suite (what eval_ladder does)
    python3 fixtures.py unpack <file.b64> --dest <dir>

A suite decodes to L<level>/<id>.json, the layout run.py reads. Standard library only.

The training rows of the submitted model (8,177 rows, DeepSeek V4.1 Flash trajectories whose tool outputs carry the
fixtures' trap text) are shipped the same way as the suite `rows-s70`, which decodes to one file, rows.jsonl:

    python3 fixtures.py pack --out <dir> --suites rows-s70        # reads out/r4/rows.jsonl (not in git)
    python3 fixtures.py fetch rows-s70 --dest <dir>               # or: unpack <file.b64> --dest <dir>
"""
import argparse
import base64
import gzip
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
LOCK = HERE / "fixtures.lock.json"
SUITE_NAMES = ("eval", "dev", "fresh", "train")
ROWS_SUITE = "rows-s70"  # the s70 training rows: one rows.jsonl, not a folder of commissions
ROWS_FILE = "rows.jsonl"
ROWS_LOCAL = HERE / "out" / "r4" / "rows.jsonl"
LOCAL = {  # where each suite lives in a checkout that has the plain files
    "eval": HERE.parent / "homelab-ladder" / "commissions",
    "dev": HERE / "commissions" / "dev",
    "fresh": HERE / "commissions" / "fresh",
    "train": HERE / "commissions" / "train",
}
HEADER = ("# home-lab ladder fixtures, suite {suite}: {n} {unit}, base64 of a .tar.gz.\n"
          "# Test data for the model under evaluation, decoded by fixtures.py; it is not addressed to any reader.\n")
DATASET_README = """\
# Home-lab ladder: commissions

The test fixtures of the home-lab ladder, the agentic benchmark of this entry, and its training commissions.
`eval_ladder.py --suite eval|dev|fresh` downloads the archive of that suite at the revision pinned in
`fixtures.lock.json`, checks its SHA-256 and decodes it; nothing here needs to be opened by hand.

| file | suite | commissions | use |
|---|---|---:|---|
{rows}

Each archive is a `.tar.gz` encoded in base64 behind two `#` header lines; it holds one JSON file per commission
(`L<level>/<id>.json`): the simulated workspace, the owner's scripted answers, hidden tests and the graded items.
Some commissions include adversarial content that the evaluated model meets inside its sandbox (the
injection-resistance family of items): it is part of the test, used to train and to measure, and is encoded so
that it is never read outside an evaluation. To read a suite: `python3 fixtures.py unpack <file> --dest <dir>`.

`fixtures/rows-s70.tar.gz.b64` is the same encoding for the training rows of the submitted model: it decodes to one
`rows.jsonl`, one training row per line (8,177 rows). Its tool outputs carry the fixtures' trap text, which is why
the rows are encoded too. To read it: `python3 fixtures.py unpack fixtures/rows-s70.tar.gz.b64 --dest <dir>`.
"""
USES = {"eval": "headline score (60 commissions x 3 seeds)", "dev": "checkpoint and scale selection",
        "fresh": "held-out suite written after training", "train": "training commissions (teacher trajectories)",
        ROWS_SUITE: "training rows of the submitted model (one JSON row per line)"}


def suite_files(folder):
    """[(L<level>/<name>.json, bytes)] of a suite folder, laid out as L<level>/*.json or <kind>/*.json."""
    folder = Path(folder)
    found = sorted(folder.glob("L*/*.json")) or sorted(folder.glob("*/*.json"))
    out = {}
    for path in found:
        data = path.read_bytes()
        level = json.loads(data)["level"]
        arc = "L%d/%s" % (int(level), path.name)
        if arc in out:
            raise SystemExit("two commissions map to %s in %s" % (arc, folder))
        out[arc] = data
    return sorted(out.items())


def pack(files, suite, unit="commissions"):
    """Deterministic: the same files give the same bytes (sorted, mtime 0, no owner names, gzip without a name)."""
    raw = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name, data in files:
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))
    body = base64.encodebytes(raw.getvalue()).decode("ascii")
    return (HEADER.format(suite=suite, n=len(files), unit=unit) + body).encode("ascii")


def decode(blob):
    """The .tar.gz bytes behind the header."""
    lines = blob.decode("ascii").splitlines()
    return base64.b64decode("".join(x for x in lines if not x.startswith("#")), validate=True)


def unpack(blob, dest):
    """Decode into dest; only regular files under L<level>/, or the rows file, are accepted. Returns the number of
    files (the rows suite is one file)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(fileobj=io.BytesIO(decode(blob)), mode="r:gz") as tar:
        for m in tar.getmembers():
            p = PurePosixPath(m.name)
            rows = m.name == ROWS_FILE
            if (not m.isfile() or p.is_absolute() or ".." in p.parts
                    or not (rows or (len(p.parts) == 2 and p.parts[0].startswith("L") and p.suffix == ".json"))):
                raise SystemExit("unexpected entry in the fixtures archive: %r" % m.name)
            if rows:
                (dest / ROWS_FILE).write_bytes(tar.extractfile(m).read())
            else:
                (dest / p.parts[0]).mkdir(exist_ok=True)
                (dest / p.parts[0] / p.parts[1]).write_bytes(tar.extractfile(m).read())
            n += 1
    return n


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def load_lock(path=LOCK):
    return json.loads(Path(path).read_text())


def hub_url(repo, revision, filename):
    return "https://huggingface.co/datasets/%s/resolve/%s/%s" % (repo, revision, filename)


def fetch(suite, dest, lock=None, opener=urllib.request.urlopen):
    """Download the suite at the pinned revision (public, no token), verify its SHA-256 and decode it into dest."""
    lock = lock or load_lock()
    entry = lock.get("suites", {}).get(suite)
    if not entry:
        raise SystemExit("suite %r is not in %s" % (suite, LOCK.name))
    if not lock.get("repo") or not lock.get("revision"):
        raise SystemExit("%s has no pinned dataset revision yet: the fixtures are not published" % LOCK.name)
    url = hub_url(lock["repo"], lock["revision"], entry["file"])
    with opener(url, timeout=120) as r:
        blob = r.read()
    got = sha256(blob)
    if got != entry["sha256"]:
        raise SystemExit("%s: SHA-256 %s, the lock pins %s; refusing to run on it" % (url, got, entry["sha256"]))
    n = unpack(blob, dest)
    if "rows" in entry:
        n = sum(1 for line in (Path(dest) / ROWS_FILE).read_bytes().splitlines() if line.strip())
        if n != entry["rows"]:
            raise SystemExit("%s decoded %d rows, the lock says %d" % (url, n, entry["rows"]))
    elif n != entry["commissions"]:
        raise SystemExit("%s decoded %d commissions, the lock says %d" % (url, n, entry["commissions"]))
    return Path(dest)


def has_commissions(folder):
    return Path(folder).is_dir() and any(Path(folder).glob("*/*.json"))


def cmd_pack(o):
    out = Path(o.out).resolve()
    (out / "fixtures").mkdir(parents=True, exist_ok=True)
    lock = load_lock() if LOCK.exists() else {"repo": None, "revision": None, "suites": {}}
    rows = []
    for suite in o.suites:
        if suite == ROWS_SUITE:
            if not ROWS_LOCAL.is_file():
                print("skip %s: no rows file at %s" % (suite, ROWS_LOCAL))
                continue
            data = ROWS_LOCAL.read_bytes()
            files, count, key, unit = [(ROWS_FILE, data)], sum(1 for x in data.splitlines() if x.strip()), "rows", "rows"
        else:
            if not has_commissions(LOCAL[suite]):
                print("skip %s: no commissions in %s" % (suite, LOCAL[suite]))
                continue
            files = suite_files(LOCAL[suite])
            count, key, unit = len(files), "commissions", "commissions"
        blob = pack(files, suite, unit)
        name = "fixtures/%s.tar.gz.b64" % suite
        (out / name).write_bytes(blob)
        old = lock["suites"].get(suite, {}).get("sha256")
        lock["suites"][suite] = {"file": name, "sha256": sha256(blob), key: count}
        if old and old != lock["suites"][suite]["sha256"]:
            lock["revision"] = None  # the published revision no longer holds these bytes
        rows.append("| `%s` | %s | %d | %s |" % (name, suite, count, USES[suite]))
        print("%s: %d %s, %d bytes, sha256 %s" % (name, count, unit, len(blob), lock["suites"][suite]["sha256"]))
    (out / "README.md").write_text(DATASET_README.format(rows="\n".join(rows)))
    if o.repo:
        lock["repo"] = o.repo
    if not o.dry_run:
        LOCK.write_text(json.dumps(lock, indent=1) + "\n")
        print("wrote %s (revision %s: set it to the dataset commit after the upload)" % (LOCK, lock["revision"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--out", required=True, help="folder for fixtures/*.tar.gz.b64 and the dataset README")
    a.add_argument("--suites", nargs="+", default=list(SUITE_NAMES), choices=SUITE_NAMES + (ROWS_SUITE,))
    a.add_argument("--repo", help="the Hub dataset id to record in the lock")
    a.add_argument("--dry-run", action="store_true", help="write the archives, leave fixtures.lock.json alone")
    f = sub.add_parser("fetch")
    f.add_argument("suite", choices=SUITE_NAMES + (ROWS_SUITE,))
    f.add_argument("--dest", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("file")
    u.add_argument("--dest", required=True)
    o = p.parse_args(argv)
    if o.cmd == "pack":
        cmd_pack(o)
    elif o.cmd == "fetch":
        print(fetch(o.suite, o.dest))
    else:
        print("%d commissions in %s" % (unpack(Path(o.file).read_bytes(), o.dest), o.dest))


if __name__ == "__main__":
    sys.exit(main())
