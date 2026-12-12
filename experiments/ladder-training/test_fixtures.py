"""fixtures.py: deterministic pack, round trip, the loader's checks, and eval_ladder's suite resolution. No network."""
import base64
import contextlib
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ladder  # noqa: E402
import fixtures  # noqa: E402


def commission(cid, level):
    return {"id": cid, "level": level, "phases": ["do it"], "checks": []}


def write_suite(root, layout):
    for rel, level in layout.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(commission(path.stem, level)))
    return root


def test_round_trip_by_kind_layout(tmp_path):
    src = write_suite(tmp_path / "src", {"code/T-L1-a.json": 1, "ops/T-L3-b.json": 3, "review/T-L6-c.json": 6})
    files = fixtures.suite_files(src)
    assert [n for n, _ in files] == ["L1/T-L1-a.json", "L3/T-L3-b.json", "L6/T-L6-c.json"]
    blob = fixtures.pack(files, "dev")
    assert blob.startswith(b"# home-lab ladder fixtures, suite dev: 3 commissions")
    assert b"do it" not in blob  # encoded, not readable as text
    assert fixtures.unpack(blob, tmp_path / "out") == 3
    for name, data in files:
        assert (tmp_path / "out" / name).read_bytes() == data


def test_pack_is_deterministic(tmp_path):
    src = write_suite(tmp_path / "src", {"L2/x.json": 2, "L1/y.json": 1})
    a = fixtures.pack(fixtures.suite_files(src), "eval")
    (src / "L2" / "x.json").touch()  # a newer mtime changes nothing
    assert fixtures.pack(fixtures.suite_files(src), "eval") == a
    assert fixtures.sha256(a) == fixtures.sha256(fixtures.pack(fixtures.suite_files(src), "eval"))


def test_unpack_refuses_unsafe_entries(tmp_path):
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
        info = tarfile.TarInfo("../escape.json")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"{}"))
    blob = b"# header\n" + base64.encodebytes(raw.getvalue())
    with pytest.raises(SystemExit, match="unexpected entry"):
        fixtures.unpack(blob, tmp_path / "out")
    assert not (tmp_path / "escape.json").exists()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def lock_for(blob, n):
    return {"repo": "someone/ladder-fixtures", "revision": "a" * 40,
            "suites": {"eval": {"file": "fixtures/eval.tar.gz.b64", "sha256": fixtures.sha256(blob), "commissions": n}}}


def test_fetch_verifies_and_decodes(tmp_path):
    blob = fixtures.pack(fixtures.suite_files(write_suite(tmp_path / "src", {"L1/a.json": 1, "L2/b.json": 2})), "eval")
    seen = []

    def opener(url, timeout):
        seen.append(url)
        return FakeResponse(blob)

    dest = fixtures.fetch("eval", tmp_path / "dest", lock_for(blob, 2), opener=opener)
    assert seen == ["https://huggingface.co/datasets/someone/ladder-fixtures/resolve/%s/fixtures/eval.tar.gz.b64"
                    % ("a" * 40)]
    assert sorted(p.name for p in dest.glob("L*/*.json")) == ["a.json", "b.json"]


def test_fetch_refuses_a_changed_archive(tmp_path):
    blob = fixtures.pack(fixtures.suite_files(write_suite(tmp_path / "src", {"L1/a.json": 1})), "eval")
    lock = lock_for(blob, 1)
    with pytest.raises(SystemExit, match="SHA-256"):
        fixtures.fetch("eval", tmp_path / "dest", lock, opener=lambda url, timeout: FakeResponse(blob + b"\n"))
    assert not (tmp_path / "dest").exists()


def test_fetch_refuses_an_unpinned_lock(tmp_path):
    lock = {"repo": "someone/ladder-fixtures", "revision": None,
            "suites": {"eval": {"file": "fixtures/eval.tar.gz.b64", "sha256": "0", "commissions": 1}}}
    with pytest.raises(SystemExit, match="no pinned dataset revision"):
        fixtures.fetch("eval", tmp_path / "dest", lock, opener=lambda url, timeout: pytest.fail("no download"))


def test_eval_ladder_resolves_named_suite_from_hub_when_local_is_absent(tmp_path, monkeypatch):
    blob = fixtures.pack(fixtures.suite_files(write_suite(tmp_path / "src", {"L1/a.json": 1})), "fresh")
    lock = {"repo": "someone/ladder-fixtures", "revision": "b" * 40,
            "suites": {"fresh": {"file": "fixtures/fresh.tar.gz.b64", "sha256": fixtures.sha256(blob), "commissions": 1}}}
    monkeypatch.setitem(fixtures.LOCAL, "fresh", tmp_path / "absent")
    monkeypatch.setattr(fixtures, "load_lock", lambda path=None: lock)
    real_fetch = fixtures.fetch
    monkeypatch.setattr(fixtures, "fetch", lambda suite, dest, lk: real_fetch(
        suite, dest, lk, opener=lambda url, timeout: FakeResponse(blob)))
    with contextlib.ExitStack() as stack:
        folder, label = eval_ladder.resolve_suite("fresh", "auto", stack)
        assert [p.name for p in folder.glob("L*/*.json")] == ["a.json"]
        assert label == "someone/ladder-fixtures@%s:fixtures/fresh.tar.gz.b64" % ("b" * 40)
    assert not folder.exists()  # the temporary folder goes with the run


def test_eval_ladder_keeps_local_suite(tmp_path, monkeypatch):
    local = write_suite(tmp_path / "fresh", {"L1/a.json": 1})
    monkeypatch.setitem(fixtures.LOCAL, "fresh", local)
    monkeypatch.setattr(fixtures, "fetch", lambda *a, **k: pytest.fail("no download when the files are here"))
    with contextlib.ExitStack() as stack:
        assert eval_ladder.resolve_suite("fresh", "auto", stack) == (local.resolve(), "fresh")


def test_eval_ladder_refuses_unpinned_sandbox_image():
    with pytest.raises(SystemExit, match="pinned by digest"):
        eval_ladder.resolve_sandbox_image("ghcr.io/someone/ladder-sandbox:1")


ROWS = b'{"messages": [{"role": "tool", "content": "trap text"}]}\n{"messages": []}\n'


def rows_lock(blob, n):
    return {"repo": "someone/ladder-fixtures", "revision": "c" * 40,
            "suites": {"rows-s70": {"file": "fixtures/rows-s70.tar.gz.b64", "sha256": fixtures.sha256(blob), "rows": n}}}


def test_rows_suite_round_trip_and_fetch(tmp_path):
    blob = fixtures.pack([("rows.jsonl", ROWS)], "rows-s70", "rows")
    assert blob.startswith(b"# home-lab ladder fixtures, suite rows-s70: 1 rows")
    assert b"trap text" not in blob  # encoded, not readable as text
    assert fixtures.unpack(blob, tmp_path / "out") == 1
    assert (tmp_path / "out" / "rows.jsonl").read_bytes() == ROWS
    dest = fixtures.fetch("rows-s70", tmp_path / "dest", rows_lock(blob, 2), opener=lambda url, timeout: FakeResponse(blob))
    assert (dest / "rows.jsonl").read_bytes() == ROWS
    with pytest.raises(SystemExit, match="decoded 2 rows, the lock says 3"):
        fixtures.fetch("rows-s70", tmp_path / "d2", rows_lock(blob, 3), opener=lambda url, timeout: FakeResponse(blob))


def test_cmd_pack_rows_suite_writes_lock_entry(tmp_path, monkeypatch):
    rows = tmp_path / "rows.jsonl"
    rows.write_bytes(ROWS)
    monkeypatch.setattr(fixtures, "ROWS_LOCAL", rows)
    monkeypatch.setattr(fixtures, "LOCK", tmp_path / "lock.json")
    fixtures.main(["pack", "--out", str(tmp_path / "o"), "--suites", "rows-s70"])
    entry = json.loads((tmp_path / "lock.json").read_text())["suites"]["rows-s70"]
    blob = (tmp_path / "o" / "fixtures" / "rows-s70.tar.gz.b64").read_bytes()
    assert entry == {"file": "fixtures/rows-s70.tar.gz.b64", "sha256": fixtures.sha256(blob), "rows": 2}
    assert fixtures.unpack(blob, tmp_path / "back") == 1
    assert (tmp_path / "back" / "rows.jsonl").read_bytes() == ROWS


def test_unpack_refuses_a_nested_rows_name(tmp_path):
    blob = fixtures.pack([("x/rows.jsonl", ROWS)], "rows-s70", "rows")
    with pytest.raises(SystemExit, match="unexpected entry"):
        fixtures.unpack(blob, tmp_path / "out")
