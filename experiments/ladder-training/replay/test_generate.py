import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402


def rec(**kw):
    base = {"id": "x", "prompt": "Why is the sky blue?", "reasoning_content": "t" * 700, "content": "c" * 300,
            "finish_reason": "stop", "usage": {"completion_tokens": 1000}}
    return {**base, **kw}


def test_keeps_good_reply():
    assert generate.keep_reason(rec(), 4000) is None


def test_drops_cut_empty_error_and_long_thought():
    assert generate.keep_reason(rec(finish_reason="length"), 4000) == "cut"
    assert generate.keep_reason(rec(content="  \n"), 4000) == "empty_content"
    assert generate.keep_reason({"id": "x", "error": "URLError"}, 4000) == "error"
    # thought share 700/1000 of 8000 tokens = 5600 > 4000
    assert generate.keep_reason(rec(usage={"completion_tokens": 8000}), 4000) == "long_thought"
    assert generate.keep_reason(rec(usage={"completion_tokens": 5000}), 4000) is None  # 3500


def test_row_format_matches_to_sft():
    row = generate.to_row(rec(content=" answer \n", reasoning_content=" thinking "))
    assert row == {"messages": [{"role": "user", "content": "Why is the sky blue?"},
                                {"role": "assistant", "content": "answer", "reasoning_content": "thinking"}],
                   "tools": "[]"}
    assert json.loads(row["tools"]) == []
    assert "tool_calls" not in row["messages"][1]


def test_filter_end_to_end_latest_retry_wins(tmp_path):
    raw = tmp_path / "raw.jsonl"
    lines = [rec(id="a", finish_reason="length"), rec(id="a"), rec(id="b", content=""), rec(id="c")]
    raw.write_text("\n".join(json.dumps(r) for r in lines))
    out = tmp_path / "rows.jsonl"

    class A:
        pass
    a = A()
    a.raw, a.out, a.max_thought_tokens = raw, out, 4000
    generate.filter_rows(a)
    assert len(out.read_text().splitlines()) == 2
