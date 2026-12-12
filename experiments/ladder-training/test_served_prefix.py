"""served_prefix.py against the real chat template, with plain jinja2 (no tokenizer, no network)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import served_prefix  # noqa: E402

R = served_prefix.Renderer(served_prefix.TEMPLATE.read_text())
TOOLS = json.dumps([{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string", "description": "Path."}}, "required": ["path"]}}}])


def call(i, path):
    return [{"id": "c%d" % i, "type": "function", "function": {"name": "read_file", "arguments": {"path": path}}}]


HIST = [{"role": "system", "content": "You are an ops agent."}, {"role": "user", "content": "Check the config."},
        {"role": "assistant", "content": "", "tool_calls": call(1, "/a")},
        {"role": "tool", "tool_call_id": "c1", "content": "port=80"}]


def row(*last):
    return {"messages": HIST + list(last), "tools": TOOLS}


def why(r):
    return served_prefix.check_row(R, r)[0]


def test_after_tool_with_reasoning_passes():
    assert why(row({"role": "assistant", "content": "", "reasoning_content": "Next file.",
                    "tool_calls": call(2, "/b")})) is None
    assert why(row({"role": "assistant", "content": "Port is 80.", "reasoning_content": "Done."})) is None


def test_after_tool_without_reasoning_fails():
    assert "not a prefix" in why(row({"role": "assistant", "content": "", "tool_calls": call(2, "/b")}))
    assert "not a prefix" in why(row({"role": "assistant", "content": "Port is 80."}))


def test_last_turn_text_beside_calls_fails():
    assert why(row({"role": "assistant", "content": "Reading b.", "reasoning_content": "x",
                    "tool_calls": call(2, "/b")})) == "last turn has text beside tool calls"


def test_history_serving_never_shows_fails():
    with_text = {"messages": HIST[:2] + [{**HIST[2], "content": "Let me look."}, HIST[3],
                                         {"role": "assistant", "content": "ok", "reasoning_content": "r"}],
                 "tools": TOOLS}
    assert "not a prefix" in why(with_text)
    with_reasoning = {"messages": HIST[:2] + [{**HIST[2], "reasoning_content": "old thought"}, HIST[3],
                                              {"role": "assistant", "content": "ok", "reasoning_content": "r"}],
                      "tools": TOOLS}
    assert "not a prefix" in why(with_reasoning)


def test_replay_rows_single_and_multiturn_pass():
    single = {"messages": [{"role": "user", "content": "Why?"},
                           {"role": "assistant", "content": "Because.", "reasoning_content": "Think."}], "tools": "[]"}
    assert why(single) is None
    multi = []
    for i in range(5):
        multi += [{"role": "user", "content": "Q%d" % i}, {"role": "assistant", "content": "A%d" % i}]
    multi += single["messages"]
    assert why({"messages": multi, "tools": "[]"}) is None
    no_thought = {"messages": [single["messages"][0], {"role": "assistant", "content": "Because."}], "tools": "[]"}
    assert why(no_thought) is None  # after a user turn the served prompt ends at the model marker: it does extend


def test_trained_span_is_the_last_turn():
    r = row({"role": "assistant", "content": "Port is 80.", "reasoning_content": "Done."})
    _, full = served_prefix.check_row(R, r)
    assert full[served_prefix.trained_span_start(full):] == "<|channel>thought\nDone.\n<channel|>Port is 80.<turn|>\n"
    multi = {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
                          {"role": "user", "content": "Why?"},
                          {"role": "assistant", "content": "B", "reasoning_content": "T"}], "tools": "[]"}
    _, full = served_prefix.check_row(R, multi)
    assert full[served_prefix.trained_span_start(full):] == "<|channel>thought\nT\n<channel|>B<turn|>\n"
    trained, total = served_prefix.row_tokens(full, len)
    assert trained == len("<|channel>thought\nT\n<channel|>B<turn|>\n") and total == len(full)


def test_check_rows_lists_failures(tmp_path):
    good = row({"role": "assistant", "content": "", "reasoning_content": "n", "tool_calls": call(2, "/b")})
    bad = row({"role": "assistant", "content": "", "tool_calls": call(2, "/b")})
    data = tmp_path / "rows.jsonl"
    data.write_text("\n".join(json.dumps(x) for x in (good, bad, good)))
    result = served_prefix.check_rows(served_prefix.read_rows(data), R)
    assert [i for i, _ in result["failures"]] == [1]
    assert served_prefix.main([str(data), "--no-tokens"]) == 1
