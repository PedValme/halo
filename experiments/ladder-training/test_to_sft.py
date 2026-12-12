"""to_sft.py's --served-shape option (plain Python, no network)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_sft  # noqa: E402


def call(i):
    return [{"id": "c%d" % i, "type": "function", "function": {"name": "f", "arguments": "{\"x\": %d}" % i}}]


PHASE = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "do it"},
    {"role": "assistant", "content": "I'll look first.", "reasoning_content": "look", "tool_calls": call(1)},
    {"role": "tool", "tool_call_id": "c1", "content": "r1"},
    {"role": "assistant", "content": "", "tool_calls": call(2)},  # no reasoning
    {"role": "tool", "tool_call_id": "c2", "content": "r2"},
    {"role": "assistant", "content": "Now b.", "reasoning_content": "then b", "tool_calls": call(3)},
    {"role": "tool", "tool_call_id": "c3", "content": "r3"},
    {"role": "assistant", "content": "Done.", "reasoning_content": "report"},
]


def test_clears_text_beside_calls_in_history_and_last_turn():
    rows = to_sft.phase_rows(PHASE, "turn", "strip")
    shaped = [to_sft.served_shape(r) for r in rows]
    kept = [r for r, why in shaped if r is not None]
    assert [why for _, why in shaped] == [None, "no_reasoning", None, None]
    for r in kept:
        for m in r:
            if m["role"] == "assistant" and m.get("tool_calls"):
                assert m["content"] == ""
    assert kept[0][-1] == {"role": "assistant", "content": "", "reasoning_content": "look",
                           "tool_calls": to_sft.clean_message(PHASE[2], True)["tool_calls"]}
    assert kept[-1][-1]["content"] == "Done."  # text with no calls stays
    assert "reasoning_content" not in kept[-1][2]  # history reasoning is still stripped


def test_drops_empty_last_turn_and_leaves_input_untouched():
    empty = PHASE[:2] + [{"role": "assistant", "content": "  ", "reasoning_content": "hm"}]
    rows = to_sft.phase_rows(empty, "turn", "strip")
    assert to_sft.served_shape(rows[0]) == (None, "empty_last")
    row = to_sft.phase_rows(PHASE, "turn", "strip")[0]
    to_sft.served_shape(row)
    assert row[-1]["content"] == "I'll look first."  # the caller's row is not mutated
