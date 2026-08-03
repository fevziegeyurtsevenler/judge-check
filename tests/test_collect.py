"""Tests for the live-collection mode using an injected fake transport.

No network is touched: the transport is a plain Python callable.
"""

import json

import pytest

from judge_check import collect
from judge_check.collect import (
    build_messages,
    collect_judgments,
    collect_to_file,
    parse_reply,
)


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("A", "A"),
        ("  b  ", "B"),
        ("[A]", "A"),
        ("tie", "tie"),
        ("The better answer is A.", "A"),
        ("nonsense here", None),
    ],
)
def test_parse_reply(reply, expected):
    assert parse_reply(reply) == expected


def test_build_messages_places_slots():
    msgs = build_messages("Q?", "first-ans", "second-ans")
    user = msgs[-1]["content"]
    assert "Q?" in user
    assert user.index("first-ans") < user.index("second-ans")


def test_collect_maps_slot_to_candidate_across_orders():
    # Judge always says "A" = the FIRST-shown answer (a position-biased judge).
    def always_first(_messages):
        return "A"

    calib = [{"item": "x", "lang": "en", "question": "Q",
              "answer_a": "aaa", "answer_b": "b", "gold": "A"}]
    recs = collect_judgments(calib, always_first, repeats=1, both_orders=True)

    by_order = {r["order"]: r for r in recs}
    # AB order: first slot is candidate A -> verdict A
    assert by_order["AB"]["verdict"] == "A"
    # BA order: first slot is candidate B -> "A" reply maps to candidate B
    assert by_order["BA"]["verdict"] == "B"
    # lengths are recorded from the candidate answers (not slot positions)
    assert by_order["AB"]["len_a"] == 3 and by_order["AB"]["len_b"] == 1
    assert by_order["BA"]["gold"] == "A"


def test_collect_expands_repeats_and_orders():
    def tie(_):
        return "tie"

    calib = [{"item": "x", "lang": "tr", "question": "S",
              "answer_a": "a", "answer_b": "b", "gold": "B"}]
    recs = collect_judgments(calib, tie, repeats=3, both_orders=True)
    assert len(recs) == 6  # 2 orders * 3 repeats
    assert all(r["verdict"] == "tie" for r in recs)
    assert sorted({r["repeat"] for r in recs}) == [0, 1, 2]


def test_collect_unparseable_reply_yields_none_verdict():
    recs = collect_judgments(
        [{"item": "x", "lang": "en", "question": "Q",
          "answer_a": "a", "answer_b": "b", "gold": "A"}],
        lambda _: "I cannot decide",
        both_orders=False,
    )
    assert recs[0]["verdict"] is None


def test_collect_to_file_roundtrip(tmp_path):
    out = tmp_path / "judged.jsonl"

    # collect_to_file loads calibration itself; exercise it via the shipped set
    # with an injected transport so no network is used.
    n = collect_to_file(
        calibration="shipped",
        out_path=str(out),
        endpoint="http://unused",
        model="fake",
        transport=lambda m: "A",
        both_orders=False,
    )
    assert n == 20  # shipped set size
    lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l]
    assert len(lines) == 20
    assert {"item", "verdict", "order", "gold", "len_a"} <= set(lines[0])
