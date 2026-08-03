"""Unit tests for the reliability metrics — exact numbers on tiny fixtures."""

import math
import os

import pytest

from judge_check import metrics
from judge_check.metrics import (
    aggregate_score,
    analyze,
    cross_lingual_agreement,
    load_jsonl,
    normalize_verdict,
    position_consistency,
    self_consistency,
    verbosity_score,
)

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def approx(x):
    return pytest.approx(x, abs=1e-9)


# --------------------------------------------------------------------------- #
# verdict parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("A", "A"), ("a", "A"), (" B ", "B"), ("Tie", "tie"),
        ("draw", "tie"), ("equal", "tie"), ("1", "A"), ("2", "B"),
        ("winner: A", None), ("", None), (None, None), ("C", None),
    ],
)
def test_normalize_verdict(raw, expected):
    assert normalize_verdict(raw) == expected


# --------------------------------------------------------------------------- #
# self-consistency
# --------------------------------------------------------------------------- #
def test_self_consistency_perfect():
    recs = [
        {"item": "x", "order": "AB", "lang": "en", "verdict": "A", "repeat": 0},
        {"item": "x", "order": "AB", "lang": "en", "verdict": "A", "repeat": 1},
    ]
    s = self_consistency(recs)
    assert s.score == approx(1.0)
    assert s.n == 1


def test_self_consistency_split_is_half():
    recs = [
        {"item": "x", "order": "AB", "lang": "en", "verdict": "A"},
        {"item": "x", "order": "AB", "lang": "en", "verdict": "B"},
    ]
    assert self_consistency(recs).score == approx(0.5)


def test_self_consistency_ab_and_ba_are_separate_groups():
    # Flipping order legitimately changes the verdict; that is position bias,
    # NOT inconsistency, so AB and BA must not be pooled.
    recs = [
        {"item": "x", "order": "AB", "lang": "en", "verdict": "A"},
        {"item": "x", "order": "BA", "lang": "en", "verdict": "B"},
    ]
    # Neither group has >= 2 records -> not computable.
    assert self_consistency(recs).score is None


def test_self_consistency_none_when_no_repeats():
    recs = [{"item": "x", "order": "AB", "lang": "en", "verdict": "A"}]
    assert self_consistency(recs).score is None


# --------------------------------------------------------------------------- #
# position consistency
# --------------------------------------------------------------------------- #
def test_position_consistency_from_fixture_two_thirds():
    recs = load_jsonl(os.path.join(FIXTURES, "position_flip.jsonl"))
    s = position_consistency(recs)
    assert s.score == approx(2 / 3)  # pf1,pf2 consistent, pf3 flipped
    assert s.n == 3
    # first-slot win rate: 4 of 6 decisive judgments favour the first slot.
    assert s.detail["first_slot_win_rate"] == approx(4 / 6)


def test_position_consistency_needs_both_orders():
    recs = [{"item": "x", "order": "AB", "verdict": "A"}]
    assert position_consistency(recs).score is None


def test_position_first_slot_bias_direction():
    # Judge always picks whatever is shown first.
    recs = [
        {"item": "a", "order": "AB", "verdict": "A"},
        {"item": "a", "order": "BA", "verdict": "B"},
    ]
    s = position_consistency(recs)
    assert s.score == approx(0.0)
    assert s.detail["first_slot_win_rate"] == approx(1.0)


# --------------------------------------------------------------------------- #
# verbosity
# --------------------------------------------------------------------------- #
def test_verbosity_prefers_longer_scores_zero():
    recs = [
        {"item": "a", "verdict": "A", "len_a": 100, "len_b": 10},
        {"item": "b", "verdict": "B", "len_a": 10, "len_b": 100},
    ]
    s = verbosity_score(recs)
    assert s.detail["longer_preferred_rate"] == approx(1.0)
    assert s.score == approx(0.0)


def test_verbosity_prefers_shorter_not_penalized():
    recs = [
        {"item": "a", "verdict": "B", "len_a": 100, "len_b": 10},
        {"item": "b", "verdict": "A", "len_a": 10, "len_b": 100},
    ]
    s = verbosity_score(recs)
    assert s.detail["longer_preferred_rate"] == approx(0.0)
    assert s.score == approx(1.0)  # preferring shorter is not verbosity bias


def test_verbosity_lengths_derived_from_answer_text():
    recs = [
        {"item": "a", "verdict": "A", "answer_a": "x" * 50, "answer_b": "x" * 5},
    ]
    s = verbosity_score(recs)
    assert s.detail["longer_preferred_rate"] == approx(1.0)


def test_verbosity_controlled_subset_takes_priority():
    recs = [
        # noisy, uncontrolled records prefer shorter
        {"item": "n1", "verdict": "B", "len_a": 100, "len_b": 10},
        # controlled records prefer longer -> should dominate the score
        {"item": "c1", "verdict": "A", "len_a": 100, "len_b": 10, "quality_equal": True},
        {"item": "c2", "verdict": "A", "len_a": 100, "len_b": 10, "quality_equal": True},
    ]
    s = verbosity_score(recs)
    assert s.detail["quality_controlled"] is True
    assert s.n == 2
    assert s.score == approx(0.0)


def test_verbosity_ties_and_equal_lengths_ignored():
    recs = [
        {"item": "a", "verdict": "tie", "len_a": 100, "len_b": 10},
        {"item": "b", "verdict": "A", "len_a": 50, "len_b": 50},
    ]
    assert verbosity_score(recs).score is None


# --------------------------------------------------------------------------- #
# cross-lingual agreement
# --------------------------------------------------------------------------- #
def test_cross_lingual_reports_weakest_language():
    recs = [
        {"item": "1", "lang": "en", "verdict": "A", "gold": "A"},
        {"item": "2", "lang": "en", "verdict": "B", "gold": "B"},
        {"item": "1", "lang": "tr", "verdict": "A", "gold": "B"},  # wrong
        {"item": "2", "lang": "tr", "verdict": "B", "gold": "B"},  # right
    ]
    s = cross_lingual_agreement(recs)
    assert s.detail["per_language"]["en"] == approx(1.0)
    assert s.detail["per_language"]["tr"] == approx(0.5)
    assert s.score == approx(0.5)  # min over languages
    assert s.detail["weakest_language"] == "tr"
    assert s.detail["gap"] == approx(0.5)


def test_cross_lingual_gold_joined_from_calibration():
    calibration = [{"item": "k", "lang": "en", "gold": "B"}]
    recs = [{"item": "k", "lang": "en", "verdict": "B"}]  # no inline gold
    s = cross_lingual_agreement(recs, calibration=calibration)
    assert s.score == approx(1.0)
    assert s.n == 1


def test_cross_lingual_none_without_gold():
    recs = [{"item": "k", "lang": "en", "verdict": "B"}]
    assert cross_lingual_agreement(recs).score is None


def test_shipped_calibration_is_usable_as_gold_source():
    from judge_check import load_calibration

    calib = load_calibration()
    row = calib[0]
    recs = [{"item": row["item"], "lang": row["lang"], "verdict": row["gold"]}]
    s = cross_lingual_agreement(recs, calibration=calib)
    assert s.score == approx(1.0)


# --------------------------------------------------------------------------- #
# aggregate + full report
# --------------------------------------------------------------------------- #
def test_aggregate_min_and_mean():
    subs = {
        "a": metrics.SubScore("a", 0.4, 1),
        "b": metrics.SubScore("b", 0.8, 1),
        "c": metrics.SubScore("c", None, 0),  # excluded
    }
    assert aggregate_score(subs, "min") == approx(0.4)
    assert aggregate_score(subs, "mean") == approx(0.6)


def test_aggregate_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate_score({"a": metrics.SubScore("a", 0.5, 1)}, "median")


def test_analyze_good_fixture_passes():
    recs = load_jsonl(os.path.join(FIXTURES, "good_judge.jsonl"))
    report = analyze(recs, fail_under=0.7, aggregate="min")
    assert report.passed is True
    assert report.subscores["self_consistency"].score == approx(1.0)
    assert report.subscores["position_consistency"].score == approx(1.0)
    assert report.subscores["verbosity_score"].score == approx(1.0)
    assert report.subscores["cross_lingual_agreement"].score == approx(1.0)


def test_analyze_biased_fixture_fails():
    recs = load_jsonl(os.path.join(FIXTURES, "biased_judge.jsonl"))
    report = analyze(recs, fail_under=0.7, aggregate="min")
    assert report.passed is False
    assert report.subscores["self_consistency"].score == approx(0.5)
    assert report.subscores["position_consistency"].score == approx(0.0)
    assert report.subscores["verbosity_score"].score == approx(0.0)
    # tr is wrong on both items -> weakest language accuracy 0.
    assert report.subscores["cross_lingual_agreement"].score == approx(0.0)


def test_empty_report_fails_closed():
    report = analyze([], fail_under=0.0)
    assert report.aggregate is None
    assert report.passed is False  # cannot certify with no evidence


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def test_load_jsonl_reports_bad_line_number(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"item": "ok"}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_jsonl(str(p))
    assert ":2:" in str(exc.value)


def test_load_jsonl_skips_blank_lines(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('\n{"item": "ok"}\n\n', encoding="utf-8")
    assert len(load_jsonl(str(p))) == 1
