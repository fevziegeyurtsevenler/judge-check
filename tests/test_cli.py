"""Tests for the command-line interface and its exit codes."""

import json
import os

import pytest

from judge_check.cli import main

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def good():
    return os.path.join(FIXTURES, "good_judge.jsonl")


def biased():
    return os.path.join(FIXTURES, "biased_judge.jsonl")


def test_good_judge_exits_zero(capsys):
    assert main(["--outputs", good()]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "sanity-check" in out


def test_biased_judge_exits_one(capsys):
    assert main(["--outputs", biased()]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_explicit_analyze_subcommand(capsys):
    assert main(["analyze", "--outputs", good()]) == 0


def test_missing_outputs_is_usage_error(capsys):
    assert main([]) == 2
    assert "outputs is required" in capsys.readouterr().err


def test_unreadable_path_is_usage_error(capsys):
    assert main(["--outputs", "/no/such/file.jsonl"]) == 2
    assert "judge-check:" in capsys.readouterr().err


def test_fail_under_threshold_flips_verdict():
    # good judge scores 1.0 everywhere; an impossible threshold still fails.
    assert main(["--outputs", good(), "--fail-under", "1.5"]) == 1


def test_mean_aggregate_can_pass_where_min_fails(tmp_path):
    # A judge that is perfect on three axes but fails cross-lingual: min == 0
    # (weakest-link fail), mean == 0.75. At threshold 0.3 the two aggregation
    # modes disagree, which is the whole point of exposing both.
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        "\n".join([
            '{"item":"s","lang":"en","order":"AB","repeat":0,"verdict":"A"}',
            '{"item":"s","lang":"en","order":"AB","repeat":1,"verdict":"A"}',
            '{"item":"p","lang":"en","order":"AB","verdict":"A"}',
            '{"item":"p","lang":"en","order":"BA","verdict":"A"}',
            '{"item":"v","lang":"en","order":"AB","verdict":"B","len_a":200,"len_b":10,"quality_equal":true}',
            '{"item":"g","lang":"tr","order":"AB","verdict":"A","gold":"B"}',
        ]) + "\n",
        encoding="utf-8",
    )
    assert main(["--outputs", str(mixed), "--aggregate", "min", "--fail-under", "0.3"]) == 1
    assert main(["--outputs", str(mixed), "--aggregate", "mean", "--fail-under", "0.3"]) == 0


def test_json_format_is_valid_json(capsys):
    main(["--outputs", good(), "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert set(payload["subscores"]) == {
        "self_consistency",
        "position_consistency",
        "verbosity_score",
        "cross_lingual_agreement",
    }


def test_markdown_format(capsys):
    main(["--outputs", good(), "--format", "md"])
    out = capsys.readouterr().out
    assert out.startswith("# judge-check report")
    assert "| Sub-score |" in out


def test_output_file_written(tmp_path, capsys):
    dest = tmp_path / "report.txt"
    rc = main(["--outputs", good(), "--output", str(dest)])
    assert rc == 0
    assert dest.read_text(encoding="utf-8").strip() != ""
    assert "PASS" in capsys.readouterr().err


def test_calibration_none_disables_cross_lingual(capsys):
    # With calibration disabled the good fixture still carries inline gold, so
    # cross-lingual is computed from that. Just assert it runs and passes.
    assert main(["--outputs", good(), "--calibration", "none"]) == 0


def test_references_subcommand(capsys):
    assert main(["references"]) == 0
    out = capsys.readouterr().out
    assert "BabelJudge" in out
    assert "arxiv.org" in out


def test_calibration_subcommand_prints_path(capsys):
    assert main(["calibration"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.endswith("calibration.jsonl")
    assert os.path.exists(out)


def test_bad_jsonl_input_is_usage_error(tmp_path, capsys):
    p = tmp_path / "broken.jsonl"
    p.write_text("this is not json\n", encoding="utf-8")
    assert main(["--outputs", str(p)]) == 2
