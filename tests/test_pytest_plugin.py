"""Tests for the judge_check pytest plugin, run via the pytester fixture."""

import os
import shutil

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def _copy_fixture(pytester, name):
    dest = pytester.path / name
    shutil.copy(os.path.join(FIXTURES, name), dest)
    return dest


def test_plugin_is_importable_and_registered():
    # The plugin module imports and exposes the fixture + option hook.
    from judge_check import pytest_plugin

    assert hasattr(pytest_plugin, "judge_check_guard")
    assert hasattr(pytest_plugin, "pytest_addoption")


def test_guard_passes_for_good_judge(pytester):
    _copy_fixture(pytester, "good_judge.jsonl")
    pytester.makeini(
        """
        [pytest]
        judge_check_outputs = good_judge.jsonl
        judge_check_fail_under = 0.7
        """
    )
    pytester.makepyfile(
        """
        def test_judge(judge_check_guard):
            report = judge_check_guard()
            assert report.passed
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1)


def test_guard_fails_ci_for_biased_judge(pytester):
    _copy_fixture(pytester, "biased_judge.jsonl")
    pytester.makeini(
        """
        [pytest]
        judge_check_outputs = biased_judge.jsonl
        judge_check_fail_under = 0.7
        """
    )
    pytester.makepyfile(
        """
        def test_judge(judge_check_guard):
            judge_check_guard()
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*failed the reliability sanity-check*"])


def test_guard_skips_when_unconfigured(pytester):
    pytester.makepyfile(
        """
        def test_judge(judge_check_guard):
            judge_check_guard()
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=1)


def test_command_line_option_overrides_ini(pytester):
    _copy_fixture(pytester, "good_judge.jsonl")
    pytester.makepyfile(
        """
        def test_judge(judge_check_guard):
            assert judge_check_guard().passed
        """
    )
    result = pytester.runpytest(
        "--judge-check-outputs", "good_judge.jsonl",
    )
    result.assert_outcomes(passed=1)
