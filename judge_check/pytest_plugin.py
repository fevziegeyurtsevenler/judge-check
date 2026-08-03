"""pytest plugin: fail your test suite when an LLM-as-a-judge is unreliable.

Registered as the ``judge_check`` plugin via the ``pytest11`` entry point, so it
loads automatically once the package is installed.

Two ways to use it
-------------------
1. Config-driven, no test code. Set in ``pytest.ini`` / ``pyproject.toml``::

       [tool.pytest.ini_options]
       judge_check_outputs = "judge_outputs.jsonl"
       judge_check_fail_under = "0.7"
       judge_check_aggregate = "min"          # or "mean"
       judge_check_calibration = "shipped"    # path, "shipped", or "none"

   then depend on the ``judge_check_guard`` fixture (or run the bundled item)::

       def test_judge_is_reliable(judge_check_guard):
           judge_check_guard()   # raises -> test fails if below threshold

2. Explicit, in your own test::

       from judge_check import assert_judge_reliable

       def test_my_judge():
           assert_judge_reliable("judge_outputs.jsonl", fail_under=0.75)
"""

from __future__ import annotations

import pytest

from .check import assert_judge_reliable


def pytest_addoption(parser: "pytest.Parser") -> None:
    group = parser.getgroup("judge_check", "LLM-as-a-judge reliability checks")
    group.addoption(
        "--judge-check-outputs",
        action="store",
        default=None,
        help="judge-output JSONL to sanity-check",
    )
    parser.addini("judge_check_outputs", "judge-output JSONL to sanity-check")
    parser.addini(
        "judge_check_fail_under", "minimum aggregate score to pass (default 0.7)"
    )
    parser.addini(
        "judge_check_aggregate", "aggregate method: 'min' (default) or 'mean'"
    )
    parser.addini(
        "judge_check_calibration",
        "calibration set: 'shipped' (default), a path, or 'none'",
    )


def _config_values(config: "pytest.Config"):
    outputs = config.getoption("--judge-check-outputs") or config.getini(
        "judge_check_outputs"
    )
    fail_under = config.getini("judge_check_fail_under")
    aggregate = config.getini("judge_check_aggregate") or "min"
    calibration = config.getini("judge_check_calibration") or "shipped"
    return {
        "outputs": outputs or None,
        "fail_under": float(fail_under) if fail_under else 0.7,
        "aggregate": aggregate,
        "calibration": None if str(calibration).lower() == "none" else calibration,
    }


@pytest.fixture
def judge_check_guard(request: "pytest.FixtureRequest"):
    """Return a callable that runs the configured reliability check.

    Calling it raises :class:`judge_check.JudgeReliabilityError` (an
    ``AssertionError``) when the judge falls below the threshold, so the host
    test fails. Configuration comes from the ini options / ``--judge-check-outputs``
    but every field can be overridden per call.
    """
    cfg = _config_values(request.config)

    def _run(outputs=None, fail_under=None, aggregate=None, calibration="__cfg__"):
        out = outputs or cfg["outputs"]
        if not out:
            pytest.skip(
                "judge-check: no outputs configured "
                "(set judge_check_outputs or pass outputs=...)"
            )
        return assert_judge_reliable(
            out,
            fail_under=cfg["fail_under"] if fail_under is None else fail_under,
            aggregate=cfg["aggregate"] if aggregate is None else aggregate,
            calibration=(
                cfg["calibration"] if calibration == "__cfg__" else calibration
            ),
        )

    return _run
