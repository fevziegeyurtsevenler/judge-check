"""High-level assertion helper, usable from any test framework."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .data_loader import load_calibration
from .metrics import Report, analyze, load_jsonl
from .report import render_text


class JudgeReliabilityError(AssertionError):
    """Raised when a judge fails the reliability threshold."""

    def __init__(self, report: Report):
        self.report = report
        super().__init__(
            "LLM-as-a-judge failed the reliability sanity-check:\n"
            + render_text(report)
        )


def assert_judge_reliable(
    outputs: "str | Iterable[Dict[str, Any]]",
    fail_under: float = 0.7,
    aggregate: str = "min",
    calibration: "Optional[str | Iterable[Dict[str, Any]]]" = "shipped",
) -> Report:
    """Analyse judge outputs and raise :class:`JudgeReliabilityError` on failure.

    Parameters
    ----------
    outputs:
        Path to a JSONL file, or an iterable of record dicts.
    fail_under:
        Minimum acceptable aggregate score (default ``0.7``).
    aggregate:
        ``"min"`` (weakest-link, default) or ``"mean"``.
    calibration:
        ``"shipped"`` (default) uses the bundled calibration set for the
        cross-lingual metric; a path loads a custom JSONL; ``None`` disables it;
        or pass an iterable of rows directly.

    Returns the :class:`Report` on success (also attached to the exception on
    failure) so callers can inspect sub-scores.
    """
    records = _as_records(outputs)
    calib = _resolve_calibration(calibration)
    report = analyze(
        records, calibration=calib, fail_under=fail_under, aggregate=aggregate
    )
    if not report.passed:
        raise JudgeReliabilityError(report)
    return report


def _as_records(src: "str | Iterable[Dict[str, Any]]") -> List[Dict[str, Any]]:
    if isinstance(src, str):
        return load_jsonl(src)
    return list(src)


def _resolve_calibration(
    calibration: "Optional[str | Iterable[Dict[str, Any]]]",
) -> Optional[List[Dict[str, Any]]]:
    if calibration is None:
        return None
    if calibration == "shipped":
        return load_calibration()
    if isinstance(calibration, str):
        return load_jsonl(calibration)
    return list(calibration)
