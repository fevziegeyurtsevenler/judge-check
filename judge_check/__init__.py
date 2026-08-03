"""judge-check: an offline reliability sanity-check for LLM-as-a-judge.

Measures self-consistency, position bias, verbosity bias and cross-lingual
agreement on a JSONL of judge outputs, and can fail CI on a threshold.

This is a *diagnostic sanity-check, not a certification*: it looks for gross,
well-documented failure modes of LLM judges (position bias, verbosity bias,
order inconsistency, cross-lingual degradation). Passing means none of those
were detected on the supplied data — not that the judge is correct.
"""

from __future__ import annotations

from .check import JudgeReliabilityError, assert_judge_reliable
from .data_loader import (
    load_calibration,
    load_calibration_meta,
    load_references,
)
from .metrics import (
    Report,
    SubScore,
    analyze,
    cross_lingual_agreement,
    load_jsonl,
    position_consistency,
    self_consistency,
    verbosity_score,
)
from .report import render_reference, render_references_markdown

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "analyze",
    "Report",
    "SubScore",
    "self_consistency",
    "position_consistency",
    "verbosity_score",
    "cross_lingual_agreement",
    "load_jsonl",
    "assert_judge_reliable",
    "JudgeReliabilityError",
    "load_calibration",
    "load_calibration_meta",
    "load_references",
    "render_reference",
    "render_references_markdown",
]
