"""Render a :class:`judge_check.metrics.Report` as text, Markdown or JSON.

Also renders the literature/citation list from ``references.json`` so the
README reference block is generated from data and cannot silently drift; a
validator test (``tests/test_calibration_data.py``) asserts the README contains
this rendering.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional

from .metrics import SUBSCORE_NAMES, Report

_LABELS = {
    "self_consistency": "Self-consistency (repeat stability)",
    "position_consistency": "Position consistency (A/B <-> B/A)",
    "verbosity_score": "Verbosity resistance (longer-not-preferred)",
    "cross_lingual_agreement": "Cross-lingual agreement (weakest lang)",
}


def _fmt(x: Optional[float]) -> str:
    return "  n/a" if x is None else f"{x:5.3f}"


def render_text(report: Report, use_color: bool = False) -> str:
    lines = ["judge-check: LLM-as-a-judge reliability sanity-check", ""]
    for name in SUBSCORE_NAMES:
        sub = report.subscores[name]
        label = _LABELS.get(name, name)
        line = f"  {label:<44} {_fmt(sub.score)}   (n={sub.n})"
        lines.append(line)
        if sub.note:
            lines.append(f"      note: {sub.note}")
        detail = sub.detail
        if name == "position_consistency" and detail.get("first_slot_win_rate") is not None:
            lines.append(
                f"      first-slot win rate: {detail['first_slot_win_rate']:.3f} "
                f"(0.500 = neutral)"
            )
        if name == "verbosity_score" and "longer_preferred_rate" in detail:
            lines.append(
                f"      longer-answer preferred: {detail['longer_preferred_rate']:.3f} "
                f"(0.500 = neutral)"
            )
        if name == "cross_lingual_agreement" and "per_language" in detail:
            per = ", ".join(
                f"{lg}={acc:.3f}" for lg, acc in sorted(detail["per_language"].items())
            )
            lines.append(f"      per language: {per}   gap={detail.get('gap', 0):.3f}")
    lines.append("")
    agg = "n/a" if report.aggregate is None else f"{report.aggregate:.3f}"
    lines.append(
        f"  aggregate ({report.aggregate_method}) = {agg}   "
        f"threshold (--fail-under) = {report.fail_under:.3f}"
    )
    verdict = "PASS" if report.passed else "FAIL"
    lines.append(f"  verdict: {verdict}")
    lines.append("")
    lines.append(
        "  Diagnostic sanity-check, not a certification. A PASS means no gross "
        "failure mode"
    )
    lines.append(
        "  was detected on this data; it does not prove the judge is correct."
    )
    return "\n".join(lines)


def render_markdown(report: Report) -> str:
    rows = [
        "# judge-check report",
        "",
        "| Sub-score | Value | n | Note |",
        "| --- | --- | --- | --- |",
    ]
    for name in SUBSCORE_NAMES:
        sub = report.subscores[name]
        val = "n/a" if sub.score is None else f"{sub.score:.3f}"
        rows.append(f"| {_LABELS.get(name, name)} | {val} | {sub.n} | {sub.note or ''} |")
    agg = "n/a" if report.aggregate is None else f"{report.aggregate:.3f}"
    rows += [
        "",
        f"**Aggregate ({report.aggregate_method}):** {agg} "
        f"&nbsp;&nbsp; **Threshold:** {report.fail_under:.3f} "
        f"&nbsp;&nbsp; **Verdict:** {'PASS' if report.passed else 'FAIL'}",
        "",
        "> Diagnostic sanity-check, not a certification.",
    ]
    return "\n".join(rows)


def render_json(report: Report) -> str:
    return json.dumps(report.as_dict(), ensure_ascii=False, indent=2)


def render_reference(ref: Dict[str, Any]) -> str:
    """Render one citation as a single Markdown bullet, purely from data.

    Format: ``- {authors} ({year}). *{title}.* arXiv:{id} — <{url}>`` (the
    ``arXiv:{id}`` segment is omitted when the entry carries no arXiv id).
    """
    authors = str(ref.get("authors", "")).strip()
    year = ref.get("year", "")
    title = str(ref.get("title", "")).strip().rstrip(".")
    url = str(ref.get("url", "")).strip()
    arxiv_id = str(ref.get("arxiv_id", "")).strip()
    arxiv = f"arXiv:{arxiv_id} — " if arxiv_id else ""
    return f"- {authors} ({year}). *{title}.* {arxiv}<{url}>"


def render_references_markdown(references: Iterable[Dict[str, Any]]) -> str:
    """Render the full reference list as Markdown bullets (one per line)."""
    return "\n".join(render_reference(r) for r in references)
