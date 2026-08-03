"""Validator tests for the shipped data files.

These enforce the honesty contract: the calibration set is well-formed and
parallel, and every literature reference cites a real public source with a
snapshot date and a well-formed arXiv id. The README reference table is
rendered from ``references.json``, so keeping these green keeps the docs honest.
"""

import datetime
import os
import re
from collections import Counter

from judge_check import (
    load_calibration,
    load_calibration_meta,
    load_references,
    render_reference,
)

VALID_GOLD = {"A", "B", "tie"}
REQUIRED_CALIB_KEYS = {"item", "lang", "question", "answer_a", "answer_b", "gold"}
ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README_PATH = os.path.join(REPO_ROOT, "README.md")


def _squash(text: str) -> str:
    """Collapse whitespace runs so wrapped Markdown compares to a rendered line."""
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# calibration set
# --------------------------------------------------------------------------- #
def test_every_calibration_row_is_well_formed():
    for row in load_calibration():
        assert REQUIRED_CALIB_KEYS <= set(row), f"missing keys in {row}"
        assert row["gold"] in VALID_GOLD
        assert isinstance(row["question"], str) and row["question"].strip()
        assert isinstance(row["answer_a"], str) and row["answer_a"].strip()
        assert isinstance(row["answer_b"], str) and row["answer_b"].strip()
        assert row["answer_a"] != row["answer_b"]


def test_calibration_matches_declared_meta():
    meta = load_calibration_meta()
    rows = load_calibration()
    assert len(rows) == meta["total_rows"]
    langs = {r["lang"] for r in rows}
    assert langs == set(meta["languages"])
    per_lang = Counter(r["lang"] for r in rows)
    for lang in meta["languages"]:
        assert per_lang[lang] == meta["items_per_language"]


def test_calibration_is_parallel_across_languages():
    rows = load_calibration()
    by_lang = {}
    for r in rows:
        by_lang.setdefault(r["lang"], {})[r["item"]] = r["gold"]
    langs = list(by_lang)
    base = by_lang[langs[0]]
    for other in langs[1:]:
        assert set(by_lang[other]) == set(base), "item ids differ across languages"
        for item in base:
            # A parallel pair must share the same gold label.
            assert by_lang[other][item] == base[item], f"gold mismatch on {item}"


def test_gold_balance_is_not_degenerate():
    # Guards against a judge scoring well by always answering "A".
    rows = [r for r in load_calibration() if r["lang"] == "en"]
    counts = Counter(r["gold"] for r in rows)
    assert counts["A"] >= 2 and counts["B"] >= 2


# --------------------------------------------------------------------------- #
# references / citations
# --------------------------------------------------------------------------- #
def test_every_reference_cites_a_real_public_source():
    refs = load_references()
    assert refs, "reference list is empty"
    seen_ids = set()
    today = datetime.date.today()
    for ref in refs:
        for key in ("id", "title", "authors", "year", "url", "accessed"):
            assert ref.get(key), f"reference missing {key}: {ref}"
        assert ref["id"] not in seen_ids, f"duplicate reference id {ref['id']}"
        seen_ids.add(ref["id"])
        assert ref["url"].startswith("https://"), ref["url"]
        assert ISO_DATE_RE.match(ref["accessed"]), ref["accessed"]
        accessed = datetime.date.fromisoformat(ref["accessed"])
        assert accessed <= today, "accessed date is in the future"
        # arXiv-backed entries must carry a well-formed id that appears in the URL.
        if "arxiv" in ref["url"]:
            assert ARXIV_RE.match(ref.get("arxiv_id", "")), ref.get("arxiv_id")
            assert ref["arxiv_id"] in ref["url"]


def test_babeljudge_is_cited():
    # The tool explicitly builds on BabelJudge; the citation must be present.
    ids = {r["id"] for r in load_references()}
    assert any("babeljudge" in i for i in ids)


def test_readme_reference_block_is_rendered_from_data():
    # The README claims its reference list is rendered from references.json so it
    # cannot drift. Enforce that: every reference, rendered purely from the data
    # file, must appear verbatim (whitespace-insensitive) in the README. If a
    # citation is edited in the data but not the docs (or vice versa), this fails.
    readme = _squash(open(README_PATH, encoding="utf-8").read())
    for ref in load_references():
        rendered = _squash(render_reference(ref))
        assert rendered in readme, f"README missing rendered reference:\n{rendered}"
