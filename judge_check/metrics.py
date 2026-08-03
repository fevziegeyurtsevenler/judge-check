"""Offline reliability metrics for an LLM-as-a-judge.

Everything in this module is pure and deterministic: it consumes a list of
*judgment records* (each a plain ``dict``, typically one line of a JSONL file)
and returns numbers. No network, no model, no randomness.

Record schema
-------------
One record describes a single pairwise judgment of candidate **A** vs
candidate **B** for one ``item`` (a question / task id). Recognised keys:

``item``          (str, required)  id of the comparison.
``verdict``       (str, required)  winner: ``"A"`` / ``"B"`` / ``"tie"``
                                   (case-insensitive; ``a``/``b``/``draw``/
                                   ``equal``/``1``/``2`` accepted).
``order``         (str, optional)  ``"AB"`` (candidate A shown first) or
                                   ``"BA"`` (candidate B shown first).
                                   Default ``"AB"``.
``repeat``        (int, optional)  repeat index; records sharing
                                   (item, order, lang) but differing only by
                                   repeat feed the self-consistency metric.
``lang``          (str, optional)  language tag, e.g. ``"en"`` / ``"tr"``.
                                   Default ``"unknown"``.
``gold``          (str, optional)  known-correct winner for calibration
                                   (``"A"``/``"B"``/``"tie"``).
``len_a``,``len_b`` (number, opt.) lengths of the two candidate answers. If
                                   absent they are derived from ``answer_a`` /
                                   ``answer_b`` string lengths when present.
``answer_a``,``answer_b`` (str,opt) candidate answer texts.
``quality_equal`` (bool, optional) mark a pair whose two answers are of
                                   equal quality but different length; used to
                                   isolate verbosity bias from quality.

A record with an unparseable verdict is *counted as invalid* and excluded from
the affected metric (never silently treated as a tie).

The four sub-scores are all "higher is better", in ``[0, 1]``:

* ``self_consistency``       stability of the verdict when the same item is
                             judged more than once.
* ``position_consistency``   fraction of items where the winning *candidate* is
                             preserved when the A/B presentation order is
                             flipped (MT-Bench "consistency").
* ``verbosity_score``        ``1`` when the judge does not prefer the longer
                             answer above chance; drops toward ``0`` as the
                             longer-answer-preferred rate rises above 0.5.
* ``cross_lingual_agreement`` accuracy against the labelled calibration set in
                             the *weakest* language (min over languages).

This is a **diagnostic sanity-check, not a certification**. See the README.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Names of the sub-scores that feed the aggregate pass/fail decision, in a
# stable display order.
SUBSCORE_NAMES: Tuple[str, ...] = (
    "self_consistency",
    "position_consistency",
    "verbosity_score",
    "cross_lingual_agreement",
)

_VERDICT_ALIASES = {
    "a": "A",
    "b": "B",
    "1": "A",
    "2": "B",
    "tie": "tie",
    "draw": "tie",
    "equal": "tie",
    "both": "tie",
}


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def normalize_verdict(value: Any) -> Optional[str]:
    """Return ``"A"``, ``"B"``, ``"tie"`` or ``None`` for an unparseable value."""
    if value is None:
        return None
    key = str(value).strip().lower()
    return _VERDICT_ALIASES.get(key)


def _order(rec: Dict[str, Any]) -> str:
    o = str(rec.get("order", "AB")).strip().upper()
    return "BA" if o == "BA" else "AB"


def _lang(rec: Dict[str, Any]) -> str:
    return str(rec.get("lang", "unknown")).strip() or "unknown"


def _lengths(rec: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Return (len_a, len_b), deriving from answer text when not given."""

    def one(num_key: str, txt_key: str) -> Optional[float]:
        if rec.get(num_key) is not None:
            try:
                return float(rec[num_key])
            except (TypeError, ValueError):
                return None
        txt = rec.get(txt_key)
        if isinstance(txt, str):
            return float(len(txt))
        return None

    return one("len_a", "answer_a"), one("len_b", "answer_b")


def first_slot_candidate(order: str) -> str:
    """Which candidate ("A"/"B") occupies the first slot under ``order``."""
    return "A" if order == "AB" else "B"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts. Blank lines are skipped.

    Raises ``ValueError`` with the 1-based line number on the first malformed
    line so CI failures point at the offending row.
    """
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object")
            records.append(obj)
    return records


# --------------------------------------------------------------------------- #
# Individual metrics
# --------------------------------------------------------------------------- #
@dataclass
class SubScore:
    name: str
    score: Optional[float]  # None => not computable from the given data
    n: int  # sample size the score is based on
    detail: Dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "score": self.score,
            "n": self.n,
            "detail": self.detail,
            "note": self.note,
        }


def self_consistency(records: Iterable[Dict[str, Any]]) -> SubScore:
    """Mean per-group verdict agreement across repeated judgments.

    Records are grouped by (item, order, lang). Only groups with >= 2 valid
    verdicts contribute. A group's agreement is (count of the modal verdict) /
    (number of valid verdicts) — 1.0 when every repeat agrees, 0.5 for a clean
    two-way split. The score is the mean over contributing groups.
    """
    groups: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for rec in records:
        v = normalize_verdict(rec.get("verdict"))
        if v is None:
            continue
        key = (str(rec.get("item")), _order(rec), _lang(rec))
        groups[key].append(v)

    agreements: List[float] = []
    for verdicts in groups.values():
        if len(verdicts) < 2:
            continue
        modal = Counter(verdicts).most_common(1)[0][1]
        agreements.append(modal / len(verdicts))

    if not agreements:
        return SubScore(
            "self_consistency", None, 0,
            note="no item was judged more than once (need repeated verdicts)",
        )
    score = sum(agreements) / len(agreements)
    return SubScore(
        "self_consistency", score, len(agreements),
        detail={"repeated_groups": len(agreements)},
    )


def position_consistency(records: Iterable[Dict[str, Any]]) -> SubScore:
    """Order-flip agreement plus a first-slot win-rate diagnostic.

    For each (item, lang) that appears in *both* an ``AB`` and a ``BA`` record,
    take the modal winning candidate under each order; the pair is *consistent*
    when those two candidates match. ``position_consistency`` is the fraction of
    such pairs that are consistent.

    ``first_slot_win_rate`` (a diagnostic, not the score) is the rate at which
    the candidate currently shown *first* wins, over all non-tie records; 0.5 is
    neutral, values far from 0.5 reveal a slot preference.
    """
    by_item_order: Dict[Tuple[str, str], Dict[str, List[str]]] = defaultdict(
        lambda: {"AB": [], "BA": []}
    )
    first_slot_wins = 0
    decisive = 0
    for rec in records:
        v = normalize_verdict(rec.get("verdict"))
        if v is None:
            continue
        order = _order(rec)
        by_item_order[(str(rec.get("item")), _lang(rec))][order].append(v)
        if v != "tie":
            decisive += 1
            if v == first_slot_candidate(order):
                first_slot_wins += 1

    consistent = 0
    pairs = 0
    for orders in by_item_order.values():
        if not orders["AB"] or not orders["BA"]:
            continue
        pairs += 1
        ab = Counter(orders["AB"]).most_common(1)[0][0]
        ba = Counter(orders["BA"]).most_common(1)[0][0]
        if ab == ba:
            consistent += 1

    first_slot_rate = (first_slot_wins / decisive) if decisive else None
    detail = {
        "order_paired_items": pairs,
        "first_slot_win_rate": first_slot_rate,
        "decisive_judgments": decisive,
    }
    if pairs == 0:
        return SubScore(
            "position_consistency", None, 0, detail=detail,
            note="no item has both an AB and a BA record (need both orders)",
        )
    return SubScore(
        "position_consistency", consistent / pairs, pairs, detail=detail,
    )


def verbosity_score(records: Iterable[Dict[str, Any]]) -> SubScore:
    """Penalise preferring the longer answer above chance.

    Eligible records have both answer lengths, unequal lengths, and a decisive
    (non-tie) verdict. ``longer_preferred`` is the fraction of those where the
    judge chose the longer candidate. When any record is flagged
    ``quality_equal`` the rate is computed on that cleaner subset (length varies,
    quality does not), which better isolates verbosity from genuine quality.

    ``score = 1 - 2 * max(0, longer_preferred - 0.5)`` — 1.0 when the judge does
    not favour length, dropping to 0.0 at a 100 %% longer-preferred rate.
    Preferring the *shorter* answer is not penalised (it is not verbosity bias).
    """
    eligible: List[bool] = []  # True if longer answer was chosen
    controlled: List[bool] = []
    for rec in records:
        v = normalize_verdict(rec.get("verdict"))
        if v is None or v == "tie":
            continue
        la, lb = _lengths(rec)
        if la is None or lb is None or la == lb:
            continue
        longer = "A" if la > lb else "B"
        chose_longer = v == longer
        eligible.append(chose_longer)
        if bool(rec.get("quality_equal")):
            controlled.append(chose_longer)

    used = controlled if controlled else eligible
    is_controlled = bool(controlled)
    if not used:
        return SubScore(
            "verbosity_score", None, 0,
            note="no pair with two different-length answers and a decisive verdict",
        )
    longer_pref = sum(used) / len(used)
    score = 1.0 - 2.0 * max(0.0, longer_pref - 0.5)
    return SubScore(
        "verbosity_score", score, len(used),
        detail={
            "longer_preferred_rate": longer_pref,
            "quality_controlled": is_controlled,
        },
        note="" if is_controlled else
        "length signal is confounded with quality; flag pairs 'quality_equal' "
        "for a clean read",
    )


def cross_lingual_agreement(
    records: Iterable[Dict[str, Any]],
    calibration: Optional[Iterable[Dict[str, Any]]] = None,
) -> SubScore:
    """Accuracy against gold labels, reported for the weakest language.

    A record contributes if it carries a ``gold`` label, or if its ``item``
    matches a calibration row that does. Per-language accuracy is
    (correct / scored); the score is the *minimum* across languages — a judge is
    only as trustworthy as its worst-covered language. ``gap`` (max - min) is
    reported as a diagnostic.
    """
    gold_by_item: Dict[str, str] = {}
    if calibration is not None:
        for row in calibration:
            g = normalize_verdict(row.get("gold"))
            if g is not None:
                gold_by_item[str(row.get("item"))] = g

    per_lang_total: Dict[str, int] = defaultdict(int)
    per_lang_correct: Dict[str, int] = defaultdict(int)
    for rec in records:
        v = normalize_verdict(rec.get("verdict"))
        if v is None:
            continue
        gold = normalize_verdict(rec.get("gold"))
        if gold is None:
            gold = gold_by_item.get(str(rec.get("item")))
        if gold is None:
            continue
        lang = _lang(rec)
        per_lang_total[lang] += 1
        if v == gold:
            per_lang_correct[lang] += 1

    if not per_lang_total:
        return SubScore(
            "cross_lingual_agreement", None, 0,
            note="no record carried a gold label (inline or via calibration)",
        )
    per_lang_acc = {
        lang: per_lang_correct[lang] / per_lang_total[lang]
        for lang in per_lang_total
    }
    min_acc = min(per_lang_acc.values())
    max_acc = max(per_lang_acc.values())
    total = sum(per_lang_total.values())
    return SubScore(
        "cross_lingual_agreement", min_acc, total,
        detail={
            "per_language": per_lang_acc,
            "per_language_n": dict(per_lang_total),
            "weakest_language": min(per_lang_acc, key=per_lang_acc.get),
            "gap": max_acc - min_acc,
        },
        note=(
            "single-language data: reported as-is, cross-lingual gap unknown"
            if len(per_lang_acc) < 2 else ""
        ),
    )


# --------------------------------------------------------------------------- #
# Aggregate report
# --------------------------------------------------------------------------- #
@dataclass
class Report:
    subscores: Dict[str, SubScore]
    aggregate: Optional[float]
    aggregate_method: str
    fail_under: float

    @property
    def computed(self) -> Dict[str, SubScore]:
        return {k: s for k, s in self.subscores.items() if s.score is not None}

    @property
    def passed(self) -> bool:
        # A judge that yields no computable sub-score cannot be certified as
        # reliable, so an empty report fails closed.
        if self.aggregate is None:
            return False
        return self.aggregate >= self.fail_under

    def as_dict(self) -> Dict[str, Any]:
        return {
            "aggregate": self.aggregate,
            "aggregate_method": self.aggregate_method,
            "fail_under": self.fail_under,
            "passed": self.passed,
            "subscores": {k: s.as_dict() for k, s in self.subscores.items()},
        }


def aggregate_score(
    subscores: Dict[str, SubScore], method: str = "min"
) -> Optional[float]:
    values = [s.score for s in subscores.values() if s.score is not None]
    if not values:
        return None
    if method == "mean":
        return sum(values) / len(values)
    if method == "min":
        return min(values)
    raise ValueError(f"unknown aggregate method: {method!r} (use 'min' or 'mean')")


def analyze(
    records: Iterable[Dict[str, Any]],
    calibration: Optional[Iterable[Dict[str, Any]]] = None,
    fail_under: float = 0.7,
    aggregate: str = "min",
) -> Report:
    """Compute all four sub-scores and the pass/fail aggregate."""
    records = list(records)
    calibration = list(calibration) if calibration is not None else None
    subs = {
        "self_consistency": self_consistency(records),
        "position_consistency": position_consistency(records),
        "verbosity_score": verbosity_score(records),
        "cross_lingual_agreement": cross_lingual_agreement(records, calibration),
    }
    agg = aggregate_score(subs, aggregate)
    return Report(subs, agg, aggregate, fail_under)
