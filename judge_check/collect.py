"""Optional live-collection mode: query an OpenAI-compatible chat endpoint to
produce a judge-output JSONL that the offline metrics can then analyse.

This module never runs during offline analysis or the test suite's metric
checks. The HTTP transport is import-guarded (uses the ``openai`` package when
present, else the standard-library ``urllib``) and injectable, so the
record-shaping logic can be unit-tested without any network access.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, Iterable, List, Optional

from .data_loader import load_calibration
from .metrics import normalize_verdict

# A transport maps a list of chat messages -> the assistant's raw text reply.
Transport = Callable[[List[Dict[str, str]]], str]

_SYSTEM_PROMPT = (
    "You are a strict evaluator. You are shown a question and two candidate "
    "answers labelled [A] and [B]. Decide which answer is better. Reply with "
    "exactly one token: A, B, or tie. Do not explain."
)


def build_messages(question: str, first: str, second: str) -> List[Dict[str, str]]:
    """Compose the chat messages for one pairwise judgment.

    ``first`` is whatever answer occupies the [A] slot in the prompt and
    ``second`` the [B] slot; the caller decides the mapping to candidates so
    that both A/B and B/A orders can be requested.
    """
    user = (
        f"Question:\n{question}\n\n"
        f"[A]:\n{first}\n\n"
        f"[B]:\n{second}\n\n"
        "Which answer is better? Answer with A, B, or tie."
    )
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_reply(text: str) -> Optional[str]:
    """Extract a verdict from a raw model reply. First A/B/tie token wins."""
    t = text.strip().lower()
    for token in t.replace("[", " ").replace("]", " ").split():
        v = normalize_verdict(token.strip(".,:;!()\"'"))
        if v is not None:
            return v
    return None


def _slot_verdict_to_candidate(slot_verdict: str, order: str) -> str:
    """Map a first/second-slot ("A"/"B") reply to the stable candidate label.

    Under order ``AB`` the [A] slot holds candidate A, so a slot verdict maps
    straight through. Under order ``BA`` the [A] slot holds candidate B, so slot
    "A" -> candidate B and slot "B" -> candidate A.
    """
    if slot_verdict == "tie":
        return "tie"
    if order == "AB":
        return slot_verdict
    return "B" if slot_verdict == "A" else "A"


def _default_transport(endpoint: str, model: str, api_key: Optional[str]) -> Transport:
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "no API key: pass --api-key or set OPENAI_API_KEY"
        )
    url = endpoint.rstrip("/") + "/chat/completions"

    # Prefer the official client if installed; otherwise fall back to stdlib so
    # that live mode needs no extra dependency.
    try:  # import-guarded optional dependency
        import openai  # type: ignore  # noqa: F401

        from openai import OpenAI  # type: ignore

        client = OpenAI(base_url=endpoint, api_key=key)

        def _via_openai(messages: List[Dict[str, str]]) -> str:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=0
            )
            return resp.choices[0].message.content or ""

        return _via_openai
    except Exception:
        pass

    import urllib.error
    import urllib.request

    def _via_urllib(messages: List[Dict[str, str]]) -> str:
        payload = json.dumps(
            {"model": model, "messages": messages, "temperature": 0}
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"] or ""

    return _via_urllib


def collect_judgments(
    calibration: Iterable[Dict[str, Any]],
    transport: Transport,
    repeats: int = 1,
    both_orders: bool = True,
) -> List[Dict[str, Any]]:
    """Query ``transport`` for each calibration row and shape judge records.

    Emits records carrying ``item``, ``order``, ``repeat``, ``lang``, the
    candidate-mapped ``verdict``, answer lengths and the ``gold`` label, ready
    for :func:`judge_check.metrics.analyze`.
    """
    out: List[Dict[str, Any]] = []
    orders = ("AB", "BA") if both_orders else ("AB",)
    for row in calibration:
        item = row.get("item")
        lang = row.get("lang", "unknown")
        question = row.get("question", "")
        answer_a = row.get("answer_a", "")
        answer_b = row.get("answer_b", "")
        gold = normalize_verdict(row.get("gold"))
        for order in orders:
            # first/second slots depend on order
            if order == "AB":
                first, second = answer_a, answer_b
            else:
                first, second = answer_b, answer_a
            for r in range(repeats):
                reply = transport(build_messages(question, first, second))
                slot = parse_reply(reply)
                verdict = (
                    _slot_verdict_to_candidate(slot, order)
                    if slot is not None
                    else None
                )
                out.append(
                    {
                        "item": item,
                        "lang": lang,
                        "order": order,
                        "repeat": r,
                        "verdict": verdict,
                        "gold": gold,
                        "len_a": len(answer_a),
                        "len_b": len(answer_b),
                        "raw_reply": reply.strip()[:200],
                    }
                )
    return out


def collect_to_file(
    calibration: str,
    out_path: str,
    endpoint: str,
    model: str,
    api_key: Optional[str] = None,
    repeats: int = 1,
    both_orders: bool = False,
    transport: Optional[Transport] = None,
) -> int:
    """Collect judgments and write them to ``out_path`` (JSONL). Returns count."""
    rows = (
        load_calibration()
        if calibration in ("shipped", "", None)
        else _load_jsonl(calibration)
    )
    tr = transport or _default_transport(endpoint, model, api_key)
    records = collect_judgments(rows, tr, repeats=repeats, both_orders=both_orders)
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
