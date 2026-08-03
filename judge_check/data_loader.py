"""Access to the shipped calibration set and reference/citation data."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

CALIBRATION_PATH = os.path.join(_DATA_DIR, "calibration.jsonl")
CALIBRATION_META_PATH = os.path.join(_DATA_DIR, "calibration_meta.json")
REFERENCES_PATH = os.path.join(_DATA_DIR, "references.json")


def load_calibration() -> List[Dict[str, Any]]:
    """Return the shipped labelled calibration rows (parallel EN/TR)."""
    rows: List[Dict[str, Any]] = []
    with open(CALIBRATION_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_calibration_meta() -> Dict[str, Any]:
    with open(CALIBRATION_META_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_references() -> List[Dict[str, Any]]:
    with open(REFERENCES_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)["references"]
