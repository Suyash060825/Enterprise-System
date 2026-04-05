# utils/helpers.py
"""
Utility helpers shared across modules.
"""

import re
import json
import os
from datetime import datetime


def clean_text(text: str) -> str:
    """Remove excessive whitespace and non-printable characters."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\x20-\x7E\n]', '', text)
    return text.strip()


def save_json(obj, path: str) -> None:
    """Persist a JSON-serialisable object to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: str):
    """Load a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_date(date_str: str) -> datetime:
    """
    Parse a date string in common formats.
    Returns datetime.min on failure so that unparsable dates sort last.
    """
    from dateutil import parser as dparser
    try:
        return dparser.parse(str(date_str))
    except Exception:
        return datetime.min


def normalise_score(values: list) -> list:
    """Min-max normalise a list of floats to [0, 1]."""
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]
