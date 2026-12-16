"""Loading and preparing the project's synthetic multilingual demo corpus."""

from __future__ import annotations

import json
from pathlib import Path

PILOT_LANGUAGES = ("en", "fa", "ar", "es")


def load_corpus(path: str | Path) -> list[dict[str, str]]:
    """Load validated JSONL rows containing a pilot language and non-empty text."""
    rows: list[dict[str, str]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("language") not in PILOT_LANGUAGES or not row.get("text", "").strip():
                raise ValueError(f"Invalid demo corpus row at line {line_number}")
            rows.append({"language": row["language"], "text": row["text"].strip()})
    if not rows:
        raise ValueError("The demo corpus contains no usable rows")
    return rows
