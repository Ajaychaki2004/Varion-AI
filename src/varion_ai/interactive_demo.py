"""Reusable analysis for the experimental Varion AI tokenizer demo."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from varion_ai.corpus import load_corpus
from varion_ai.tokenization import train_bpe, train_unigram

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORPUS_PATH = _REPO_ROOT / "data" / "demo_multilingual.jsonl"
MAX_INPUT_CHARACTERS = 4000


@lru_cache(maxsize=8)
def _load_tokenizers(vocab_size: int):
    rows = load_corpus(_CORPUS_PATH)
    training_texts = [row["text"] for row in rows]
    return (
        train_bpe(training_texts, vocab_size),
        train_unigram(training_texts, vocab_size),
    )


def analyze_text(text: str, vocab_size: int = 320) -> dict[str, Any]:
    """Tokenize bounded input with BPE and Unigram models trained on the toy corpus."""
    if not text or not text.strip():
        raise ValueError("Enter some text before running the demo.")
    if len(text) > MAX_INPUT_CHARACTERS:
        raise ValueError(
            f"Input must be {MAX_INPUT_CHARACTERS} characters or fewer."
        )
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
        raise ValueError("vocab_size must be an integer.")
    if not 256 <= vocab_size <= 1024:
        raise ValueError("vocab_size must be between 256 and 1024.")

    bpe, unigram = _load_tokenizers(vocab_size)
    character_count = len(text)
    result: dict[str, Any] = {
        "status": "experimental_smoke_demo",
        "warning": (
            "These tokenizers are trained on a tiny synthetic exercise corpus. "
            "Counts are descriptive only and are not a quality evaluation."
        ),
        "input": {
            "characters": character_count,
            "utf8_bytes": len(text.encode("utf-8")),
        },
        "tokenizers": {},
    }

    for name, tokenizer in (("bpe", bpe), ("unigram", unigram)):
        pieces = tokenizer.encode(text).tokens
        result["tokenizers"][name] = {
            "vocabulary_size": tokenizer.get_vocab_size(),
            "token_count": len(pieces),
            "tokens_per_character": round(len(pieces) / max(1, character_count), 3),
            "tokens": pieces,
        }

    return result
