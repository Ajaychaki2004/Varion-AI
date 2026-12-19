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
    """Tokenize bounded input and report whether each tokenizer can reconstruct it."""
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
            "Counts are descriptive only and are not a quality evaluation. "
            "The requested vocabulary size is a training target; the actual "
            "vocabulary can be smaller when the corpus has too few useful pieces."
        ),
        "input": {
            "original_text": text,
            "characters": character_count,
            "utf8_bytes": len(text.encode("utf-8")),
        },
        "requested_vocabulary_size": vocab_size,
        "tokenizers": {},
    }

    for name, tokenizer in (("bpe", bpe), ("unigram", unigram)):
        encoding = tokenizer.encode(text)
        decoded_text = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        actual_vocab_size = tokenizer.get_vocab_size()
        unk_token_id = tokenizer.token_to_id("[UNK]")
        unknown_token_count = (
            encoding.ids.count(unk_token_id) if unk_token_id is not None else 0
        )
        round_trip_matches = decoded_text == text
        result["tokenizers"][name] = {
            "requested_vocabulary_size": vocab_size,
            "vocabulary_size": actual_vocab_size,
            "vocabulary_target_reached": actual_vocab_size >= vocab_size,
            "vocabulary_shortfall": max(0, vocab_size - actual_vocab_size),
            "token_count": len(encoding.ids),
            "tokens_per_character": round(
                len(encoding.ids) / max(1, character_count), 3
            ),
            "tokens": encoding.tokens,
            "token_ids": encoding.ids,
            "unknown_token_count": unknown_token_count,
            "decoded_text": decoded_text,
            "round_trip_matches": round_trip_matches,
            "round_trip_status": "PASS" if round_trip_matches else "FAIL",
        }

    return result
