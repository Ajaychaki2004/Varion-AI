"""Small multilingual tokenizer comparison: UTF-8 bytes, BPE, and Unigram."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from varion_ai.corpus import load_corpus


def train_bpe(texts: list[str], vocab_size: int = 128) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["[UNK]", "[EOS]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def train_unigram(texts: list[str], vocab_size: int = 128) -> Tokenizer:
    """Train Unigram over the complete byte-level alphabet.

    Seeding the alphabet with all ByteLevel symbols means unseen Unicode
    characters can still be represented as UTF-8 bytes instead of [UNK].
    """
    tokenizer = Tokenizer(models.Unigram())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.UnigramTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]"],
        unk_token="[UNK]",
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return tokenizer


def compare(
    texts: list[str], vocab_size: int = 320, languages: list[str] | None = None
) -> tuple[dict[str, Any], dict[str, Tokenizer]]:
    """Return simple descriptive counts; these are not quality scores."""
    models_by_name = {
        "bpe": train_bpe(texts, vocab_size),
        "unigram": train_unigram(texts, vocab_size),
    }
    report: dict[str, Any] = {
        "warning": "Descriptive smoke-demo counts only; not a tokenizer quality evaluation.",
        "requested_vocab_size": vocab_size,
        "texts": len(texts),
        "utf8_bytes": {"tokens": sum(len(text.encode("utf-8")) for text in texts)},
        "tokenizers": {},
    }
    for name, tokenizer in models_by_name.items():
        pieces = [tokenizer.encode(text).tokens for text in texts]
        report["tokenizers"][name] = {
            "vocab_size": tokenizer.get_vocab_size(),
            "tokens": sum(map(len, pieces)),
            "tokens_per_character": round(
                sum(map(len, pieces)) / max(1, sum(len(text) for text in texts)), 3
            ),
        }
    if languages is not None:
        if len(languages) != len(texts):
            raise ValueError("languages and texts must contain the same number of rows")
        report["per_language"] = {}
        for language in sorted(set(languages)):
            language_texts = [text for text, code in zip(texts, languages) if code == language]
            language_report: dict[str, Any] = {
                "examples": len(language_texts),
                "utf8_bytes": sum(len(text.encode("utf-8")) for text in language_texts),
                "tokenizers": {},
            }
            for name, tokenizer in models_by_name.items():
                count = sum(len(tokenizer.encode(text).ids) for text in language_texts)
                chars = sum(len(text) for text in language_texts)
                language_report["tokenizers"][name] = {
                    "tokens": count,
                    "tokens_per_character": round(count / max(1, chars), 3),
                }
            report["per_language"][language] = language_report
    return report, models_by_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/demo_multilingual.jsonl"))
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--output", type=Path, default=Path("outputs/tokenizer_report.json"))
    args = parser.parse_args()
    rows = load_corpus(args.data)
    texts = [row["text"] for row in rows]
    report, tokenizers = compare(texts, args.vocab_size, [row["language"] for row in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_json = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output.write_text(report_json, encoding="utf-8")
    (args.output.parent / "bpe-tokenizer.json").write_text(
        tokenizers["bpe"].to_str(), encoding="utf-8"
    )
    (args.output.parent / "unigram-tokenizer.json").write_text(
        tokenizers["unigram"].to_str(), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
