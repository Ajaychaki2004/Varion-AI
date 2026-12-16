import pytest
import torch

from varion_ai.corpus import load_corpus
from varion_ai.model import TinyTransformerLM
from varion_ai.tokenization import compare


def test_demo_corpus_has_each_pilot_language():
    rows = load_corpus("data/demo_multilingual.jsonl")
    assert {row["language"] for row in rows} == {"en", "fa", "ar", "es"}


def test_tokenizer_comparison_reports_bpe_unigram_and_bytes():
    texts = ["Hello world", "سلام دنیا", "مرحبا بالعالم", "Hola mundo"]
    report, tokenizers = compare(texts, 320, ["en", "fa", "ar", "es"])
    assert set(tokenizers) == {"bpe", "unigram"}
    assert report["utf8_bytes"]["tokens"] > 0
    assert report["tokenizers"]["bpe"]["tokens"] > 0
    assert report["tokenizers"]["unigram"]["tokens"] > 0
    assert set(report["per_language"]) == {"en", "fa", "ar", "es"}


def test_causal_model_forward_and_loss():
    model = TinyTransformerLM(vocab_size=32, d_model=32, n_heads=4, n_layers=1, max_seq_len=8)
    batch = torch.randint(0, 32, (2, 8))
    logits = model(batch)
    shifted_logits = logits[:, :-1].reshape(-1, 32)
    shifted_targets = batch[:, 1:].reshape(-1)
    loss = torch.nn.functional.cross_entropy(shifted_logits, shifted_targets)
    loss.backward()
    assert logits.shape == (2, 8, 32)
    assert torch.isfinite(loss)


def test_model_rejects_sequences_over_context_limit():
    model = TinyTransformerLM(vocab_size=32, d_model=32, n_heads=4, n_layers=1, max_seq_len=8)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        model(torch.ones((1, 9), dtype=torch.long))
