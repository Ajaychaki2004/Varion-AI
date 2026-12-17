import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from varion_ai.corpus import load_corpus
from varion_ai.model import TinyTransformerLM
from varion_ai.tokenization import compare

REPO_ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize(
    ("content", "error_pattern"),
    [
        pytest.param(
            '{"language": "de", "text": "Hallo Welt"}\n',
            "Invalid demo corpus row at line 1",
            id="invalid-language",
        ),
        pytest.param(
            '{"language": "en", "text": "   "}\n',
            "Invalid demo corpus row at line 1",
            id="empty-text",
        ),
        pytest.param(
            "\n   \n\t\n",
            "The demo corpus contains no usable rows",
            id="blank-lines",
        ),
        pytest.param(
            "",
            "The demo corpus contains no usable rows",
            id="empty-file",
        ),
    ],
)
def test_load_corpus_rejects_invalid_inputs(
    tmp_path: Path, content: str, error_pattern: str
) -> None:
    corpus_path = tmp_path / "invalid_corpus.jsonl"
    corpus_path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=error_pattern):
        load_corpus(corpus_path)


def test_cli_tokenization_and_train_smoke(tmp_path: Path) -> None:
    src_path = str(REPO_ROOT / "src")
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{src_path}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_path
    )

    data_path = REPO_ROOT / "data" / "demo_multilingual.jsonl"
    report_path = tmp_path / "tokenization" / "tokenizer_report.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "varion_ai.tokenization",
            "--data",
            str(data_path),
            "--vocab-size",
            "320",
            "--output",
            str(report_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    assert report_path.exists()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report["tokenizers"]) == {"bpe", "unigram"}
    assert (report_path.parent / "bpe-tokenizer.json").exists()
    assert (report_path.parent / "unigram-tokenizer.json").exists()

    config_path = tmp_path / "train_config.json"
    config_path.write_text(
        json.dumps(
            {
                "seed": 17,
                "vocab_size": 320,
                "d_model": 32,
                "n_heads": 4,
                "n_layers": 1,
                "seq_len": 16,
                "batch_size": 2,
                "steps": 2,
                "learning_rate": 0.0003,
                "dropout": 0.0,
            }
        ),
        encoding="utf-8",
    )

    train_output_dir = tmp_path / "train"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "varion_ai.train",
            "--data",
            str(data_path),
            "--config",
            str(config_path),
            "--output",
            str(train_output_dir),
        ],
        cwd=REPO_ROOT,
        env=env,
        check=True,
    )

    tokenizer_path = train_output_dir / "tokenizer.json"
    model_path = train_output_dir / "model.pt"
    run_path = train_output_dir / "run.json"

    assert tokenizer_path.exists()
    assert model_path.exists()
    assert run_path.exists()

    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    assert "model" in tokenizer_data

    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    assert isinstance(state_dict, dict)
    assert len(state_dict) > 0

    run_data = json.loads(run_path.read_text(encoding="utf-8"))
    assert run_data["steps"] == 2
    assert run_data["status"] == "smoke_demo_only"
