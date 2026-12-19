import pytest

from varion_ai.interactive_demo import analyze_text


def test_interactive_demo_returns_bpe_and_unigram_tokens():
    result = analyze_text("سلام دنیا! Welcome to Varion AI.", vocab_size=320)

    assert result["status"] == "experimental_smoke_demo"
    assert result["input"]["utf8_bytes"] > 0
    assert set(result["tokenizers"]) == {"bpe", "unigram"}
    assert result["tokenizers"]["bpe"]["tokens"]
    assert result["tokenizers"]["unigram"]["tokens"]
    assert "not a quality evaluation" in result["warning"]


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_interactive_demo_rejects_empty_text(text):
    with pytest.raises(ValueError, match="Enter some text"):
        analyze_text(text)


def test_interactive_demo_rejects_out_of_range_vocabulary_size():
    with pytest.raises(ValueError, match="between 256 and 1024"):
        analyze_text("Hello", vocab_size=128)
