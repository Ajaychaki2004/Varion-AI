import pytest

from varion_ai.interactive_demo import MAX_INPUT_CHARACTERS, analyze_text


def test_interactive_demo_returns_bpe_and_unigram_tokens():
    result = analyze_text("سلام دنیا! Welcome to Varion AI.", vocab_size=320)

    assert result["status"] == "experimental_smoke_demo"
    assert result["input"]["utf8_bytes"] > 0
    assert result["input"]["original_text"] == "سلام دنیا! Welcome to Varion AI."
    assert result["requested_vocabulary_size"] == 320
    assert set(result["tokenizers"]) == {"bpe", "unigram"}
    for tokenizer_result in result["tokenizers"].values():
        assert tokenizer_result["tokens"]
        assert tokenizer_result["token_ids"]
        assert tokenizer_result["decoded_text"] == result["input"]["original_text"]
        assert tokenizer_result["round_trip_matches"] is True
        assert tokenizer_result["round_trip_status"] == "PASS"
        assert tokenizer_result["vocabulary_size"] > 0
        assert tokenizer_result["vocabulary_shortfall"] == max(
            0, 320 - tokenizer_result["vocabulary_size"]
        )
    assert "not a quality evaluation" in result["warning"]


@pytest.mark.parametrize(
    "text",
    [
        "سلام دنیا! این یک آزمایش است.",
        "Hello world! Welcome to Varion AI.",
        "مرحبا بالعالم، أهلاً بكم.",
        "¡Hola mundo! Bienvenidos a Varion AI.",
        "  leading and trailing spaces  ",
        "Emoji test: 🌍 🚀 café",
    ],
)
def test_tokenizers_decode_back_to_the_exact_original_text(text):
    result = analyze_text(text, vocab_size=320)

    for tokenizer_result in result["tokenizers"].values():
        assert tokenizer_result["decoded_text"] == text
        assert tokenizer_result["round_trip_matches"] is True
        assert tokenizer_result["round_trip_status"] == "PASS"


@pytest.mark.parametrize("text", ["", "   ", "\n"])
def test_interactive_demo_rejects_empty_text(text):
    with pytest.raises(ValueError, match="Enter some text"):
        analyze_text(text)


def test_interactive_demo_rejects_out_of_range_vocabulary_size():
    with pytest.raises(ValueError, match="between 256 and 1024"):
        analyze_text("Hello", vocab_size=128)


def test_interactive_demo_rejects_non_integer_vocabulary_size():
    with pytest.raises(ValueError, match="must be an integer"):
        analyze_text("Hello", vocab_size=320.0)


def test_interactive_demo_rejects_oversized_input():
    with pytest.raises(ValueError, match="4000 characters or fewer"):
        analyze_text("a" * (MAX_INPUT_CHARACTERS + 1))
