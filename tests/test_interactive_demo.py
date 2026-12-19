import pytest

from varion_ai.interactive_demo import MAX_INPUT_CHARACTERS, analyze_text


def test_interactive_demo_returns_bpe_and_unigram_tokens():
    original = "سلام دنیا! Welcome to Varion AI."
    result = analyze_text(original, vocab_size=320)

    assert result["status"] == "experimental_smoke_demo"
    assert result["input"]["utf8_bytes"] > 0
    assert result["input"]["original_text"] == original
    assert result["requested_vocabulary_size"] == 320
    assert set(result["tokenizers"]) == {"bpe", "unigram"}
    for tokenizer_result in result["tokenizers"].values():
        assert tokenizer_result["tokens"]
        assert tokenizer_result["token_ids"]
        assert tokenizer_result["vocabulary_size"] > 0
        assert tokenizer_result["vocabulary_shortfall"] == max(
            0, 320 - tokenizer_result["vocabulary_size"]
        )
        assert tokenizer_result["round_trip_matches"] is True
        assert tokenizer_result["round_trip_status"] == "PASS"
        assert tokenizer_result["unknown_token_count"] == 0
    assert "not a quality evaluation" in result["warning"]


@pytest.mark.parametrize(
    "text",
    [
        "سلام دنیا! این یک آزمایش است.",
        "Hello world! Welcome to Varion AI.",
        "مرحبا بالعالم، أهلاً بكم.",
        "¡Hola mundo! Bienvenidos a Varion AI.",
        "  leading and trailing spaces  ",
        "فارسی، English، العربية، Español — 🧪 🚀",
        "¿Qué tal? ¡Excelente! مرحباً؟ فارسی؛ انگلیسی!",
        "Unseen symbols: 🧬 Ж 漢字 हिन्दी",
    ],
)
def test_byte_level_bpe_round_trips_arbitrary_unicode_text(text):
    result = analyze_text(text, vocab_size=320)
    bpe = result["tokenizers"]["bpe"]

    assert bpe["decoded_text"] == text
    assert bpe["round_trip_matches"] is True
    assert bpe["round_trip_status"] == "PASS"
    assert bpe["unknown_token_count"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "سلام دنیا! این یک آزمایش است.",
        "Hello world! Welcome to Varion AI.",
        "مرحبا بالعالم، أهلاً بكم.",
        "¡Hola mundo! Bienvenidos a Varion AI.",
        "  leading and trailing spaces  ",
        "فارسی، English، العربية، Español — 🧪 🚀",
        "¿Qué tal? ¡Excelente! مرحباً؟ فارسی؛ انگلیسی!",
        "Unseen symbols: 🧬 Ж 漢字 हिन्दी",
    ],
)
def test_byte_level_unigram_round_trips_arbitrary_unicode_text(text):
    result = analyze_text(text, vocab_size=320)
    unigram = result["tokenizers"]["unigram"]

    assert unigram["decoded_text"] == text
    assert unigram["round_trip_matches"] is True
    assert unigram["round_trip_status"] == "PASS"
    assert unigram["unknown_token_count"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "A small team studies language and builds careful tools.",
        "یک گروه کوچک زبان را بررسی می‌کند و ابزارهای دقیق می‌سازد.",
        "يدرس فريق صغير اللغة ويبني أدوات دقيقة.",
        "Un equipo pequeño estudia el lenguaje y crea herramientas cuidadosas.",
    ],
)
def test_unigram_round_trips_training_corpus_examples(text):
    result = analyze_text(text, vocab_size=320)
    unigram = result["tokenizers"]["unigram"]

    assert unigram["decoded_text"] == text
    assert unigram["round_trip_matches"] is True
    assert unigram["round_trip_status"] == "PASS"
    assert unigram["unknown_token_count"] == 0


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
