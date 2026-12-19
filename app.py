"""Gradio interface for the Varion AI multilingual tokenizer smoke demo."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from varion_ai.interactive_demo import analyze_text  # noqa: E402

DESCRIPTION = """
Compare BPE and Unigram tokenization on Persian, English, Arabic, or Spanish text.

**Research note:** the tokenizers are trained at runtime on Varion AI's tiny synthetic
exercise corpus. This is an engineering smoke demo, not a trained language model,
translation system, or tokenizer quality benchmark.

**Input limit:** 4,000 characters per request to keep the shared demo responsive.
"""


def run_analysis(text: str, vocab_size: int):
    """Translate expected input-validation failures into user-facing Gradio errors."""
    try:
        return analyze_text(text, vocab_size)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


with gr.Blocks(title="Varion AI · Tokenizer Explorer", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# VARION AI · Tokenizer Explorer")
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Your text",
                placeholder="سلام دنیا! Welcome to Varion AI.",
                lines=5,
                max_length=4000,
            )
            vocab_size = gr.Slider(
                minimum=256,
                maximum=1024,
                value=320,
                step=32,
                precision=0,
                label="Tokenizer vocabulary size",
            )
            run_button = gr.Button("Analyze tokens", variant="primary")
        with gr.Column():
            result = gr.JSON(label="Tokenization report")

    gr.Examples(
        examples=[
            ["سلام دنیا! این یک آزمایش است.", 320],
            ["Hello world! Welcome to Varion AI.", 320],
            ["مرحبا بالعالم، أهلاً بكم.", 320],
            ["¡Hola mundo! Bienvenidos a Varion AI.", 320],
        ],
        inputs=[text_input, vocab_size],
    )

    run_button.click(
        fn=run_analysis,
        inputs=[text_input, vocab_size],
        outputs=result,
    )
    text_input.submit(
        fn=run_analysis,
        inputs=[text_input, vocab_size],
        outputs=result,
    )

    gr.Markdown(
        "---\n"
        "Varion AI · Foundation v0.1 · "
        "[Source code](https://github.com/VarionDev/Varion-AI)"
    )


if __name__ == "__main__":
    demo.launch(show_error=False)
