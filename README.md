---
title: Varion AI Tokenizer Explorer
emoji: 🧪
colorFrom: green
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# VARION AI

**Foundation v0.1 · Independent Multilingual AI Research**

Translations: [فارسی](README.fa.md) · [العربية](README.ar.md) · [Español](README.es.md)

**Repository description:** Independent multilingual AI research from random initialization, with reproducible experiments for English, Persian, Arabic, and Spanish.

**Topics:** `multilingual` · `nlp` · `transformer` · `persian` · `language-model` · `from-scratch`

Varion AI is a Varion-led, globally collaborative research initiative exploring independently designed multilingual AI systems. The project brings researchers, machine learning engineers, developers, and students together to investigate model architectures and build reproducible experiments.

Our first research program will study a small multilingual language model trained from random initialization. We will develop and evaluate our own architecture, tokenizer, data pipeline, and training process. We do not rely on pretrained model weights.

## Research principles

- Architectural independence and multilingual design
- Open collaboration and scientific reproducibility
- Transparent reporting, including unsuccessful experiments
- Responsible data use with documented provenance and licensing
- Evidence-based claims and fair comparisons

## Initial scope

The pilot languages are English, Persian, Arabic, and Spanish. Research will begin with dataset and licensing review, tokenizer comparisons, and an independently implemented standard Transformer baseline. VMAT (Varion Multilingual Adaptive Transformer) is a provisional research name and hypothesis, not a validated architecture or performance claim.

The first release is not intended to compete with commercial assistants or train a frontier-scale model. We will not claim superiority without independent evaluation or distribute datasets without verified rights.

## Project status

**Foundation / early implementation.** The repository now has a smoke-test baseline and a tiny synthetic exercise corpus; neither is a research model or training corpus. Code is Apache-2.0, while documentation and synthetic demo text are CC BY 4.0. Future research datasets and model parameters require separate review. See [Data and licensing](docs/datasets/README.md) and [documentation license](LICENSE-DOCS.md).

The first executable artifact is a deliberately small smoke demo, not a trained research model. It compares byte, BPE, and Unigram tokenization on short synthetic examples in the four pilot languages, then trains a tiny randomly initialized Transformer. The demo corpus is not suitable for language-quality claims.

[Open the demo in Google Colab](https://colab.research.google.com/github/VarionDev/Varion-AI/blob/main/notebooks/varion_ai_demo.ipynb).

## Interactive tokenizer explorer

The Gradio app lets visitors enter Persian, English, Arabic, or Spanish text and inspect BPE and Unigram tokenization. It reports token strings and IDs, decodes the IDs back to text, and shows whether the decoded result exactly matches the original input. Both tokenizers use the complete ByteLevel alphabet, allowing unseen Unicode characters to be represented through UTF-8 byte symbols instead of being replaced by `[UNK]`. It reports unknown-token counts and uses exact round-trip checks to make any loss visible. It also reports the requested vocabulary target alongside the actual vocabulary size; a small training corpus may not contain enough distinct pieces to reach that target. Byte-level BPE token strings can look unusual because they represent byte values, so use the decoded-text field to inspect the reconstructed text. The app trains tokenizers on the repository's tiny synthetic exercise corpus when the app starts. This is a tokenizer engineering demo only; it does not generate text or demonstrate language-model quality. Inputs are limited to 4,000 characters to bound per-request processing and response size on shared demo hosting.

To run locally:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python app.py
```

To publish the app, create a new Hugging Face Space with the **Gradio** SDK, then push this repository to the Space's Git remote (or configure a GitHub Actions workflow to sync the repositories). The Space configuration is declared in this README's metadata. A CPU Space is sufficient for this tokenizer-only demo; no model weights or GPU are required.

## Get involved

Start with [CONTRIBUTING.md](CONTRIBUTING.md), review the [roadmap](docs/roadmap.md), and browse open issues. Research proposals and architecture changes should be discussed before implementation. English is the working language for code, issues, pull requests, and technical documentation.

## Project documents

- [Mission and project charter](docs/mission.md)
- [Roadmap and phases](docs/roadmap.md)
- [Governance](GOVERNANCE.md)
- [Contribution guide](CONTRIBUTING.md)
- [Architecture overview](docs/architecture/overview.md)
- [Data and licensing policy](docs/datasets/README.md)
- [Reproducibility requirements](docs/experiments/README.md)
- [Compute planning](docs/compute.md)
- [Proposed starter issues](docs/initial-issues.md)
- [GitHub settings proposal](docs/github-settings.md)
- [Security policy](SECURITY.md)
- [Run the Colab demo](notebooks/varion_ai_demo.ipynb)
- [Community setup notes](docs/community.md)

**Independent Research. Shared Intelligence. Global Collaboration.**

A Varion initiative.
