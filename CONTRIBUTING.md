# Contributing

We welcome research, implementation, dataset engineering, testing, evaluation, and documentation contributions. English is the working language for source code, issues, pull requests, and technical documentation.

## Getting started

Requires Python 3.10 to 3.13. Run all commands from the repository root.

```bash
git clone https://github.com/VarionDev/Varion-AI.git
cd Varion-AI
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

The default install pulls the standard PyTorch build. For a CUDA-specific build, install PyTorch first using the [official selector](https://pytorch.org/get-started/locally/), then run the `pip install` line above. Exact pinned versions are in `requirements-lock.txt`.

Run the same checks as CI before opening a pull request:

```bash
ruff check .
pytest -q
```

Run the smoke demo (tiny synthetic data; it is not a research result):

```bash
python -m varion_ai.tokenization   # writes outputs/tokenizer_report.json and tokenizer files
python -m varion_ai.train          # writes outputs/demo/{tokenizer.json,model.pt,run.json}
```

`outputs/` is git-ignored. Do not commit generated files or model weights.

## Picking an issue

Open issues are grouped into milestones that mirror the phases in [docs/roadmap.md](docs/roadmap.md).

| Label | Meaning |
|---|---|
| `good first issue` | Small, self-contained task for a first contribution |
| `Intermediate` | Moderate scope; some familiarity with the codebase helps |
| `Advanced` | Larger design or engineering task; discuss the approach in the issue first |
| `help wanted` | Maintainers welcome outside help |
| `research`, `data`, `tokenization`, `tests`, `infra`, `documentation` | Area of the work |

To take an issue, comment on it with a short note on how you plan to approach it and wait for a maintainer to assign it to you. If an issue has been assigned and shows no activity for about two weeks, a maintainer may ask whether you still plan to work on it and may reassign it. You are welcome to open a draft pull request early to get feedback.

## Before starting

1. Open or select an issue describing the problem.
2. Discuss major changes before implementation. Architecture proposals need an RFC or research proposal.
3. For data work, document provenance, collection method, licensing basis, language distribution, and processing.

## Pull requests

- Keep each pull request focused and reviewable.
- Explain the problem, approach, and evidence.
- Include reproducible experiments where practical and tests for new functionality once code exists.
- Do not introduce undocumented pretrained weights.
- Do not submit private, restricted, or unlawfully obtained data.
- Avoid unsupported performance or research claims.

The usual flow is issue discussion, a focused branch, implementation and validation, a pull request, maintainer review, and merge after approval. Maintainers may request changes or close proposals that do not fit the project scope.

## Contribution terms

Unless you state otherwise, a contribution you submit is licensed under the license of the part of the project it changes: Apache-2.0 for code, and CC BY 4.0 for documentation and synthetic demo text (see Section 5 of the Apache License and [LICENSE-DOCS.md](LICENSE-DOCS.md)). A Developer Certificate of Origin sign-off is not currently required. If the project adopts DCO sign-off in the future, it will be announced in this file before it is enforced.

## Licensing status

Code is licensed under Apache-2.0. Project documentation and the synthetic demo corpus are licensed under CC BY 4.0; see [LICENSE-DOCS.md](LICENSE-DOCS.md). Model weights and any future externally sourced datasets require separate review and explicit licensing before release. Do not submit material unless you have the right to contribute it; contact maintainers if provenance or rights are unclear.
