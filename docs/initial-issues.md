# Proposed first research issues

Create these as independent GitHub issues after the foundation changes are published. The first few are open research tasks; they do not assume a specific result.

> **Tracking:** this table is the original proposal. Work that has been opened is tracked as GitHub issues, grouped by milestone (Phase 0 to Phase 4, matching [roadmap.md](roadmap.md)). Check the open issues before creating a new one; several rows below are partly covered there already (for example the tokenizer, dataset-audit, evaluation and checkpointing items).

| Priority | Issue title | Starting deliverable |
|---|---|---|
| P0 | Define Research Scope and Architecture Requirements | Acceptance criteria, model-size range, compute constraints, and decision record |
| P0 | Conduct Multilingual Dataset and Licensing Audit | Candidate source matrix for English, Persian, Arabic, Spanish; provenance and rights review |
| P0 | Benchmark Multilingual Tokenization Strategies | Reproducible BPE, Unigram, and byte-fallback study on approved data |
| P1 | Draft VMAT Architecture RFC | Testable hypotheses, architecture variants, and fair baseline protocol |
| P1 | Implement Reproducible Transformer Baseline | Configurable model, seeded training, checkpointing, and run metadata |
| P1 | Measure Persian Tokenizer Fragmentation | Metrics and examples from a reviewed Persian corpus |
| P1 | Define Per-Language Evaluation Protocol | Approved datasets, metrics, splits, and code-switching plan |
| P2 | Add Experiment Result Comparison Format | Machine-readable run metadata and report template |

Suggested labels: `good first issue`, `help wanted`, `research`, `data`, `docs`. Avoid assigning an issue to someone without their agreement.
