# Research roadmap

Progression between phases requires documented acceptance criteria. Dates and compute targets will be set when the team has reliable resource estimates.

## Phase 0 — Foundation

- Establish repository, governance, and contribution policies.
- Recruit an initial research team.
- Audit candidate datasets and rights.
- Publish an initial architecture proposal for public review.

## Phase 1 — Research and baselines

- Implement a reproducible baseline from random initialization.
- Benchmark candidate tokenizers and measure language coverage.
- Define controlled architecture experiments and compute requirements.

## Phase 2 — Architecture development

- Implement the proposed architecture.
- Run controlled experiments against the baseline.
- Document successful and failed experiments.
- Freeze the first experimental configuration.

## Phase 3 — Training

- Prepare reviewed training corpora.
- Implement checkpointing and recovery.
- Train from random initialization and monitor stability.
- Record compute use and training metrics.

## Phase 4 — Evaluation and release

- Evaluate each pilot language, multilingual transfer, and code-switching.
- Publish parameters and documentation where licensing permits.
- Release a technical report and invite external reproduction.

## Initial acceptance criteria

The first research milestone is complete when an architecture proposal is published, tokenizer choices are evaluated, a baseline can be trained from random initialization, the proposed architecture has an executable implementation, experiments are reproducible, reports are available, and an initial checkpoint can be released under an approved license. No benchmark target will be announced before a reliable baseline exists.

The first model should be a small engineering-scale run to validate forward and backward passes and training. A 10–30 million parameter model may serve as an engineering sample; its size alone does not establish usefulness as a multilingual model. Research claims require fair baseline comparisons and per-language evaluation.
