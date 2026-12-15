# Architecture research overview

The project has not selected a final architecture. VMAT (Varion Multilingual Adaptive Transformer) is a working research name for hypotheses to test.

Research questions include whether multilingual models benefit from language-aware adaptive computation, selective parameter sharing, script-robust tokenization, and efficient attention or feed-forward components. These ideas must be tested rather than presented as established advantages.

A standard Transformer implemented independently from random initialization is the reference baseline. Comparisons should document parameter count, data and tokenizer versions, compute budget, training configuration, random seeds, and per-language evaluation. The goal is a fair, reproducible comparison.

See [RFC-0001](RFC-0001.md) for the initial proposal outline. The detailed architecture remains open for research and review.
