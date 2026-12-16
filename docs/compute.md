# Compute planning and current support routes

**Checked: 2026-12-15.** Programs change; confirm terms and availability before applying or incurring costs.

## TPU Research Cloud

Google's TPU Research Cloud (TRC) currently accepts expressions of interest, with invitations issued to approved applicants on a rolling basis. Approved participants receive temporary Cloud TPU quota. TPU time is covered by the program, while supporting Google Cloud resources such as virtual machines and storage may still cost money. Participants are expected to share supported research, provide feedback, follow Google's AI Principles, and accept the program terms.

For Varion AI, an application should describe a concrete, open, reproducible research plan with a measured compute estimate. The present smoke demo is not enough to justify a large training request. Start with small runs and a clear baseline before requesting substantial accelerator time.

## Hugging Face community GPU grant

Hugging Face currently invites applications for community GPU grants attached to public Spaces. This is most suitable for a public inference or research demo after one exists; it is not a general promise of free pretraining compute. Build and document the Space first, describe the audience and why the requested hardware is needed, and wait for approval before depending on a grant.

## Budget discipline

- Estimate tokens, parameter count, hardware hours, storage, and experiment retries before training.
- Include non-accelerator costs and set spending limits for any paid cloud account.
- Keep a small engineering run separate from any research-quality training run.
- Record actual compute use and failed runs in experiment reports.
- Do not publish a model-size or training schedule until the resources are confirmed.

## Official program pages

- [Google TPU Research Cloud](https://sites.research.google/trc/) and its [FAQ](https://sites.research.google/trc/faq/)
- [Hugging Face Spaces GPU documentation](https://huggingface.co/docs/hub/spaces-gpus)
