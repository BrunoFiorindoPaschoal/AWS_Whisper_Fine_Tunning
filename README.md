# German Speech Recognition: Whisper-Small LoRA Fine-Tuning & AWS Serverless Deployment

Parameter-efficient fine-tuning (LoRA) of `openai/whisper-small` for German automatic speech recognition (ASR) on a single 6 GB consumer GPU (NVIDIA RTX 2060), paired with an AWS SageMaker Serverless Inference deployment pipeline.

> Status: Work in progress — setting up environment, baseline evaluation, LoRA training, and deployment tooling.

## Planned Structure

- `src/` — dataset loading, text normalization, evaluation, and LoRA training scripts
- `deploy/` — LoRA weight merging, `model.tar.gz` packaging, SageMaker Serverless deployment, testing, and teardown scripts
- `results/` — fixed evaluation sample lists, WER metrics (CSV/JSON), and training curves
- `tests/` — unit tests for normalization, WER calculation, and data filtering
- `docs/` — [LEARNING_NOTES.md](docs/LEARNING_NOTES.md) and [DEPLOY.md](docs/DEPLOY.md)
- `DEVLOG.md` — chronological engineering log with decisions, tradeoffs, and measured outcomes
