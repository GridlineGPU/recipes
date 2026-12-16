# Gridline recipes

Gridline (gridlinegpu.com): post-training platform for open models. Train them on your own data with fine-tuning, preference tuning, RL and distillation, export the full weights, and run them in batch, nearline or real time through an OpenAI-compatible API.

Runnable recipes for training open models on your own data and running them in batch on Gridline, using the standard `openai` Python client. Each recipe is one script, with a Colab notebook where noted.

> **Cost note.** Recipes create fine-tuning jobs and batches that are paid from your prepaid Gridline credits. Every recipe prints the job's quote first and does nothing paid until you pass `--yes` (or set `CONFIRM_SPEND = True` in the notebook). Prices and rates: <https://gridlinegpu.com/pricing>.

## Recipes

| # | Recipe | What it does | Notebook |
|---|---|---|---|
| 1 | [Fine-tune a classifier with LoRA, then batch-run it](recipes/01-finetune-classifier-lora) | LoRA fine-tune of `qwen3.5-9b` on Banking77, then scores the tuned model and its base on held-out queries in one batch | [Open in Colab](https://colab.research.google.com/github/GridlineGPU/recipes/blob/main/recipes/01-finetune-classifier-lora/notebook.ipynb) |
| 2 | [Distill a large model into a small one](recipes/02-distill-large-to-small) | A large teacher labels prompts in a batch, the answers become training data, a small student is fine-tuned on them | coming |

More recipes are planned; they are added here only once they run cleanly.

## Quickstart

```bash
python -m pip install -U openai datasets
export GRIDLINE_TOKEN="gla_..."      # your Gridline API key; never commit it
git clone https://github.com/GridlineGPU/recipes && cd recipes/recipes/01-finetune-classifier-lora
python finetune_classifier.py         # prints the quote, spends nothing
python finetune_classifier.py --yes   # creates the paid jobs
```

Create a key and get credit as described in the docs: <https://gridlinegpu.com/docs/batch-api> (Getting access).

## How the recipes talk to Gridline

- Base URL `https://api.gridlinegpu.com/openai/v1`, key in `GRIDLINE_TOKEN`, standard `openai` client.
- Fine-tuning: `POST /fine_tuning/jobs` ([docs](https://gridlinegpu.com/docs/fine-tuning)); `dry_run` returns the quote without creating a job.
- Batch: `POST /batches` with a JSONL file ([docs](https://gridlinegpu.com/docs/batch-api)); one batch can mix a base model with `ft:` models fine-tuned from it.
- Distillation helper: `POST /files/distill` ([docs](https://gridlinegpu.com/docs/distillation)).
- Prefer an agent? The same loop works from Claude Code, Cursor or any MCP client: `npx -y @gridlinegpu/mcp` ([gridline-mcp](https://github.com/GridlineGPU/gridline-mcp)).

## Data and model licences

Recipes use PolyAI/banking77 (CC BY 4.0) and the open base models listed at <https://gridlinegpu.com/docs/models>, each under its own licence. Check the licence of any data or model you substitute.

## Licence

Apache-2.0. See [LICENSE](LICENSE). Use of Gridline's API is subject to Gridline's terms (<https://gridlinegpu.com/terms>).
