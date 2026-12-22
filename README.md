# Gridline recipes

Turn the work you do most into a small model you own that continuously improves.

Gridline (gridlinegpu.com) turns the work you do most into your own small model, one that can outscore much larger models on that task at a fraction of the cost. Bring the data you already have, from labeled rows and documents to unstructured logs and traces. Gridline trains an open model on it, scores every version against your own held-out examples, and makes a new version live only when it scores at least as well, so the model keeps improving. Run it through an OpenAI-compatible API on our cloud or your own GPUs, and keep the full weights, with no lock-in.

Runnable recipes for that loop, using the standard `openai` Python client. Each recipe is one script, with a Colab notebook where noted. Recipe 1 claims no accuracy or cost numbers; run it on your own account to measure both. Recipe 2 reports one measured run on 120 held-out queries.

> **Cost note.** Recipes create training jobs and batches that are paid from your prepaid Gridline credits. Every recipe prints the job's quote first and does nothing paid until you pass `--yes` (or set `CONFIRM_SPEND = True` in the notebook). Prices and rates: <https://gridlinegpu.com/pricing>.

## Recipes

| # | Recipe | What it does | Notebook |
|---|---|---|---|
| 1 | [Train a small task classifier](recipes/01-task-classifier) | Bring labeled Banking77 examples, train a small specialist on `qwen3.5-9b`, compare it with the base model on held-out queries in one batch, and keep the full weights | [Open in Colab](https://colab.research.google.com/github/GridlineGPU/recipes/blob/main/recipes/01-task-classifier/notebook.ipynb) |
| 2 | [Distill a large model into a small one](recipes/02-distill-large-to-small) | Let a larger teacher (`qwen3.8-27b`) label unlabelled Banking77 queries, train a small student (`qwen3.5-9b`) on its answers, compare the student with its base on held-out queries, and keep the full weights | None |

More recipes are added here only once they run cleanly.

## Quickstart

```bash
python -m pip install -U openai datasets
export GRIDLINE_TOKEN="gla_..."      # your Gridline API key; never commit it
git clone https://github.com/GridlineGPU/recipes && cd recipes/recipes/01-task-classifier
python finetune_classifier.py         # prints the quote, spends nothing
python finetune_classifier.py --yes   # creates the paid jobs
```

Create an API key in your [Gridline dashboard](https://gridlinegpu.com) (see the [Batch API quickstart](https://gridlinegpu.com/docs/batch-api#quickstart)).

## How the recipes talk to Gridline

- Base URL `https://api.gridlinegpu.com/openai/v1`, key in `GRIDLINE_TOKEN`, standard `openai` client.
- Training job: `POST /fine_tuning/jobs` ([docs](https://gridlinegpu.com/docs/fine-tuning)); `dry_run` returns the quote without creating a job.
- Batch: `POST /batches` with a JSONL file ([docs](https://gridlinegpu.com/docs/batch-api)); one batch can mix a base model with `ft:` models trained from it.
- Prefer an agent? The same loop works from Claude Code, Cursor or any MCP client: `npx -y @gridlinegpu/mcp` ([gridline-mcp](https://github.com/GridlineGPU/gridline-mcp)).

## Data and model licences

Recipes use PolyAI/banking77 (CC BY 4.0) and the open base models listed at <https://gridlinegpu.com/docs/models>, each under its own licence. Check the licence of any data or model you substitute.

## Licence

Apache-2.0. See [LICENSE](LICENSE). Use of Gridline's API is subject to Gridline's terms (<https://gridlinegpu.com/terms>).
