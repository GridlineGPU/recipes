# Recipe 1: fine-tune a classifier with LoRA, then batch-run it on Gridline

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GridlineGPU/recipes/blob/main/recipes/01-finetune-classifier-lora/notebook.ipynb)

Fine-tunes `qwen3.5-9b` with a LoRA adapter on 1,500 Banking77 queries (77 intents), then runs 300 held-out queries on the tuned model and on the base model in a single batch and prints how many each got right.

## Run it

```bash
python -m pip install -U openai datasets
export GRIDLINE_TOKEN="gla_..."
python finetune_classifier.py          # builds the data, prints the fine-tune quote, stops
python finetune_classifier.py --yes    # creates the fine-tuning job and the batch (paid from credits)
```

Or open the notebook in Colab and put your key in the Secrets panel as `GRIDLINE_TOKEN`; set `CONFIRM_SPEND = True` in the config cell after the quote looks right.

## What it does

1. Downloads Banking77 and writes `train.jsonl`, `val.jsonl` (OpenAI chat format) and a held-out test set that stays on your machine.
2. Uploads the files and asks for the quote with `dry_run` (nothing is created or charged).
3. Creates the job with `method = {"type": "supervised", "supervised": {"adapter": "lora", ...}}` and waits for it.
4. Writes one batch file with two arms, base and tuned (`custom_id` `base-N` / `tuned-N`), and runs it on `/v1/chat/completions`.
5. Prints "N of M right" per arm. Your numbers depend on the run; none are claimed here.

The tuned model's prompt is short because it learned the labels; the base model's prompt lists all 77 intents so both arms see the same information.

## Make it yours

Replace `load_rows()` with your own `(text, label)` pairs and change `TUNED_SYSTEM`. A training file needs at least 11 rows. LoRA rank, alpha, learning rate and epochs are hyperparameters: see <https://gridlinegpu.com/docs/fine-tuning>.

## Cost

The quote printed in step 2 is the most the job can cost; the batch is billed per input and output token. See <https://gridlinegpu.com/pricing>.

## Files

- `finetune_classifier.py`: the whole recipe, also the source of the notebook (percent format).
- `notebook.ipynb`: generated with `tools/make_notebook.py`; edit the script and regenerate.
