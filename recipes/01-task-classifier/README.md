# Recipe 1: train a small task classifier on Gridline

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GridlineGPU/recipes/blob/main/recipes/01-task-classifier/notebook.ipynb)

Bring 1,500 labeled Banking77 queries (77 intents), train a small specialist on `qwen3.5-9b`, then run 300 held-out queries on that model and on the base model in a single batch and print how many each got right. The specialist is yours: run it through Gridline's OpenAI-compatible batch API, and keep the full weights, with no lock-in.

## Run it

```bash
python -m pip install -U openai datasets
export GRIDLINE_TOKEN="gla_..."
python finetune_classifier.py          # builds the data, prints the quote, stops
python finetune_classifier.py --yes    # creates the training job and the batch (paid from credits)
```

Or open the notebook in Colab and put your key in the Secrets panel as `GRIDLINE_TOKEN`; set `CONFIRM_SPEND = True` in the config cell after the quote looks right.

## What it does

1. Downloads Banking77 and writes `train.jsonl`, `val.jsonl` (OpenAI chat format) and a held-out test set that stays on your machine.
2. Uploads the files and asks for the quote with `dry_run` (nothing is created or charged).
3. Creates the job with `method = {"type": "supervised", "supervised": {"adapter": "lora", ...}}` and waits for it.
4. Writes one batch file with two arms, base and tuned (`custom_id` `base-N` / `tuned-N`), and runs it on `/v1/chat/completions`.
5. Prints "N of M right" per arm. Your numbers depend on the run; none are claimed here. Run the recipe on your own account to measure accuracy and cost.

The specialist's prompt is short because it learned the labels; the base model's prompt lists all 77 intents so both arms see the same information.

## Make it yours

Replace `load_rows()` with your own `(text, label)` pairs and change `TUNED_SYSTEM`. A training file needs at least 11 rows. LoRA rank, alpha, learning rate and epochs are hyperparameters: see <https://gridlinegpu.com/docs/fine-tuning>.

## Cost

The quote printed in step 2 is the most the job can cost; the batch is billed per input and output token. See <https://gridlinegpu.com/pricing>.

## Files

- `finetune_classifier.py`: the whole recipe, also the source of the notebook (percent format).
- `notebook.ipynb`: generated with `tools/make_notebook.py`; edit the script and regenerate.
