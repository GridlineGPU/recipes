# Recipe 2: distill a large model into a small one on Gridline

A large teacher labels unlabelled banking queries in one batch. The answers become training data. A small student is fine-tuned on them, then the student and its untrained base are compared on held-out queries.

- Teacher `qwen3.8-27b`, student `qwen3.5-9b` (both from the Gridline models list: <https://gridlinegpu.com/docs/models>).
- Inputs are Banking77 queries with the labels removed. The labels are used only to score at the end.

## Run it

```bash
python -m pip install -U openai datasets
export GRIDLINE_TOKEN="gla_..."
python distill.py          # writes teacher-requests.jsonl and stops
python distill.py --yes    # two batches and one fine-tuning job, paid from credits
```

Defaults use 600 prompts to keep a first run small; raise `N_PROMPTS` once it works.

## What it does

1. Builds `teacher-requests.jsonl` with a JSON-schema `response_format` (intent, urgency).
2. Runs the teacher as a batch.
3. `POST /files/distill` turns the batch output into train and validation files, keeping rows whose answer is valid JSON and holding out 20%.
4. Prints the fine-tune quote (`dry_run`), then fine-tunes the student.
5. Runs the held-out rows on the student and the base in one batch and prints agreement with the teacher and matches against the dataset labels.

## Make it yours

Replace the prompts, `SYSTEM` and `SCHEMA`. Already have answers from another provider? `/files/distill` also reads uploaded results in OpenAI's or Anthropic's batch format: see <https://gridlinegpu.com/docs/distillation>.

## Cost

Two batches plus one fine-tune. See <https://gridlinegpu.com/pricing>; the quote in step 4 is the most the job can cost.
