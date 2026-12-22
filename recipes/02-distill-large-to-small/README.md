# Recipe 2: distill a large model into a small one on Gridline

A large teacher labels unlabelled banking queries in one batch. The answers become training data. A small student is trained on them, then the student and its untrained base are compared on held-out queries. The student is yours: run it through Gridline's OpenAI-compatible API, and keep the full weights, with no lock-in.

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
4. Prints the fine-tune quote (`dry_run`), then trains the student.
5. Runs the held-out rows on the student and the base in one batch and prints agreement with the teacher and matches against the dataset labels.

## Measured result

One run of this recipe, measured on Gridline on 21 Dec 2026. The teacher `qwen3.8-27b` answered 600 unlabelled Banking77 queries. `/files/distill` kept the valid answers and held out 20%, which left 480 training rows and 120 held-out rows. The student `qwen3.5-9b` was trained on the 480 teacher-labelled rows for 3 epochs, giving `ft:qwen3.5-9b:oe05287fdecb:cde06cb1447d`. The base model and the student were then scored on the same 120 held-out rows, and the teacher's saved answers were scored on those rows too.

| Model | Matches dataset label (n = 120) | Agrees with teacher intent (n = 120) | Agrees with teacher urgency (n = 120) | Invalid or non-label intent |
|---|---|---|---|---|
| Base `qwen3.5-9b` | 63.3% (76/120) | 76.7% (92/120) | 80.0% (96/120) | 0/120 |
| Distilled student `qwen3.5-9b` | 75.0% (90/120) | 82.5% (99/120) | 81.7% (98/120) | 0/120 |
| Teacher `qwen3.8-27b` | 70.0% (84/120) | n/a | n/a | 0/120 |

- On the dataset labels, the distilled student scored 75.0% (90/120), 11.7 points above its base at 63.3% (76/120). In the paired comparison, the student alone was right on 18 rows and the base alone on 4 (exact McNemar p = 0.0043).
- The student also scored above the teacher, which matched the dataset label on 70.0% (84/120).
- Agreement with the teacher moved less: intent agreement went from 76.7% (92/120) for the base to 82.5% (99/120) for the student, which is not statistically significant (exact McNemar p = 0.230).
- n = 120 is small and the per-model 95% intervals overlap, so read this as one measured run. Your numbers depend on your run and your data.

## Make it yours

Replace the prompts, `SYSTEM` and `SCHEMA`. Already have answers from another provider? `/files/distill` also reads uploaded results in OpenAI's or Anthropic's batch format: see <https://gridlinegpu.com/docs/distillation>.

## Cost

Two batches plus one fine-tune. See <https://gridlinegpu.com/pricing>; the quote in step 4 is the most the job can cost.

## Files

- `distill.py`: the whole recipe.
