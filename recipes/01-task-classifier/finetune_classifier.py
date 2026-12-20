# %% [markdown]
# # Train a small task classifier on Gridline
#
# Bring labeled Banking77 examples (customer-bank queries, 77 intents), train a small specialist
# on `qwen3.5-9b`, then score that model and the base model on the same held-out queries in one
# batch. Run the specialist through Gridline's OpenAI-compatible batch API and keep the full weights.
#
# * Uses the plain `openai` Python client pointed at Gridline's OpenAI-compatible API.
# * Creating the training job and the batch spends prepaid credits. The script prints the job's quote first and
#   stops unless you confirm (see `CONFIRM_SPEND` below).
# * Data: PolyAI/banking77 (CC BY 4.0). Swap `load_rows()` for your own labelled rows.
# * No accuracy or cost numbers are claimed here. Run this on your own account to measure both.

# %%
import json
import os
import random
import sys
import time

from datasets import load_dataset
from openai import OpenAI

# %% [markdown]
# ## 0. Config

# %%
BASE = "qwen3.5-9b"          # base model to fine-tune (see https://gridlinegpu.com/docs/fine-tuning for the list)
N_TRAIN, N_VAL, N_TEST = 1500, 100, 300
N_EPOCHS = 3
SEED = 7
CONFIRM_SPEND = os.environ.get("CONFIRM_SPEND") == "1" or "--yes" in sys.argv  # False: quote only, nothing is spent

# %% [markdown]
# ## 1. Connect
# Set `GRIDLINE_TOKEN` (an API key from your Gridline dashboard). The key is only sent to Gridline's API.

# %%
def get_token():
    token = os.environ.get("GRIDLINE_TOKEN")
    if token:
        return token
    try:  # Colab: Secrets panel
        from google.colab import userdata
        return userdata.get("GRIDLINE_TOKEN")
    except Exception:
        pass
    from getpass import getpass
    return getpass("GRIDLINE_TOKEN: ")


client = OpenAI(base_url="https://api.gridlinegpu.com/openai/v1", api_key=get_token(), timeout=60)

# %% [markdown]
# ## 2. Make the data
# Training rows are OpenAI chat-format conversations: instruction, query, intent name as the assistant answer.
# The specialist learns the 77 labels, so its prompt can stay short. The base model gets the label list in its
# prompt so the comparison is fair on information.

# %%
def load_rows():
    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    rng = random.Random(SEED)
    train = [(r["text"], names[r["label"]]) for r in ds["train"]]
    test = [(r["text"], names[r["label"]]) for r in ds["test"]]
    rng.shuffle(train)
    rng.shuffle(test)
    return names, train[: N_TRAIN + N_VAL], test[:N_TEST]


LABELS, train_all, test = load_rows()
train, val = train_all[:N_TRAIN], train_all[N_TRAIN:]

TUNED_SYSTEM = "Classify the banking customer query into one intent. Answer with the intent name only."
BASE_SYSTEM = TUNED_SYSTEM + " Intents: " + ", ".join(LABELS)


def chat_row(system, text, label=None):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    if label is not None:
        msgs.append({"role": "assistant", "content": label})
    return {"messages": msgs}


def write_jsonl(path, rows):
    with open(path, "w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")


write_jsonl("train.jsonl", [chat_row(TUNED_SYSTEM, t, y) for t, y in train])
write_jsonl("val.jsonl", [chat_row(TUNED_SYSTEM, t, y) for t, y in val])
print(f"{len(train)} train rows, {len(val)} validation rows, {len(test)} held-out test rows")

# %% [markdown]
# ## 3. Quote the training job (free), then confirm
# `dry_run` returns the quote without creating a job or charging anything.

# %%
training_file = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
validation_file = client.files.create(file=open("val.jsonl", "rb"), purpose="fine-tune")
METHOD = {"type": "supervised", "supervised": {"adapter": "lora", "hyperparameters": {"n_epochs": N_EPOCHS}}}

quote = client.post(
    "/fine_tuning/jobs",
    body={
        "model": BASE,
        "training_file": training_file.id,
        "validation_file": validation_file.id,
        "method": METHOD,
        "seed": SEED,
        "dry_run": True,
    },
    cast_to=object,
)
print("quote:", json.dumps(quote.get("quote"), indent=2))
print("credit check:", json.dumps(quote.get("credit_check"), indent=2))
if not CONFIRM_SPEND:
    raise SystemExit("Quote only. Re-run with --yes (or CONFIRM_SPEND = True in the notebook) to create the paid jobs.")

# %% [markdown]
# ## 4. Train the specialist

# %%
job = client.fine_tuning.jobs.create(
    model=BASE,
    training_file=training_file.id,
    validation_file=validation_file.id,
    method=METHOD,
    seed=SEED,
)
print(job.id, "costs at most $", job.gridline["quote"]["per_token"]["max_charge_usd"])
while job.status not in ("succeeded", "failed", "cancelled"):
    time.sleep(30)
    job = client.fine_tuning.jobs.retrieve(job.id)
if job.status != "succeeded":
    raise SystemExit(f"{job.id} ended {job.status}: {job.error}")
result = job.gridline["result"]
print("eval loss", result["eval_loss_before"], "->", result["eval_loss"])
print("your model:", job.fine_tuned_model)

# %% [markdown]
# ## 5. Batch-run the held-out queries on the specialist and the base
# One batch can mix a base model with `ft:` models trained from it. Batches finish within the
# completion window you choose (24h here; 72h costs the same and suits work that can wait).

# %%
ARMS = {"base": (BASE, BASE_SYSTEM), "tuned": (job.fine_tuned_model, TUNED_SYSTEM)}
with open("requests.jsonl", "w") as out:
    for arm, (model, system) in ARMS.items():
        for n, (text, _) in enumerate(test):
            body = {"model": model, "messages": chat_row(system, text)["messages"], "max_tokens": 24, "temperature": 0}
            out.write(json.dumps({"custom_id": f"{arm}-{n}", "method": "POST", "url": "/v1/chat/completions", "body": body}) + "\n")

batch_input = client.files.create(file=open("requests.jsonl", "rb"), purpose="batch")
batch = client.batches.create(input_file_id=batch_input.id, endpoint="/v1/chat/completions", completion_window="24h")
while batch.status not in ("completed", "failed", "expired", "cancelled"):
    time.sleep(30)
    batch = client.batches.retrieve(batch.id)
if batch.status != "completed":
    raise SystemExit(f"{batch.id} ended {batch.status}: {batch.errors}")

# %% [markdown]
# ## 6. Score

# %%
answers = {}
for line in client.files.content(batch.output_file_id).text.splitlines():
    row = json.loads(line)
    answers[row["custom_id"]] = row["response"]["body"]["choices"][0]["message"]["content"]

for arm in ARMS:
    right = sum(answers.get(f"{arm}-{n}", "").strip().lower() == label for n, (_, label) in enumerate(test))
    print(f"{arm}: {right} of {len(test)} right")
