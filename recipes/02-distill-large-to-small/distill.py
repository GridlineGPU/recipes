# %% [markdown]
# # Distill a large model into a small one on Gridline
#
# A large teacher (`qwen3.8-27b`) labels unlabelled banking queries in one batch; the answers become training
# data (`POST /files/distill`); a small student (`qwen3.5-9b`) is fine-tuned on them; then the student and its untrained base
# are scored on held-out queries against the teacher (and against the dataset's own labels).
#
# Spends prepaid credits: two batches and one fine-tuning job. The script stops before spending unless you confirm.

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
TEACHER = "qwen3.8-27b"
STUDENT = "qwen3.5-9b"
N_PROMPTS = 600          # unlabelled inputs the teacher answers. Keep small for a first run.
SEED = 11
CONFIRM_SPEND = os.environ.get("CONFIRM_SPEND") == "1" or "--yes" in sys.argv  # False: build files only, spend nothing

client = OpenAI(
    base_url="https://api.gridlinegpu.com/openai/v1",
    api_key=os.environ.get("GRIDLINE_TOKEN") or __import__("getpass").getpass("GRIDLINE_TOKEN: "),
    timeout=60,
)

# %% [markdown]
# ## 1. Write the prompts (labels are never shown to the teacher)

# %%
ds = load_dataset("PolyAI/banking77", split="train")
LABELS = ds.features["label"].names
rows = list(ds)
random.Random(SEED).shuffle(rows)
rows = rows[:N_PROMPTS]
TRUE_LABEL = {r["text"]: LABELS[r["label"]] for r in rows}   # for scoring only

SYSTEM = (
    "You triage banking customer queries. Reply with JSON only: intent (one of the listed intents) and urgency "
    "(low, normal or high). Intents: " + ", ".join(LABELS)
)
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "triage",
        "schema": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "enum": LABELS},
                "urgency": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["intent", "urgency"],
            "additionalProperties": False,
        },
    },
}


def request_line(custom_id, model, messages, **extra):
    body = {"model": model, "messages": messages, "max_tokens": 80, "temperature": 0, **extra}
    return json.dumps({"custom_id": custom_id, "method": "POST", "url": "/v1/chat/completions", "body": body})


with open("teacher-requests.jsonl", "w") as out:
    for n, r in enumerate(rows):
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["text"]}]
        out.write(request_line(f"t-{n}", TEACHER, messages, response_format=SCHEMA) + "\n")
print(len(rows), "prompts written to teacher-requests.jsonl")
if not CONFIRM_SPEND:
    raise SystemExit("Files built, nothing sent. Re-run with --yes (or CONFIRM_SPEND = True in the notebook) to create the paid jobs.")


def wait(batch):
    while batch.status not in ("completed", "failed", "expired", "cancelled"):
        time.sleep(30)
        batch = client.batches.retrieve(batch.id)
    if batch.status != "completed":
        raise SystemExit(f"{batch.id} ended {batch.status}: {batch.errors}")
    return batch


def run_batch(path):
    f = client.files.create(file=open(path, "rb"), purpose="batch")
    return wait(client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h"))


# %% [markdown]
# ## 2. Run the teacher (batch)

# %%
teacher_batch = run_batch("teacher-requests.jsonl")
print("teacher answered", teacher_batch.request_counts.completed, "prompts")

# %% [markdown]
# ## 3. Turn the teacher's answers into training files
# `/files/distill` reads the batch results, keeps rows whose answer is valid JSON, and holds out a fifth.

# %%
distilled = client.post(
    "/files/distill",
    body={"results_file": teacher_batch.output_file_id, "require_json": True, "eval_fraction": 0.2},
    cast_to=object,
)
print(distilled["train_rows"], "training rows,", distilled["eval_rows"], "held out; dropped:", distilled["dropped"])

# %% [markdown]
# ## 4. Fine-tune the student (quote first)

# %%
request = {
    "model": STUDENT,
    "training_file": distilled["training_file"]["id"],
    "validation_file": distilled["validation_file"]["id"],
    "hyperparameters": {"n_epochs": 3},
}
quote = client.post("/fine_tuning/jobs", body={**request, "dry_run": True}, cast_to=object)
print("quote:", json.dumps(quote.get("quote"), indent=2))

job = client.fine_tuning.jobs.create(**request)
print(job.id, "costs at most $", job.gridline["quote"]["per_token"]["max_charge_usd"])
while job.status not in ("succeeded", "failed", "cancelled"):
    time.sleep(30)
    job = client.fine_tuning.jobs.retrieve(job.id)
if job.status != "succeeded":
    raise SystemExit(f"{job.id} ended {job.status}: {job.error}")
print("student:", job.fine_tuned_model)

# %% [markdown]
# ## 5. Score the student and its base on the held-out rows
# The held-out rows were never trained on. Agreement is with the teacher's answer; accuracy is against the dataset label.

# %%
held_out = [json.loads(l)["messages"] for l in client.files.content(distilled["validation_file"]["id"]).text.splitlines()]
MODELS = {"base": STUDENT, "student": job.fine_tuned_model}
with open("student-requests.jsonl", "w") as out:
    for arm, model in MODELS.items():
        for n, messages in enumerate(held_out):
            out.write(request_line(f"{arm}-{n}", model, messages[:-1], response_format=SCHEMA) + "\n")

student_batch = run_batch("student-requests.jsonl")
answers = {}
for line in client.files.content(student_batch.output_file_id).text.splitlines():
    row = json.loads(line)
    answers[row["custom_id"]] = row["response"]["body"]["choices"][0]["message"]["content"]


def intent(text):
    try:
        return json.loads(text)["intent"]
    except (ValueError, KeyError, TypeError):
        return None


teacher_intents = [intent(m[-1]["content"]) for m in held_out]
truth = [TRUE_LABEL.get(m[-2]["content"]) for m in held_out]
print(f"teacher vs dataset label: {sum(t == y for t, y in zip(teacher_intents, truth))} of {len(held_out)}")
for arm in MODELS:
    got = [intent(answers.get(f"{arm}-{n}", "")) for n in range(len(held_out))]
    agree = sum(g == t for g, t in zip(got, teacher_intents))
    right = sum(g == y for g, y in zip(got, truth))
    print(f"{arm}: agrees with teacher on {agree} of {len(held_out)}; matches dataset label on {right}")
