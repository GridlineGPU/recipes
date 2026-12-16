# HANDOFF.md: Claude Code spec for the recipes repo draft

Draft lives at `/workspace/gridline-devrel/week1/recipes/` (box) and is **not** pushed anywhere. Goal: validate and finish recipes 1 and 2 and the Colab notebook so the repo can launch publicly once both recipes run cleanly and Akshit approves. Do not push, publish or create the GitHub repo `GridlineGPU/recipes` without Akshit's explicit go.

## Hard rules
- Public wording: only the PUBLIC-NOW descriptor (in README.md, verbatim). Do not add full-weight export, nearline or real-time wording anywhere.
- Never mention a signup/free credit. Never call RFT "beta" or "live" (no RFT in these recipes; keep it that way).
- Descriptors name method categories only. No invented prices, endpoints or benchmark numbers: scripts print their own results; READMEs claim none.
- Never commit `GRIDLINE_TOKEN`, `*.jsonl` outputs or notebook outputs containing job ids you do not want public (strip outputs before commit).

## Layout
- `README.md`, `LICENSE` (Apache-2.0), `requirements.txt`, `.gitignore`
- `recipes/01-finetune-classifier-lora/{README.md,finetune_classifier.py,notebook.ipynb}`
- `recipes/02-distill-large-to-small/{README.md,distill.py}`
- `tools/make_notebook.py`: regenerates the notebook from the percent-format script. Edit the .py, then regenerate; do not hand-edit the .ipynb.

## What I verified on the box (no API calls made)
- Both scripts pass `python -m py_compile`; the notebook is valid nbformat 4 and its code cells parse.
- Every API call used is documented at gridlinegpu.com/docs (fine-tuning, batch-api, distillation, cookbooks) and mirrors the two live cookbook scripts (`fine_tune_classifier.py`, `distill.py`).
- gridline-mcp README read (tools, `confirm_spend`, base URL). The private gridline-gpu repo was not readable from the box (raw README 404 unauthenticated), so docs on the live site were the source of truth. **Check the gridline-gpu README/docs for anything contradicting the scripts.**

## Run (needs a funded Gridline account; Akshit confirms the spend)
1. `cd recipes/01-finetune-classifier-lora && python finetune_classifier.py` (no spend: prints quote). Compare the quote with the pricing page.
2. After Akshit OKs the quoted cost: `python finetune_classifier.py --yes`. Keep the printed "N of M right" lines for the launch post; do not round or embellish.
3. Same for `recipes/02-distill-large-to-small/distill.py` (first with the default `N_PROMPTS = 600`).
4. Open the notebook in Colab (Secrets: `GRIDLINE_TOKEN`), run top to bottom with `CONFIRM_SPEND = True`. Colab runtime is CPU only; that is fine, no GPU is used locally.

## Verify
- [ ] Banking77 loads (`PolyAI/banking77`, `label` feature names) and the `datasets` version in Colab does not need `trust_remote_code`.
- [ ] `dry_run` via `client.post("/fine_tuning/jobs", body={..., "dry_run": True})` accepts `method` and `validation_file` together, and the response keys `quote` and `credit_check` exist as in the docs.
- [ ] `method={"type":"supervised","supervised":{"adapter":"lora","hyperparameters":{"n_epochs":3}}}` is accepted for `qwen3.5-9b` through the openai SDK (SDK type checks may need `extra_body`); `seed` accepted at top level.
- [ ] `job.gridline["quote"]["per_token"]["max_charge_usd"]` and `job.gridline["result"]["eval_loss_before"/"eval_loss"]` exist (copied from the live cookbook; confirm for the LoRA-explicit path).
- [ ] Mixed batch (base + `ft:` model of the same base) completes; `custom_id` parsing works; `max_tokens: 24` is enough for the longest Banking77 label with no thinking preamble from `qwen3.5-9b`.
- [ ] Base-arm prompt (label list) vs tuned-arm prompt (short): decide whether this asymmetry is the story to tell or whether both arms should share one prompt. If you change it, update both READMEs.
- [ ] Recipe 2: 77-value `enum` in `response_format` json_schema is accepted by `qwen3.8-27b` batches; `/files/distill` returns `training_file`, `validation_file`, `train_rows`, `eval_rows`, `dropped`; model ids `qwen3.8-27b` and `qwen3.5-9b` still in the models list (<https://gridlinegpu.com/docs/models>).
- [ ] Teacher-vs-dataset-label line prints sensibly (user text used as the key into `TRUE_LABEL`; duplicates in Banking77 text with different labels would skew it slightly).
- [ ] Licence check: PolyAI/banking77 is CC BY 4.0 (attribution is in the README); confirm the base models' licences in the docs models table and that nothing in the repo redistributes weights or data.
- [ ] Both scripts run unchanged as plain `python x.py --yes` and in Colab.
- [ ] Strip notebook outputs, run `jupyter nbconvert --clear-output`, confirm the Colab badge URL once the repo exists.

## Open TODOs (need a human or Engineering)
- TODO repo name: `GridlineGPU/recipes` is a proposal. The Colab badge and README clone URL assume it.
- TODO "Getting access" link: README points at the Getting-access section of /docs/batch-api because `/docs/quickstart` is 404 on the live site. Swap in the right quickstart URL if one exists.
- TODO batch dry run: the batch docs mention a dry-run warning for context length but I did not find its request syntax; no batch quote is printed. Add one if Engineering documents it.
- TODO Engineering: the MCP README mentions a starter credit; keep it out of every public recipe/README copy (not referenced here).
- TODO recipes 3 to 5 (RFT, structured extraction, evaluate-a-fine-tune) are not drafted. RFT wording must not use "beta" or "live".
- TODO HF notebooks/model cards come later; each upload needs Akshit's approval.
- TODO Benchmark Lab to supply measured cost/eval numbers before any claim is made in a post.

## Definition of done for launch (Akshit approves each step)
Both recipes run cleanly end to end on a real account; outputs recorded in the PR description (not in the README as marketing claims); repo created private first; Akshit reviews; Kartik reviews public wording; then make public.
