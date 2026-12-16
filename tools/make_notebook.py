"""Build a Colab notebook from a percent-format script (# %% / # %% [markdown]).

  python tools/make_notebook.py recipes/01-finetune-classifier-lora/finetune_classifier.py \
      recipes/01-finetune-classifier-lora/notebook.ipynb --badge-path recipes/01-finetune-classifier-lora/notebook.ipynb
"""
import argparse
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--badge-path", required=True)
ap.add_argument("--repo", default="GridlineGPU/recipes")  # TODO: confirm final repo name before launch
args = ap.parse_args()

text = open(args.src).read()
parts = re.split(r"^# %%(?: (\[markdown\]))?\n", text, flags=re.M)  # [preamble, marker, body, marker, body, ...]


def src(block):
    lines = block.rstrip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def code_cell(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source}


badge = (
    "[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
    f"(https://colab.research.google.com/github/{args.repo}/blob/main/{args.badge_path})"
)
cells = []
for marker, body in zip(parts[1::2], parts[2::2]):
    if marker:
        md = "\n".join(re.sub(r"^# ?", "", l) for l in body.rstrip("\n").split("\n"))
        if not cells:  # title cell: put the badge right under the H1
            head, _, rest = md.partition("\n")
            md = head + "\n\n" + badge + "\n" + rest
        cells.append({"cell_type": "markdown", "metadata": {}, "source": src(md)})
    else:
        if not any(c["cell_type"] == "code" for c in cells):
            cells.append(code_cell(["%pip install -q -U openai datasets"]))
        body = body.replace(
            'CONFIRM_SPEND = os.environ.get("CONFIRM_SPEND") == "1" or "--yes" in sys.argv',
            "CONFIRM_SPEND = False",
        )
        cells.append(code_cell(src(body)))

nb = {
    "cells": cells,
    "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"
json.dump(nb, open(args.dst, "w"), indent=1)
print("wrote", args.dst, len(cells), "cells")
