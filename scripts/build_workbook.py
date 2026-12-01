"""Assemble workbook.ipynb from the section notebooks (run from the repo root).

    python scripts/build_workbook.py          # writes workbook.ipynb (no outputs)
    bash scripts/export_workbook.sh           # executes it and exports workbook.html

The section notebooks in notebooks/ stay the editable sources; this script copies their cells
in rubric order (1 task, 2 EDA, 3 modeling, 4 evaluation, 5 related work), adds the linking
text and the cross-model analyses in scripts/workbook_cells/, and rewrites paths that assume
the notebook runs from notebooks/ (the workbook runs from the repository root).
"""
from __future__ import annotations

import json
import sys
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
EXTRA = ROOT / "scripts" / "workbook_cells"


def load(name):
    with open(NB / f"{name}.ipynb", encoding="utf-8") as f:
        return [("".join(c["source"]), c["cell_type"]) for c in json.load(f)["cells"]]


SRC = {n: load(n) for n in ["eval_P2", "eda_P1", "bpr_P3", "content_P4", "taskB_P1"]}

# notebooks run from notebooks/, the workbook from the repository root
PATH_FIXES = [
    ('os.path.abspath("..")', 'os.path.abspath(".")'),
    ('"../results', '"results'),
    ("'../results", "'results"),
    ("](../src/", "](src/"),
    ("](../notebooks/", "](notebooks/"),
]
# the same variable name is used by P2 and P3 for different things
RENAMES = {"eval_P2": [("test_per_user", "p2_test_per_user")]}


# P3's notebook numbers its own sections 1-6; in the workbook they live in 3.3 and 4.2
P3_REFS = [
    (r"\(3\.(\d)\)", r"(3.3.3.\1)"),
    (r"[Ss]ection 3\.(\d)", r"Section 3.3.3.\1"),
    (r"\(4\.1\)", "(3.3.4)"),
    (r"[Ss]ection 4\.1", "Section 3.3.4"),
    (r"\(4\.3\)", "(Section 4.2.2)"),
    (r"until section 4\b", "until Section 4.2"),
    (r"[Ss]ection 4\b(?!\.)", "Section 3.3.4"),
    (r"[Ss]ection 2\b(?!\.)", "Section 3.3.2"),
    (r"\nContents: \*\*1\*\*.*?\n\n", "\n\n"),
]


def fix(text, nb):
    for a, b in PATH_FIXES:
        text = text.replace(a, b)
    if nb == "bpr_P3":
        for a, b in P3_REFS:
            text = re.sub(a, b, text, flags=re.S)
    for a, b in RENAMES.get(nb, []):
        text = re.sub(rf"\b{a}\b", b, text)
    # discussion cells were marked as drafts while the team reviewed them
    text = re.sub(r"\*\*Discussion \(draft[^)]*\):\*\*", "**Discussion:**", text)
    return text


def extra(name):
    """scripts/workbook_cells/<name>.md or .py -> (source, type)."""
    for ext, kind in ((".md", "markdown"), (".py", "code")):
        p = EXTRA / f"{name}{ext}"
        if p.exists():
            return p.read_text(encoding="utf-8").rstrip("\n"), kind
    raise FileNotFoundError(name)


def take(nb, idx, retitle=None):
    """Cells idx (list or range) of notebook nb; retitle maps old heading line -> new."""
    out = []
    for i in idx:
        text, kind = SRC[nb][i]
        text = fix(text, nb)
        for old, new in (retitle or {}).items():
            if text.startswith(old):
                text = new + text[len(old):]
        out.append((text, kind))
    return out


def md(text):
    return [(text.strip("\n"), "markdown")]


cells = []
add = cells.extend

# ---------------------------------------------------------------- title and roadmap
add([extra("00_title"), extra("01_setup")])

# ---------------------------------------------------------------- 1. predictive task
add(md("# 1. Predictive task"))
add(take("eval_P2", [1], {"## §1 The predictive task": "## 1.1 Task, targets, metrics and validity checks"}))
add([extra("10_task_numbers_md"), extra("10_task_numbers")])

# ---------------------------------------------------------------- 2. EDA
add(md("# 2. Exploratory analysis, data collection and pre-processing"))
add(take("eda_P1", range(1, 29)))

# ---------------------------------------------------------------- 3. modeling
add(md("# 3. Modeling"))
add([extra("30_ladder")])
add(md("## 3.2 Baselines: popularity (M0) and ItemKNN (M1)\n\n"
       "Setup for the baseline and evaluation cells (P2's code), then the validation-only model "
       "selection for both baseline families."))
add(take("eval_P2", [2]))
add(take("eval_P2", range(7, 17), {"## §4.2 M0: popularity baselines (validation)": "### 3.2.1 M0: popularity (validation)",
                                    "## §4.3 M1: ItemKNN (validation, hyper-parameter search)": "### 3.2.2 M1: ItemKNN (validation, hyper-parameter search)",
                                    "### Ablation:": "### 3.2.3 Ablation:"}))
add(md("## 3.3 Latent-factor models: BPR-MF, negative sampling, multi-level BPR and play propensity (M2–M4)"))
p3 = take("bpr_P3", range(0, 42))
# P3's notebook title becomes a sub-introduction
p3[0] = (re.sub(r"^# .*\n", "", p3[0][0]).replace("**Owner: P3.** ", ""), "markdown")
p3 = [(t.replace("## 1. Setup", "### 3.3.1 Setup", 1)
        .replace("## 2. Why BPR, and what signal each model is trained on", "### 3.3.2 Why BPR, and what signal each model is trained on", 1)
        .replace("### Play propensity:", "#### Play propensity:", 1)
        .replace("## 3. Hyper-parameter search (validation split only)", "### 3.3.3 Hyper-parameter search (validation split only)", 1)
        .replace("## 4. Final models: train once, evaluate once on test", "### 3.3.4 Final models: train once (test is used in Section 4)", 1)
        .replace("### 4.1 Propensity rerankers", "#### Propensity rerankers", 1), k) for t, k in p3]
p3 = [(re.sub(r"^### 3\.(\d) ", r"#### 3.3.3.\1 ", t) if k == "markdown" else t, k) for t, k in p3]
add(p3)
add(md("## 3.4 Content-aware BPR (M5)"))
p4 = take("content_P4", [1, 2])
p4[0] = (p4[0][0].replace("### 3.5 Content-aware BPR (M5)\n", "", 1), "markdown")
# the trade-off table is shown once, in 3.6
p4_text, p4_table = p4[0][0].split("| Model | Learned parameters")[0], None
p4[0] = (p4_text.rstrip() + "\n\nThe trade-offs between all model families are summarised in Section 3.6.", "markdown")
add(p4)
add(md("## 3.5 Task B: will an owned game be played? (logistic regression)"))
tb = take("taskB_P1", range(0, 16), {"# Task B — Owned but never played: will a user play a game they own?":
                                     "### 3.5.1 Owned but never played: will a user play a game they own?"})
tb_n = iter(range(2, 20))
tb = [(re.sub(r"^## (.*)", lambda m: f"### 3.5.{next(tb_n)} {m.group(1)}", t, flags=re.M) if k == "markdown" else t, k)
      for t, k in tb]
tb[0] = (tb[0][0].replace("**Owner: P1.** ", ""), "markdown")
add(tb)
add([extra("36_tradeoffs"), extra("36_tradeoffs_cost")])

# ---------------------------------------------------------------- 4. evaluation
add(md("# 4. Evaluation"))
add(take("eval_P2", range(3, 7), {"## §4.1 Evaluation protocol (`src/eval.py`)": "## 4.1 Protocol and metric choice (`src/eval.py`)"}))
add([extra("41_metric_choice")])
add(md("## 4.2 Test results\n\n### 4.2.1 Baselines (M0, M1)"))
add(take("eval_P2", range(17, 25), {"## §4.4 Test results (each final model evaluated once)": "#### Baselines on test"}))
add(md("### 4.2.2 Latent-factor models (M2–M4) on test"))
add(take("bpr_P3", range(42, 56), {"### 4.2 Test evaluation — run exactly once": "#### Test evaluation (run exactly once)",
                                   "### 4.3 Where do the played gains come from?": "#### Where do the played gains come from?",
                                   "## 5. Results (test split)": "### 4.2.3 All models on test"}))
add(md("### 4.2.4 Content-aware BPR (M5) on the warm test split"))
add(take("content_P4", [3]))
add([extra("42_main_table_md"), extra("42_main_table"), extra("43_significance_md"), extra("43_significance"),
     extra("43_significance_after")])
add(md("## 4.3 Sampled vs. full-ranking metrics"))
add(take("eval_P2", range(25, 28), {"## §4.5 Sampled vs. full-ranking metrics": "### 4.3.1 Across ItemKNN configurations"}))
add([extra("44_tau_final_md"), extra("44_tau_final"), extra("44_tau_final_after")])
add(take("eval_P2", range(28, 35), {"## §4.6 Who benefits? Segments and popularity bias": "## 4.4 Who benefits? Segments and popularity bias"}))
add([extra("45_segments_all_md"), extra("45_segments_all"), extra("45_segments_all_after")])
add(md("## 4.5 Item cold start and feature ablations (M5)"))
add(take("content_P4", [4, 5], {"#### P4 item cold-start evaluation and feature ablations": "### Protocol"}))
add([extra("45_cold_discussion")])
add(md("## 4.6 Qualitative checks: real recommendation lists"))
add(take("eval_P2", range(35, 38), {"## §4.7 Qualitative check: one user's recommendations": "### 4.6.1 Popularity vs ItemKNN for one user"}))
add(take("bpr_P3", range(57, 60), {"## 6. Example recommendations": "### 4.6.2 M3b vs the play-oriented models (M4, M4p)"}))
add(md("## 4.7 Caveats"))
add(take("bpr_P3", [56]))

# ---------------------------------------------------------------- 5. related work
add(take("content_P4", [6], {"## 5. Related work": "# 5. Related work\n\n## 5.1 Steam studies and how our numbers compare"}))
add(md("## 5.2 Method papers behind our models and evaluation"))
add(take("bpr_P3", [55]))
add([extra("50_methods")])

# ---------------------------------------------------------------- conclusion
add([extra("60_conclusion")])

# ---------------------------------------------------------------- appendix: core src/ code
sys.path.insert(0, str(ROOT / "scripts"))
from workbook_appendix import appendix_cells  # noqa: E402
add(appendix_cells())

nb = {
    "cells": [{"cell_type": k, "metadata": {}, "source": t.splitlines(keepends=True),
               **({"outputs": [], "execution_count": None} if k == "code" else {})} for t, k in cells],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5,
}
with open(ROOT / "workbook.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(f"workbook.ipynb: {len(cells)} cells")
