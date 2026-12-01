"""Appendix for workbook.ipynb: the core functions from src/, copied verbatim as markdown.

The submitted workbook.html is read without the src/ folder, so the central pieces of the
implementation are reproduced here. build_workbook.py calls appendix_cells(); running this
file with --append adds the appendix to an already-executed workbook.ipynb without re-running it.
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "# Appendix: core source code"

# (file, [top-level names or Class.method], one-line description)
SECTIONS = [
    ("src/data.py", ["kcore", "_split_hash", "build_dataset"],
     "Shared pre-processing: 5-core filter, per-user 80/10/10 split, split hash (§2.2)."),
    ("src/eval.py", ["evaluate"],
     "The single evaluation function every model goes through: masking, NDCG/Recall@K, AUC, "
     "sampled HR@10, bootstrap CIs (§1.1, §4.1)."),
    ("src/models/itemknn.py", ["ItemKNN"], "M1 ItemKNN (§3.2)."),
    ("src/models/bpr.py", ["BPR._scores_and_reg", "BPR._sample_not_owned", "BPR._sample_hard_not_owned",
                           "BPR.sample_negatives", "BPR.train_epoch"],
     "BPR-MF: pairwise score, uniform / popularity / hard negative sampling, multi-level pairs "
     "(M2, M3, M3b, M4, M4w; §3.3)."),
    ("src/models/propensity.py", ["PlayPropensity"], "M4p play-propensity reranker (§3.3)."),
    ("src/models/content_bpr.py", ["build_item_features", "ContentBPR"],
     "M5 content-aware BPR (§3.4)."),
    ("src/task_b.py", ["_smoothed_rate", "TaskBFeatures", "fit_logreg"],
     "Task B features and logistic regression (§3.5)."),
]


def _source(path: Path, names):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    tree = ast.parse(text)
    top = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    chunks = []
    for name in names:
        if "." in name:
            cls, meth = name.split(".")
            node = next(n for n in top[cls].body if isinstance(n, ast.FunctionDef) and n.name == meth)
        else:
            node = top[name]
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        body = lines[start - 1:node.end_lineno]
        if "." in name:                                   # method: drop the class indentation
            body = [l[4:] if l.startswith("    ") else l for l in body]
            body.insert(0, f"# {name}")
        chunks.append("\n".join(body))
    return "\n\n\n".join(chunks)


def appendix_cells():
    """List of (markdown_text, "markdown") tuples, the same shape build_workbook.py uses."""
    cells = [(f"{MARKER}\n\nThe notebook imports these functions from `src/`. Their code is copied "
              "here unchanged so the implementation can be read without the repository. "
              "Only the core pieces are shown; helpers and docstring-only wrappers are left out.",
              "markdown")]
    for k, (rel, names, desc) in enumerate(SECTIONS, 1):
        code = _source(ROOT / rel, names)
        cells.append((f"## A.{k} `{rel}`\n\n{desc}\n\n```python\n{code}\n```", "markdown"))
    return cells


if __name__ == "__main__" and "--append" in sys.argv:
    path = ROOT / "workbook.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["cells"] = [c for c in nb["cells"]
                   if not (c["cell_type"] == "markdown" and "".join(c["source"]).startswith(("# Appendix: core", "## A.")))]
    for text, kind in appendix_cells():
        nb["cells"].append({"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"appended {len(appendix_cells())} appendix cells; workbook has {len(nb['cells'])} cells")
