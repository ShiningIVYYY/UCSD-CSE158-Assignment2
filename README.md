# UCSD CSE 158/258 Fall 2026 — Assignment 2

**Owned ≠ Played: predicting which Steam games users actually play**

Top-K game recommendation on the Steam Australian users–items data, evaluated at two levels
(owned / played), with popularity, ItemKNN, BPR-MF, multi-level BPR and content-aware BPR models.

> **Teammates: start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (setup, Git workflow, your tasks, deadlines).

## Setup

```bash
pip install -r requirements.txt
nbstripout --install        # strips notebook outputs on commit (avoids merge conflicts)
./scripts/download.sh       # downloads data into data/ (git-ignored)
python -m src.data          # builds the split; must print split_hash=d7de5bf460aa
```

Note: the `.json.gz` files are **Python literals, not strict JSON** — parse each line with `ast.literal_eval`.

## Layout

```
data/            raw data (git-ignored)
src/data.py      loading, 5-core filtering, id mapping, metadata join, fixed split   (P1, done)
src/task_b.py    Task B features + logistic regression (P1, done)
src/eval.py      full-ranking Recall/NDCG@K, AUC, sampled HR/NDCG, coverage, bootstrap CI (P2, done)
src/models/      pop.py + itemknn.py (done); bpr.py, content_bpr.py (P3/P4)
notebooks/       eda_P1.ipynb (§2), taskB_P1.ipynb (Task B), eval_P2.ipynb (§1, §4, M0-M1)
scripts/         download.sh, export_workbook.sh (run + export HTML), check_submission.py, make_summary.py
results/         one CSV per model, shared schema (below)
slides/
workbook.ipynb   final submission notebook (merged by P1 only)
```

## Team conventions

- **Random seed:** `158` everywhere. The train/val/test split is generated once by `src/data.py` and never changed.
- **Model interface:** every model exposes `score_fn(user_idx: np.ndarray) -> np.ndarray` of shape `[n_users, n_items]`, and is evaluated only through `src.eval.evaluate(score_fn, split, k)`.
- **Results schema:** `results/<model>.csv` with columns `model,split,target,metric,value,ci_low,ci_high`. Slide numbers are copied from these files.
- **No leakage:** popularity, co-occurrence, user genre affinity etc. are computed from the training split only. Tune on `val`; run `test` once.
- **Git:** work on your own branch (`p1-data`, `p2-eval`, `p3-bpr`, `p4-content`), open a PR into `main`. Put shared logic in `.py` files, not in someone else's notebook.

## Roles

| | Owner | Sections |
|---|---|---|
| P1 | Data & integration (leader) | §2 EDA, Task B, final notebook, video edit |
| P2 | Evaluation | §1 Task, §4 Evaluation, Pop + ItemKNN |
| P3 | Latent factor models | §3 BPR-MF, negative sampling, multi-level BPR |
| P4 | Content & related work | §3 content-aware BPR, cold start, §5 Related work |

## Key dates (confirm on Gradescope)

| Date | Gate |
|---|---|
| Wed 11/25 18:00 | `src/data.py` + frozen split, `src/eval.py` API + popularity numbers |
| Sat 11/28 | Results frozen in `results/*.csv`; team call |
| Mon 11/30 | Videos recorded, notebook merged, HTML exported |
| Tue 12/1 noon | Submit `workbook.html` + `video_url.txt` |
| Week 11 | Everyone submits their own peer grading (`responses.txt`) |

Plan: https://claude.ai/artifact/JyDZn8z1xkVpTakLewAJ8R
