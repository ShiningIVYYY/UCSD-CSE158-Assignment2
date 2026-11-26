"""Collect results/*.csv into results/summary.csv and print slide-ready tables.

Run from the repo root after everyone has saved their test results (11/28 freeze):
    python scripts/make_summary.py
"""
import os
import sys

sys.path.insert(0, os.path.abspath("."))
from src.eval import RESULTS_DIR, load_results, summary_table  # noqa: E402

METRICS = ("recall@20", "ndcg@20", "auc", "hr@10_s100", "coverage@20", "avg_pop@20")

if __name__ == "__main__":
    df = load_results()
    df.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(f"wrote results/summary.csv ({len(df)} rows, {df.model.nunique()} models)\n")
    for target in ("owned", "played"):
        t = summary_table("test", target, metrics=METRICS)
        print(f"=== test, target = {target} ===")
        print(t.to_string())
        print()
