"""Run BPR configurations on the validation split and log them (P3).

    python scripts/sweep_bpr.py '{"name":"M2","k":32,"lr":0.005}' '{"name":"M3","neg":"pop","alpha":0.5}'

Each argument is a JSON dict of BPR keyword arguments plus an optional "name" and
"max_epochs". Every config is trained with early stopping on val NDCG@20 (owned), then
evaluated on val for both targets (5,000 users, no bootstrap) and appended to
results/sweeps/p3_sweep.csv. The test split is never touched here.
"""
import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import build_dataset          # noqa: E402
from src.eval import evaluate               # noqa: E402
from src.models.bpr import BPR              # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "sweeps", "p3_sweep.csv")


def main():
    ds = build_dataset()
    for arg in sys.argv[1:]:
        cfg = json.loads(arg)
        name = cfg.pop("name", "bpr")
        max_epochs = cfg.pop("max_epochs", 40)
        if "level_map" in cfg:
            cfg["level_map"] = {int(a): int(b) for a, b in cfg["level_map"].items()}
        t0 = time.time()
        m = BPR(ds, **cfg).fit(max_epochs=max_epochs, verbose=False)
        row = {"name": name, "config": json.dumps(cfg), "best_epoch": max(m.history, key=lambda h: h["val_ndcg@20"])["epoch"],
               "epochs_run": m.history[-1]["epoch"], "minutes": round((time.time() - t0) / 60, 2)}
        for target in ("owned", "played"):
            r = evaluate(m.score, ds, split="val", target=target, n_users=5000, n_boot=0)
            for met in ("ndcg@20", "recall@20", "auc", "coverage@20", "avg_pop@20"):
                row[f"{target}_{met}"] = round(r[met], 4)
        print(name, cfg, {k: v for k, v in row.items() if k.endswith(("ndcg@20", "coverage@20")) or k == "best_epoch"}, flush=True)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)


if __name__ == "__main__":
    main()
