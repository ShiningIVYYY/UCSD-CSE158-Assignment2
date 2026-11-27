"""Train P3's final BPR models concurrently and save checkpoints for notebooks/bpr_P3.ipynb.

Why: one k=256 model leaves the GPU ~half idle (Python overhead per batch + the CPU-side
validation every 2 epochs). Training several models in *threads of one process* fills those
gaps while loading the dataset only once (separate processes would each need ~1.7 GB RAM).
Each model has its own torch.Generator and evaluate() uses local RNGs, so concurrent
training gives the same models as training them one after another (up to GPU float
non-determinism, which exists either way).

The notebook loads ``checkpoints/p3/<name>.pt`` only if the stored config equals its own
FINAL config, otherwise it trains the model itself - so the notebook stays self-contained.
Uses ds.train for training and ds.val for early stopping; never touches the test split.

    .venv\\Scripts\\python.exe -u scripts/train_final_p3.py [--workers 3] [names ...]
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import build_dataset         # noqa: E402
from src.models.bpr import BPR             # noqa: E402

MAX_EPOCHS = 100
BASE = {"k": 256, "lam": 1e-3, "lr": 0.002}
# must stay identical to FINAL in notebooks/bpr_P3.ipynb (the notebook checks it)
FINAL = {
    "M2_bpr":             {**BASE, "neg": "uniform"},
    "M3_bpr_pop":         {**BASE, "neg": "pop", "alpha": 0.25},
    "M3b_bpr_hard":       {**BASE, "neg": "uniform", "n_neg": 8},
    "M4_bpr_multilevel":  {**BASE, "neg": "uniform", "n_neg": 8, "multilevel": True, "p_ext": 0.9},
    "M4_abl_no_unplayed": {**BASE, "neg": "uniform", "n_neg": 8, "multilevel": True, "p_ext": 0.9, "level_map": {1: 2}},
    "M4_abl_no_rec":      {**BASE, "neg": "uniform", "n_neg": 8, "multilevel": True, "p_ext": 0.9, "level_map": {3: 2}},
    "M4w_bpr_weighted":   {**BASE, "neg": "uniform", "n_neg": 8, "playtime_weight": True},
}
# longest first (sweep minutes), so the slow M3 does not start last
ORDER = ["M3_bpr_pop", "M2_bpr", "M4w_bpr_weighted", "M3b_bpr_hard",
         "M4_abl_no_unplayed", "M4_bpr_multilevel", "M4_abl_no_rec"]
CKPT_DIR = ROOT / "checkpoints" / "p3"


def train_one(ds, name):
    t0 = time.time()
    m = BPR(ds, **FINAL[name]).fit(max_epochs=MAX_EPOCHS, verbose=False)
    ckpt = {"name": name, "config": FINAL[name], "max_epochs": MAX_EPOCHS,
            "split_hash": ds.split_hash,
            "params": {k: v.detach().cpu() for k, v in m.params.items()},
            "history": m.history, "best_val_ndcg": m.best_val_ndcg,
            "minutes": (time.time() - t0) / 60}
    torch.save(ckpt, CKPT_DIR / f"{name}.pt")
    best = max(m.history, key=lambda h: h["val_ndcg@20"])
    del m
    torch.cuda.empty_cache()
    return f"{name:18s} best val NDCG@20 {ckpt['best_val_ndcg']:.4f} at epoch {best['epoch']:3d} " \
           f"({ckpt['minutes']:.1f} min)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=ORDER)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ds = build_dataset()
    print(f"split_hash {ds.split_hash}; training {len(a.names)} models with {a.workers} threads", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(train_one, ds, n): n for n in a.names}
        for f in as_completed(futs):
            print(f.result(), f"[{(time.time() - t0) / 60:.1f} min elapsed]", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
