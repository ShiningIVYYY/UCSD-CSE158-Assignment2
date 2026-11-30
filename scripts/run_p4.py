"""Fit and evaluate P4 from the repository root: python -u scripts/run_p4.py."""

import argparse
import gc
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import SEED, build_dataset
from src.eval import evaluate, save_results
from src.models.bpr import BPR
from src.models.content_bpr import BASE, ContentBPR, build_item_features, prepare_cold_bpr
from src.models.itemknn import ItemKNN
from src.models.pop import Popularity

WARM_HASH = "d7de5bf460aa"
TARGETS = ("owned", "played")
COLD_MODELS = {
    "M5_pop_cold": (Popularity, {}),
    "M5_itemknn_cold": (ItemKNN, {"similarity": "jaccard", "n_neighbors": 2}),
    "M5_bpr_id_cold": (BPR, BASE),
    "M5_content_bpr_cold": (ContentBPR, BASE),
    "M5_content_only_cold": (ContentBPR, {**BASE, "use_gamma": False}),
    "M5_no_tags_cold": (ContentBPR, {**BASE, "fields": ("genres",)}),
    "M5_no_genres_cold": (ContentBPR, {**BASE, "fields": ("tags",)}),
}
WARM_MODELS = {"M5_content_bpr": (ContentBPR, BASE)}
PILOT_WARM_MODELS = {"M5_bpr_id_warm": (BPR, BASE), **WARM_MODELS}


def pilot_users(ds, count=4096):
    """Take complete histories for a fixed Steam user sample; retain the catalogue."""
    users = np.sort(np.random.default_rng(SEED).choice(ds.n_users, count, replace=False))
    mapping = np.full(ds.n_users, -1, dtype=np.int64)
    mapping[users] = np.arange(len(users))

    def select(frame):
        new_ids = mapping[frame.u.to_numpy()]
        selected = new_ids >= 0
        return frame.loc[selected].assign(u=new_ids[selected]).reset_index(drop=True)

    return replace(ds, n_users=len(users),
                   user2idx={user: j for j, user in enumerate(ds.idx2user[users])},
                   train=select(ds.train), val=select(ds.val), test=select(ds.test))


def cold_evaluation_dataset(ds):
    """Exclude users without any training history from the item-cold test."""
    warm_users = np.bincount(ds.train.u, minlength=ds.n_users) > 0
    return replace(ds, test=ds.test[warm_users[ds.test.u.to_numpy()]])


def save_catalogue(ds, directory):
    groups = {"all": np.arange(ds.n_items)}
    if len(ds.cold_items):
        groups["cold"] = ds.cold_items
        groups["train_seen"] = np.flatnonzero(ds.item_popularity())
    rows = []
    for fields in (("tags", "genres"), ("tags",), ("genres",)):
        matrix, vocab = build_item_features(ds.games, fields)
        for group, items in groups.items():
            rows.append(dict(features="+".join(fields), group=group, games=len(items),
                             vocabulary=len(vocab), coverage=(matrix[items].sum(1) > 0).mean(),
                             split_hash=ds.split_hash))
    pd.DataFrame(rows).to_csv(directory / "catalogue.csv", index=False)
    pd.DataFrame([dict(users=ds.n_users, games=ds.n_items, train=len(ds.train), val=len(ds.val),
                       test=len(ds.test), cold_games=len(ds.cold_items), split_hash=ds.split_hash,
                       played_share=pd.concat([ds.train.played, ds.val.played, ds.test.played]).mean())]
                 ).to_csv(directory / "dataset.csv", index=False)


def run_model(name, cls, kwargs, ds, eval_ds, directory, epochs, device):
    metric_file = directory / f"{name}.csv"
    metadata_file = directory / f"{name}_fit.csv"
    if metric_file.exists() and metadata_file.exists():
        old = pd.read_csv(metadata_file).iloc[0]
        if old.split_hash != ds.split_hash or old.epoch_cap != epochs:
            raise ValueError(f"Existing output for {name} uses a different split or budget")
        if set(pd.read_csv(metric_file).target) == set(TARGETS):
            print(f"{name}: reusing completed results", flush=True)
            return

    start = time.monotonic()
    print(f"Starting {name}", flush=True)
    cold = ds.cold_items
    fit = dict(name=name, split_hash=ds.split_hash, epoch_cap=epochs)
    if issubclass(cls, BPR):
        model = prepare_cold_bpr(cls(ds, device=device, **kwargs))
        model.fit(max_epochs=epochs)
        history = pd.DataFrame(model.history)
        history.to_csv(directory / f"{name}_history.csv", index=False)
        best = history.loc[history["val_ndcg@20"].idxmax()]
        fit.update(best_epoch=int(best.epoch), epochs_run=int(history.epoch.max()),
                   best_val_ndcg=best["val_ndcg@20"], device=str(model.device),
                   parameters=sum(p.numel() for p in model.params.values()))
        if len(cold):
            idx = torch.as_tensor(cold, device=model.device)
            for parameter in ("Q", "b"):
                if parameter in model.params and torch.count_nonzero(model.params[parameter][idx]):
                    raise RuntimeError(f"Cold item parameter {parameter} was updated")
    else:
        model = cls(ds, **kwargs)
    fit["fit_seconds"] = time.monotonic() - start
    for target in TARGETS:
        metrics, per_user = evaluate(model.score, eval_ds, split="test", target=target,
                                     item_subset=cold if len(cold) else None, return_per_user=True)
        save_results(name, metrics, "test", target, results_dir=str(directory))
        if len(cold):
            per_user[["u", "recall", "ndcg"]].to_csv(directory / f"{name}_{target}_users.csv",
                                                     index=False)
        print(f"{name} {target}: NDCG@20={metrics['ndcg@20']:.5f}, "
              f"Recall@20={metrics['recall@20']:.5f}", flush=True)
    pd.DataFrame([fit]).to_csv(metadata_file, index=False)


def paired_cold_deltas(directory):
    """User-paired bootstrap, using the same users across each model contrast."""
    rows = []
    reference = "M5_bpr_id_cold"
    for target in TARGETS:
        baseline = pd.read_csv(directory / f"{reference}_{target}_users.csv").set_index("u")
        indices = np.random.default_rng(SEED + 2).integers(0, len(baseline), (200, len(baseline)))
        for name in COLD_MODELS:
            if not name.startswith("M5_content") and not name.startswith("M5_no_"):
                continue
            scores = pd.read_csv(directory / f"{name}_{target}_users.csv").set_index("u")
            if not scores.index.equals(baseline.index):
                raise RuntimeError("Cold models must be evaluated on the same users")
            for column, label in (("recall", "recall@20"), ("ndcg", "ndcg@20")):
                delta = (scores[column] - baseline[column]).to_numpy()
                low, high = np.percentile(delta[indices].mean(1), [2.5, 97.5])
                rows.append(dict(model=name, reference=reference, target=target, metric=label,
                                 delta=delta.mean(), ci_low=low, ci_high=high))
    pd.DataFrame(rows).to_csv(directory / "paired_deltas_vs_id.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("both", "warm", "cold"), default="both")
    parser.add_argument("--pilot", action="store_true", help="Four epochs on a fixed sample of 4,096 Steam users")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    epochs = 4 if args.pilot else 100
    base = ROOT / "results" / ("p4_pilot_4096" if args.pilot else "p4")
    for split in ("warm", "cold"):
        if args.split not in ("both", split):
            continue
        is_cold = split == "cold"
        ds = build_dataset(cold_item_frac=0.1 if is_cold else 0.0)
        print(ds, flush=True)
        if not is_cold and ds.split_hash != WARM_HASH:
            raise ValueError(f"Warm split differs from the P3 results ({WARM_HASH})")
        if is_cold and (np.isin(ds.train.i, ds.cold_items).any()
                        or np.isin(ds.val.i, ds.cold_items).any()):
            raise RuntimeError("Held-out items appeared in training or validation")
        if args.pilot:
            ds = pilot_users(ds)
            print(f"Pilot: {ds}", flush=True)
        directory = base / split
        directory.mkdir(parents=True, exist_ok=True)
        save_catalogue(ds, directory)
        eval_ds = cold_evaluation_dataset(ds) if is_cold else ds
        if is_cold:
            print(f"Excluded {ds.test.u.nunique() - eval_ds.test.u.nunique()} "
                  "test users without train history", flush=True)
        models = PILOT_WARM_MODELS if args.pilot else WARM_MODELS
        if is_cold:
            models = COLD_MODELS
        for name, (cls, kwargs) in models.items():
            run_model(name, cls, kwargs, ds, eval_ds, directory, epochs, args.device)
        if is_cold:
            paired_cold_deltas(directory)
        del eval_ds, ds
        gc.collect()


if __name__ == "__main__":
    main()
