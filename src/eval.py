"""Shared evaluation protocol. Every model is evaluated ONLY through ``evaluate``.

    from src.eval import evaluate, save_results
    m = evaluate(model.score, ds, split="val", k=20, target="owned")
    save_results("bpr_uniform", m, split="test", target="played")

A model is any ``score_fn(user_idx: np.ndarray) -> np.ndarray[len(user_idx), n_items]``
(higher = more recommended). Items the user owns outside the evaluated split are
masked automatically; the model does not need to do it.

Protocol
--------
* **Users.** Up to ``n_users`` users (default 10,000) with at least one relevant item
  in the split, drawn with a fixed seed, so every model sees the same users.
* **Candidates.** All items except those the user owns in *other* splits (train, and
  val when evaluating test). Held-out items that are not relevant stay in the
  candidate set as non-relevant: for ``target="played"`` this means a model must rank
  the held-out games the user *played* above held-out games they own but never played.
* **Relevant items.** ``target="owned"``: all held-out items; ``target="played"``: held-out
  items with ``played``. ``item_subset`` further restricts relevance (e.g. cold or
  long-tail items).
* **Full-ranking metrics** (averaged per user): Recall@K = hits / min(K, #relevant),
  NDCG@K with binary relevance, and AUC over all (relevant, non-relevant) candidate pairs.
* **Sampled metrics** (for comparison with SASRec, Kang & McAuley 2018): one random
  relevant item per user ranked against 100 uniformly sampled non-relevant candidates;
  HR@10 and NDCG@10.
* **Beyond accuracy:** catalogue coverage@K, mean popularity of recommended items
  (share of training users owning them), and the long-tail share of recommendations.
* **Uncertainty:** 95% percentile bootstrap intervals, resampling users.
"""
from __future__ import annotations

import glob
import os
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

from .data import SEED, SteamDataset

ScoreFn = Callable[[np.ndarray], np.ndarray]
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
PER_USER_METRICS = ["recall", "ndcg", "auc", "hr_s100", "ndcg_s100"]


def _owned_matrix(ds: SteamDataset, frames) -> sp.csr_matrix:
    df = pd.concat(frames)
    return sp.csr_matrix((np.ones(len(df), dtype=bool), (df.u.values, df.i.values)),
                         shape=(ds.n_users, ds.n_items))


def tail_items(ds: SteamDataset, head_frac: float = 0.2) -> np.ndarray:
    """Items outside the most popular ``head_frac`` of the catalogue (by training owners)."""
    pop = ds.item_popularity()
    order = np.argsort(-pop, kind="stable")
    return np.sort(order[int(head_frac * ds.n_items):])


def eval_users(ds: SteamDataset, split: str = "val", target: str = "owned",
               n_users: Optional[int] = 10_000, item_subset: Optional[np.ndarray] = None,
               seed: int = SEED) -> np.ndarray:
    """The (deterministic) users evaluated for this split/target."""
    rel = ds.split(split)
    if target == "played":
        rel = rel[rel.played]
    if item_subset is not None:
        rel = rel[np.isin(rel.i.values, item_subset)]
    users = np.unique(rel.u.values)
    if n_users is not None and len(users) > n_users:
        users = np.sort(np.random.default_rng(seed).choice(users, n_users, replace=False))
    return users


def evaluate(score_fn: ScoreFn, ds: SteamDataset, split: str = "val", k: int = 20,
             target: str = "owned", n_users: Optional[int] = 10_000,
             item_subset: Optional[np.ndarray] = None, n_boot: int = 200,
             batch_size: int = 1024, seed: int = SEED,
             return_per_user: bool = False):
    """Evaluate ``score_fn`` on ``split`` ("val" or "test").

    Returns a dict ``{metric: value, metric_ci_low: ..., metric_ci_high: ...}``; with
    ``return_per_user=True`` returns ``(dict, per_user_DataFrame)``.
    """
    assert split in ("val", "test") and target in ("owned", "played")
    held = ds.split(split)
    other = [ds.train] + ([ds.val] if split == "test" else [ds.test])
    masked = _owned_matrix(ds, other)                       # owned outside this split
    rel_df = held[held.played] if target == "played" else held
    if item_subset is not None:
        rel_df = rel_df[np.isin(rel_df.i.values, item_subset)]
    relevant = _owned_matrix(ds, [rel_df])

    users = eval_users(ds, split, target, n_users, item_subset, seed)
    rng = np.random.default_rng(seed + 1)
    pop_share = ds.item_popularity() / ds.n_users
    tail = np.zeros(ds.n_items, dtype=bool)
    tail[tail_items(ds)] = True
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    rows, rec_counts = [], np.zeros(ds.n_items, dtype=np.int64)
    for start in range(0, len(users), batch_size):
        ub = users[start:start + batch_size]
        scores = np.asarray(score_fn(ub), dtype=np.float64)
        assert scores.shape == (len(ub), ds.n_items), f"score_fn returned shape {scores.shape}"
        scores = np.nan_to_num(scores, nan=-1e30, posinf=1e30, neginf=-1e30)
        mask = masked[ub].toarray()
        rel = relevant[ub].toarray()
        scores[mask] = -np.inf

        # --- top-K full ranking ---
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, 1), axis=1), 1)
        hits = np.take_along_axis(rel, top, 1)
        n_rel = rel.sum(1)
        recall = hits.sum(1) / np.minimum(k, n_rel)
        dcg = (hits * discounts).sum(1)
        idcg = np.array([discounts[:min(k, n)].sum() for n in n_rel])
        ndcg = dcg / idcg
        np.add.at(rec_counts, top.ravel(), 1)

        # --- AUC over candidates (masked items get the lowest, tied ranks) ---
        ranks = rankdata(scores, axis=1)                    # ascending, average ties
        n_mask = mask.sum(1)
        n_cand = ds.n_items - n_mask
        pos_rank_sum = (np.where(rel, ranks, 0.0).sum(1) - n_rel * n_mask)
        n_neg = n_cand - n_rel
        auc = (pos_rank_sum - n_rel * (n_rel + 1) / 2) / (n_rel * n_neg)

        # --- sampled metrics: 1 relevant vs 100 sampled non-relevant candidates ---
        hr_s, ndcg_s = np.zeros(len(ub)), np.zeros(len(ub))
        for r in range(len(ub)):
            pos_items = np.flatnonzero(rel[r])
            neg_pool = np.flatnonzero(~rel[r] & ~mask[r])
            p = rng.choice(pos_items)
            negs = rng.choice(neg_pool, size=min(100, len(neg_pool)), replace=False)
            rank = 1 + (scores[r, negs] > scores[r, p]).sum() + 0.5 * (scores[r, negs] == scores[r, p]).sum()
            if rank <= 10:
                hr_s[r] = 1.0
                ndcg_s[r] = 1.0 / np.log2(rank + 1)

        rows.append(pd.DataFrame({
            "u": ub, "n_relevant": n_rel, "recall": recall, "ndcg": ndcg, "auc": auc,
            "hr_s100": hr_s, "ndcg_s100": ndcg_s,
            "avg_pop": pop_share[top].mean(1), "tail_share": tail[top].mean(1)}))

    per_user = pd.concat(rows, ignore_index=True)
    names = {"recall": f"recall@{k}", "ndcg": f"ndcg@{k}", "auc": "auc",
             "hr_s100": "hr@10_s100", "ndcg_s100": "ndcg@10_s100",
             "avg_pop": f"avg_pop@{k}", "tail_share": f"tail_share@{k}"}
    out: Dict[str, float] = {}
    boot_idx = np.random.default_rng(seed + 2).integers(0, len(per_user), size=(n_boot, len(per_user)))
    for col, name in names.items():
        v = per_user[col].values
        out[name] = float(v.mean())
        if n_boot:
            means = v[boot_idx].mean(1)
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = map(float, np.percentile(means, [2.5, 97.5]))
    out[f"coverage@{k}"] = float((rec_counts > 0).mean())
    out["n_users"] = float(len(users))
    return (out, per_user) if return_per_user else out


def to_frame(m: Dict[str, float]) -> pd.DataFrame:
    """Metric dict -> DataFrame with columns value, ci_low, ci_high."""
    base = [k for k in m if not k.endswith(("_ci_low", "_ci_high"))]
    return pd.DataFrame({"value": [m[b] for b in base],
                         "ci_low": [m.get(f"{b}_ci_low", np.nan) for b in base],
                         "ci_high": [m.get(f"{b}_ci_high", np.nan) for b in base]}, index=base)


def save_results(model: str, m: Dict[str, float], split: str, target: str,
                 results_dir: str = RESULTS_DIR) -> str:
    """Write/replace this model's rows for (split, target) in results/<model>.csv.

    Columns: model, split, target, metric, value, ci_low, ci_high.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, f"{model}.csv")
    new = to_frame(m).rename_axis("metric").reset_index()
    new.insert(0, "target", target)
    new.insert(0, "split", split)
    new.insert(0, "model", model)
    if os.path.exists(path):
        old = pd.read_csv(path)
        old = old[~((old.split == split) & (old.target == target))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return path


def load_results(results_dir: str = RESULTS_DIR) -> pd.DataFrame:
    """All results/*.csv files written by ``save_results`` in one long table."""
    frames = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        if os.path.basename(f) == "summary.csv":      # our own aggregate, not a model file
            continue
        df = pd.read_csv(f)
        if {"model", "split", "target", "metric", "value"} <= set(df.columns):
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summary_table(split: str = "test", target: str = "owned",
                  metrics=("recall@20", "ndcg@20", "auc", "hr@10_s100", "coverage@20", "avg_pop@20"),
                  results_dir: str = RESULTS_DIR, with_ci: bool = True) -> pd.DataFrame:
    """Model x metric table, formatted 'value [ci_low, ci_high]' when ``with_ci``."""
    df = load_results(results_dir)
    df = df[(df.split == split) & (df.target == target) & df.metric.isin(metrics)]
    if with_ci:
        fmt = lambda r: (f"{r.value:.4f}" if np.isnan(r.ci_low)
                         else f"{r.value:.4f} [{r.ci_low:.4f}, {r.ci_high:.4f}]")
        df = df.assign(cell=df.apply(fmt, axis=1))
        return df.pivot(index="model", columns="metric", values="cell")[list(m for m in metrics if m in set(df.metric))]
    return df.pivot(index="model", columns="metric", values="value")[list(m for m in metrics if m in set(df.metric))]
