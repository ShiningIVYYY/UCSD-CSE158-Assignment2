"""Task B: given that a user owns a game, will they ever play it?

Binary classification on owned (user, game) pairs; label = ``played``.
Features are computed from the **training split only**. For training rows,
per-item and per-user play rates are computed leave-one-out (the row's own
label is excluded), otherwise the model would see its own target.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SteamDataset

PRIOR_STRENGTH = 5.0   # pseudo-counts for smoothing play rates towards the global mean
PRICE_BINS = [-0.01, 0, 5, 10, 20, 40, 1e6]
PRICE_LABELS = ["free", "lt5", "5_10", "10_20", "20_40", "gt40"]


def _smoothed_rate(pos: np.ndarray, n: np.ndarray, prior: float) -> np.ndarray:
    return (pos + PRIOR_STRENGTH * prior) / (n + PRIOR_STRENGTH)


class TaskBFeatures:
    """Fit on ``ds.train``; ``transform`` any split into a feature DataFrame."""

    def __init__(self, ds: SteamDataset, top_genres: int = 12):
        self.ds = ds
        tr = ds.train
        self.prior = float(tr.played.mean())
        self.item_n = np.bincount(tr.i, minlength=ds.n_items).astype(float)
        self.item_pos = np.bincount(tr.i, weights=tr.played, minlength=ds.n_items)
        self.user_n = np.bincount(tr.u, minlength=ds.n_users).astype(float)
        self.user_pos = np.bincount(tr.u, weights=tr.played, minlength=ds.n_users)

        g = ds.games
        self.has_meta = g.genres.notna().values
        genres = g.genres.dropna().explode().dropna()
        self.genres: List[str] = (tr.i.map(g.genres).dropna().explode().value_counts()
                                  .head(top_genres).index.tolist())
        # item x genre indicator matrix (float32)
        self.G = np.zeros((ds.n_items, len(self.genres)), dtype=np.float32)
        col = {name: k for k, name in enumerate(self.genres)}
        for i, gname in genres.items():
            if gname in col:
                self.G[i, col[gname]] = 1.0
        # user genre profile: share of the user's training library in each genre
        U = np.zeros((ds.n_users, len(self.genres)), dtype=np.float32)
        np.add.at(U, tr.u.values, self.G[tr.i.values])
        self.U = U / np.maximum(self.user_n, 1)[:, None].astype(np.float32)

        price = g.price.values.astype(float)
        self.price = price
        self.price_bucket = pd.cut(pd.Series(price), PRICE_BINS, labels=PRICE_LABELS)
        self.metascore = g.metascore.values.astype(float)
        self.release_year = g.release_year.values.astype(float)
        self.in_bundle = g.in_bundle.values.astype(float)
        self.early_access = g.early_access.eq(True).values.astype(float)   # NaN (no metadata) -> 0

    def transform(self, df: pd.DataFrame, is_train: bool = False) -> pd.DataFrame:
        u, i = df.u.values, df.i.values
        y = df.played.values.astype(float)
        loo = 1.0 if is_train else 0.0
        X = pd.DataFrame(index=df.index)

        # --- item-level behaviour (collaborative) ---
        X["item_play_rate"] = _smoothed_rate(self.item_pos[i] - loo * y, self.item_n[i] - loo, self.prior)
        X["log_item_owners"] = np.log1p(self.item_n[i])
        # --- user-level behaviour ---
        X["user_play_rate"] = _smoothed_rate(self.user_pos[u] - loo * y, self.user_n[u] - loo, self.prior)
        X["log_user_library"] = np.log1p(self.user_n[u])
        # --- user-game fit: overlap between the game's genres and the user's library ---
        n_g = np.maximum(self.G[i].sum(1), 1)
        X["genre_affinity"] = (self.U[u] * self.G[i]).sum(1) / n_g
        # --- game content (metadata) ---
        X["no_metadata"] = (~self.has_meta[i]).astype(float)
        pb = self.price_bucket.values[i]
        for lab in PRICE_LABELS:
            X[f"price_{lab}"] = (pb == lab).astype(float)
        X["price_missing"] = np.isnan(self.price[i]).astype(float)
        X["in_bundle"] = self.in_bundle[i]
        X["early_access"] = self.early_access[i]
        ms = self.metascore[i]
        X["metascore_missing"] = np.isnan(ms).astype(float)
        X["metascore"] = np.nan_to_num(ms, nan=np.nanmean(self.metascore))
        ry = self.release_year[i]
        X["release_year"] = np.nan_to_num(ry, nan=np.nanmedian(self.release_year))
        for k, name in enumerate(self.genres):
            X[f"genre_{name}"] = self.G[i, k]
        return X


FEATURE_GROUPS = {
    "item behaviour": ["item_play_rate", "log_item_owners"],
    "user behaviour": ["user_play_rate", "log_user_library"],
    "user-game fit": ["genre_affinity"],
}


def content_features(cols: List[str]) -> List[str]:
    used = {c for v in FEATURE_GROUPS.values() for c in v}
    return [c for c in cols if c not in used]


def ber(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced error rate = mean of false-positive and false-negative rates."""
    y_true, y_pred = y_true.astype(bool), y_pred.astype(bool)
    fpr = (y_pred & ~y_true).sum() / max((~y_true).sum(), 1)
    fnr = (~y_pred & y_true).sum() / max(y_true.sum(), 1)
    return 0.5 * (fpr + fnr)


def metrics(y: np.ndarray, score: Optional[np.ndarray], pred: np.ndarray) -> Dict[str, float]:
    out = {"accuracy": float((pred == y).mean()), "BER": ber(y, pred)}
    out["AUC"] = float(roc_auc_score(y, score)) if score is not None else 0.5
    return out


def fit_logreg(X: pd.DataFrame, y: np.ndarray, C: float = 1.0, seed: int = 158):
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=500,
                                             random_state=seed))
    model.fit(X.values, y)
    return model
