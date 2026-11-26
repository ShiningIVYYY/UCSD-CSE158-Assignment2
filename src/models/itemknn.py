"""M1: item-based collaborative filtering (course Ch. 4).

score(u, j) = sum over games i in u's training library of sim(i, j), where sim is the
Jaccard (or cosine) similarity between the sets of users owning i and j. Optionally
only the ``n_neighbors`` most similar games are kept for each game, which removes
noisy weak similarities and makes the model sparser.

With few neighbours most games get a score of exactly 0 for a given user. Those ties
do not affect the top of the ranking but make AUC meaningless (all tied games share one
rank), so ``pop_tiebreak`` adds a tiny popularity term (1e-6 x share of owners) that
orders the zero-score games by popularity; it is far below the smallest non-zero
Jaccard similarity (about 1e-5), so it essentially never changes the top of the ranking.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp

from ..data import SteamDataset


class ItemKNN:
    def __init__(self, ds: SteamDataset, similarity: str = "jaccard",
                 n_neighbors: Optional[int] = None, profile: str = "owned",
                 pop_tiebreak: bool = True):
        assert similarity in ("jaccard", "cosine") and profile in ("owned", "played")
        tr = ds.train
        X = sp.csr_matrix((np.ones(len(tr), dtype=np.float32), (tr.u.values, tr.i.values)),
                          shape=(ds.n_users, ds.n_items))
        co = (X.T @ X).toarray().astype(np.float32)          # co-ownership counts |U_i ∩ U_j|
        n = np.diag(co).copy()
        if similarity == "jaccard":
            S = co / np.maximum(n[:, None] + n[None, :] - co, 1.0)
        else:
            S = co / np.maximum(np.sqrt(np.outer(n, n)), 1.0)
        del co
        np.fill_diagonal(S, 0.0)
        if n_neighbors is not None and n_neighbors < ds.n_items:
            # keep, for each target game j (column), its n_neighbors most similar games
            thresh = -np.partition(-S, n_neighbors - 1, axis=0)[n_neighbors - 1]
            S[S < thresh[None, :]] = 0.0
        self.S = S.astype(np.float32)
        # user profiles: the games each user owns (or has played) in training
        prof = tr[tr.played] if profile == "played" else tr
        self.P = sp.csr_matrix((np.ones(len(prof), dtype=np.float32), (prof.u.values, prof.i.values)),
                               shape=(ds.n_users, ds.n_items))
        self.tiebreak = (1e-6 * ds.item_popularity() / ds.n_users) if pop_tiebreak else 0.0

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        return np.asarray(self.P[user_idx] @ self.S, dtype=np.float64) + self.tiebreak
