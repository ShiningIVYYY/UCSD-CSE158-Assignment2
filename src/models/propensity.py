"""Play-propensity reranking: turn an "will they own it?" model into a "will they play it?" one.

Idea
----
For the ``target="played"`` task we want P(u plays i). We can factor it as

    P(u plays i) = P(u owns i) * P(u plays i | u owns i)

Our base models (BPR, ItemKNN) are trained on *ownership*, so their scores estimate
(a monotone function of) the first factor. The second factor varies a lot between
games: some are bought in bundles or sales and never launched, others are almost
always played. We estimate it per game, ignoring the user, as

    p_i = (played_owners_i + m * g) / (owners_i + m)

where, from the TRAINING split only,

* ``owners_i``        = number of users owning game i,
* ``played_owners_i`` = number of those users with non-zero playtime,
* ``g``               = global share of owned games that were played,
* ``m``               = ``prior_strength``: a Bayesian prior that pulls games with few
  owners towards ``g`` (with 3 owners and 0 plays we should not conclude p_i = 0).

Taking logs turns the product into a sum, so the reranked score is

    score(u, i) = base_score(u, i) + beta * log(p_i)

``beta`` converts between the base model's score scale and log-probabilities (BPR
scores are logits-like, ItemKNN scores are sums of Jaccard similarities, so the best
``beta`` differs a lot between them). ``beta = 0`` gives back the base model exactly.

Usage
-----
    knn = ItemKNN(ds, "jaccard", 2)
    rr = PlayPropensity(knn.score, ds, beta=0.02)
    evaluate(rr.score, ds, split="val", target="played")
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..data import SteamDataset


class PlayPropensity:
    def __init__(self, base_score_fn: Callable[[np.ndarray], np.ndarray], ds: SteamDataset,
                 beta: float, prior_strength: float = 10):
        self.base_score_fn = base_score_fn
        self.beta = beta
        self.prior_strength = prior_strength

        # All statistics come from ds.train only (no peeking at val/test).
        owners = ds.item_popularity().astype(np.float64)                     # owners_i
        played = ds.item_popularity(played_only=True).astype(np.float64)     # played_owners_i
        self.global_play_share = float(ds.train.played.mean())               # g
        m, g = float(prior_strength), self.global_play_share
        # Smoothed P(play | own) for every game; strictly in (0, 1) when m > 0.
        self.p_play = (played + m * g) / (owners + m)
        self.log_p_play = np.log(self.p_play)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """[len(user_idx), n_items] scores; the evaluate() interface."""
        base = np.asarray(self.base_score_fn(user_idx), dtype=np.float64)
        if self.beta == 0:
            return base                                   # exactly the base model
        return base + self.beta * self.log_p_play[None, :]   # same boost for every user
