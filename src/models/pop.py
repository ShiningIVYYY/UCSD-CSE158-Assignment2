"""M0 baselines: random scores and (non-personalised) popularity."""
from __future__ import annotations

import numpy as np

from ..data import SEED, SteamDataset


class RandomScores:
    """Uniform random scores: a sanity check (AUC must be close to 0.5)."""

    def __init__(self, ds: SteamDataset, seed: int = SEED):
        self.n_items = ds.n_items
        self.rng = np.random.default_rng(seed)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        return self.rng.random((len(user_idx), self.n_items))


class Popularity:
    """Rank every game by how many training users own it (``by="owned"``) or have
    played it (``by="played"``). Same list for every user."""

    def __init__(self, ds: SteamDataset, by: str = "owned"):
        assert by in ("owned", "played")
        self.pop = ds.item_popularity(played_only=(by == "played")).astype(np.float64)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.pop, (len(user_idx), len(self.pop)))
