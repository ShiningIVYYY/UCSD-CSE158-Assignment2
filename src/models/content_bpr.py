"""M5: BPR with a mean of shared Steam tag and genre embeddings."""

from collections import Counter

import numpy as np
import torch

from .bpr import BPR

BASE = dict(k=256, lam=1e-3, lr=0.002, neg="uniform", n_neg=8)


def build_item_features(games, fields=("tags", "genres"), min_items=20):
    """Return a row-normalized content matrix and its (field, label) vocabulary."""
    if min_items < 1 or not fields or set(fields) - {"tags", "genres"}:
        raise ValueError("Use tags and/or genres with a positive vocabulary threshold")
    item_features = [set() for _ in range(len(games))]
    for field in fields:
        for row, labels in zip(item_features, games[field]):
            if isinstance(labels, (list, tuple, np.ndarray)):
                row.update((field, label.strip().casefold()) for label in labels
                           if isinstance(label, str) and label.strip())
    counts = Counter(feature for row in item_features for feature in row)
    # Apply P3's threshold to tags; genres are a small, curated taxonomy.
    vocab = sorted(f for f, n in counts.items() if f[0] == "genres" or n >= min_items)
    columns = {feature: col for col, feature in enumerate(vocab)}
    matrix = np.zeros((len(games), len(vocab)), dtype=np.float32)
    for i, row in enumerate(item_features):
        kept = [columns[feature] for feature in row if feature in columns]
        if kept:
            matrix[i, kept] = 1 / len(kept)
    return matrix, vocab


def prepare_cold_bpr(model):
    """Exclude held-out games from sampling and leave their ID scores at zero."""
    cold = model.ds.cold_items
    if not len(cold):
        return model
    idx = torch.as_tensor(cold, device=model.device)
    model.neg_probs[idx] = 0
    mass = model.neg_probs.sum()
    if not mass > 0:
        raise ValueError("Cold split leaves no games eligible for negative sampling")
    model.neg_probs.div_(mass)
    with torch.no_grad():
        if "Q" in model.params:
            model.params["Q"][idx] = 0
        model.params["b"][idx] = 0
    return model


class ContentBPR(BPR):
    """Learn p_u · (gamma_i + A_i T) + b_i with the P3 BPR objective."""

    def __init__(self, ds, fields=("tags", "genres"), min_tag_items=20, use_gamma=True, **kwargs):
        self.fields = fields
        self.min_tag_items = min_tag_items
        self.use_gamma = use_gamma
        super().__init__(ds, **kwargs)

    def _init_extra_params(self):
        matrix, self.vocab = build_item_features(self.ds.games, self.fields, self.min_tag_items)
        self.A = torch.as_tensor(matrix, device=self.device)
        self.params["T"] = torch.nn.Parameter(
            0.01 * torch.randn(len(self.vocab), self.k, device=self.device, generator=self.gen)
        )
        if not self.use_gamma:
            del self.params["Q"]

    def item_factors(self, idx):
        content = self.A[idx] @ self.params["T"]
        if self.use_gamma:
            content = content + self.params["Q"][idx]
        return content, self.params["b"][idx]

    @torch.no_grad()
    def _sample_hard_not_owned(self, u):
        # Project the catalogue once per batch. Every sampled occurrence of a game
        # uses the same item factor, including duplicates across users.
        candidates, valid = self._sample_not_owned(u.repeat_interleave(self.n_neg))
        all_items = torch.arange(self.ds.n_items, device=self.device)
        factors, bias = self.item_factors(all_items)
        candidates = candidates.view(-1, self.n_neg)
        scores = torch.bmm(factors[candidates], self.params["P"][u, :, None]).squeeze(-1)
        scores = scores + bias[candidates]
        valid = valid.view_as(candidates)
        best = scores.masked_fill(~valid, -torch.inf).argmax(1, keepdim=True)
        return candidates.gather(1, best).squeeze(1), valid.any(1)
