"""M2-M4: BPR matrix factorisation (course Ch. 5) and our multi-level extension.

Model
-----
Every user u has a K-dim vector p_u, every game i a K-dim vector q_i and a bias b_i:

    score(u, i) = p_u . q_i + b_i

BPR (Rendle et al., UAI 2009) never fits a "rating". It is trained on triples
(u, i, j) where u should prefer i over j, and maximises the probability that the
model ranks them in that order:

    loss = -log sigmoid(score(u, i) - score(u, j)) + lam * (|p_u|^2 + |q_i|^2 + |q_j|^2)

One epoch visits every training interaction (u, i) once as the positive.
How the negative j is chosen is what distinguishes our three models:

* **M2** ``neg="uniform"``: j is a random game u does not own (in train).
* **M3** ``neg="pop"``: j is drawn with probability proportional to popularity^alpha,
  so negatives are more often popular games the user skipped ("hard" negatives).
* **M4** ``multilevel=True``: uses the behaviour chain
  recommended (3) > played (2) > owned-unplayed (1) > not owned (0).
  For a positive with level L >= 2, with probability ``p_ext`` j is a not-owned game
  (as in M2/M3); otherwise j is a game in u's own training library with level < L.
  Level-1 positives have nothing below them in the library and always get a
  not-owned negative. ``level_map`` merges levels for the ablations, e.g.
  ``{1: 2}`` (no "owned-unplayed" level) or ``{3: 2}`` (no "recommended" level).
  ``playtime_weight=True`` additionally weights each triple by 1 + log(1 + hours played),
  normalised to mean 1.
* **Hard negatives** ``n_neg > 1`` (works with either ``neg``): for every not-owned
  negative, ``n_neg`` candidates are drawn from the same distribution and the one the
  *current* model scores highest for u becomes j (dynamic negative sampling, Zhang et
  al., SIGIR 2013). Library negatives of multi-level rows are unchanged. ``n_neg=1``
  (default) is exactly the plain sampler above.

Model selection uses early stopping on validation NDCG@20 (target="owned"), the
team-wide selection metric. Only ``ds.train`` is used for training and for every
sampling statistic (no leakage).

Extending (P4, content-aware BPR): subclass and override ``_init_extra_params`` and
``item_factors`` - everything else (sampling, training, scoring) is reused.
"""
from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch

from ..data import SEED, SteamDataset


class BPR:
    def __init__(self, ds: SteamDataset, k: int = 32, lam: float = 1e-4, lr: float = 1e-3,
                 neg: str = "uniform", alpha: float = 0.5,
                 multilevel: bool = False, p_ext: float = 0.5,
                 level_map: Optional[Dict[int, int]] = None, playtime_weight: bool = False,
                 batch_size: int = 8192, seed: int = SEED, device: Optional[str] = None,
                 n_neg: int = 1):
        assert neg in ("uniform", "pop") and n_neg >= 1
        self.ds, self.k, self.lam, self.lr = ds, k, lam, lr
        self.neg, self.alpha, self.n_neg = neg, alpha, n_neg
        self.multilevel, self.p_ext = multilevel, p_ext
        self.batch_size, self.seed = batch_size, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.history = []          # one dict per validation check
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        dev = self.device

        # ---- training interactions (train split only), as GPU tensors ----
        tr = ds.train
        lv = tr.level.values.copy()
        for old, new in (level_map or {}).items():
            lv[tr.level.values == old] = new
        self.u = torch.as_tensor(tr.u.values.copy(), device=dev)
        self.i = torch.as_tensor(tr.i.values.copy(), device=dev)
        self.lv = torch.as_tensor(lv, device=dev)
        n_items = ds.n_items
        # weight of each triple (mean 1, so the learning-rate scale is unchanged)
        if playtime_weight:
            w = 1.0 + np.log1p(tr.playtime.values / 60.0)          # minutes -> hours
            w = w / w.mean()
        else:
            w = np.ones(len(tr))
        self.w = torch.as_tensor(w, dtype=torch.float32, device=dev)

        # "does u own j in train?" -> binary search in the sorted keys u*n_items+i
        self.owned_keys = torch.sort(self.u * n_items + self.i).values

        # negative-sampling distribution over items
        if neg == "pop":
            pop = ds.item_popularity().astype(np.float64)       # training owners only
            probs = pop ** alpha
        else:
            probs = np.ones(n_items)
        self.neg_probs = torch.as_tensor(probs / probs.sum(), dtype=torch.float32, device=dev)

        # within-library negatives (M4): each user's train items sorted by level, and
        # for every row the number of library items with a strictly lower level
        order = np.lexsort((lv, tr.u.values))                       # by user, then level
        self.lib_items = torch.as_tensor(tr.i.values[order], device=dev)
        counts = np.bincount(tr.u.values, minlength=ds.n_users)
        self.lib_start = torch.as_tensor(np.concatenate([[0], np.cumsum(counts)[:-1]]), device=dev)
        n_lower = np.zeros((ds.n_users, 5), dtype=np.int64)         # n_lower[u, L] = #items with level < L
        for L in range(1, 5):
            n_lower[:, L] = np.bincount(tr.u.values[lv < L], minlength=ds.n_users)
        self.n_lower = torch.as_tensor(n_lower, device=dev)

        # ---- parameters ----
        self.params: Dict[str, torch.nn.Parameter] = {
            "P": torch.nn.Parameter(0.01 * torch.randn(ds.n_users, k, device=dev, generator=self.gen)),
            "Q": torch.nn.Parameter(0.01 * torch.randn(n_items, k, device=dev, generator=self.gen)),
            "b": torch.nn.Parameter(torch.zeros(n_items, device=dev)),
        }
        self._init_extra_params()
        self.opt = torch.optim.Adam(self.params.values(), lr=lr)

    # ------------------------------------------------------------------ model
    def _init_extra_params(self) -> None:
        """Hook for subclasses (e.g. tag embeddings for content-aware BPR)."""

    def item_factors(self, idx: torch.Tensor):
        """(vectors [n, k], biases [n]) of items ``idx``. Override to add content."""
        return self.params["Q"][idx], self.params["b"][idx]

    def _scores_and_reg(self, u, i, j):
        pu = self.params["P"][u]
        qi, bi = self.item_factors(i)
        qj, bj = self.item_factors(j)
        x_uij = (pu * (qi - qj)).sum(1) + bi - bj
        reg = (pu ** 2).sum(1) + (qi ** 2).sum(1) + (qj ** 2).sum(1)
        return x_uij, reg

    # --------------------------------------------------------------- sampling
    def _is_owned(self, u, j):
        keys = u * self.ds.n_items + j
        pos = torch.searchsorted(self.owned_keys, keys).clamp(max=len(self.owned_keys) - 1)
        return self.owned_keys[pos] == keys

    def _sample_not_owned(self, u, max_tries: int = 10):
        """Items not owned by u in train, drawn from ``neg_probs``; returns (j, valid)."""
        j = torch.multinomial(self.neg_probs, len(u), replacement=True, generator=self.gen)
        bad = self._is_owned(u, j)
        for _ in range(max_tries):
            if not bad.any():
                break
            idx = bad.nonzero(as_tuple=True)[0]
            j[idx] = torch.multinomial(self.neg_probs, len(idx), replacement=True, generator=self.gen)
            bad[idx] = self._is_owned(u[idx], j[idx])
        return j, ~bad

    @torch.no_grad()
    def _sample_hard_not_owned(self, u):
        """Hard negatives: draw ``n_neg`` not-owned candidates per row and keep the one
        the current model scores highest for u. Returns (j, valid) like _sample_not_owned."""
        c = self.n_neg
        cand, ok = self._sample_not_owned(u.repeat_interleave(c))   # row r -> slots r*c..r*c+c-1
        qc, bc = self.item_factors(cand)
        s = (self.params["P"][u].repeat_interleave(c, dim=0) * qc).sum(1) + bc
        s = s.masked_fill(~ok, float("-inf")).view(-1, c)            # owned candidates never win
        best = s.argmax(1)
        j = cand.view(-1, c).gather(1, best[:, None]).squeeze(1)
        return j, ok.view(-1, c).any(1)

    def sample_negatives(self, u, lv):
        if self.n_neg > 1:
            j, valid = self._sample_hard_not_owned(u)
        else:
            j, valid = self._sample_not_owned(u)
        if self.multilevel:
            n_low = self.n_lower[u, lv]                             # library items below this level
            r = torch.rand(len(u), device=self.device, generator=self.gen)
            use_lib = (n_low > 0) & (r >= self.p_ext)
            if use_lib.any():
                idx = use_lib.nonzero(as_tuple=True)[0]
                off = (torch.rand(len(idx), device=self.device, generator=self.gen) * n_low[idx]).long()
                j[idx] = self.lib_items[self.lib_start[u[idx]] + off]
                valid[idx] = True
        return j, valid

    # --------------------------------------------------------------- training
    def train_epoch(self) -> float:
        n = len(self.u)
        perm = torch.randperm(n, device=self.device, generator=self.gen)
        total = 0.0
        for s in range(0, n, self.batch_size):
            b = perm[s:s + self.batch_size]
            u, i, lv, w = self.u[b], self.i[b], self.lv[b], self.w[b]
            j, valid = self.sample_negatives(u, lv)
            x_uij, reg = self._scores_and_reg(u, i, j)
            m = valid.float() * w
            loss = (-(torch.nn.functional.logsigmoid(x_uij)) * m).sum() / m.sum() \
                + self.lam * (reg * valid.float()).sum() / valid.float().sum()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            total += loss.item() * len(b)
        return total / n

    def fit(self, max_epochs: int = 50, eval_every: int = 2, patience: int = 3,
            val_users: int = 5000, verbose: bool = True):
        """Train with early stopping on validation NDCG@20 (target="owned")."""
        from ..eval import evaluate
        best, best_state, bad = -1.0, None, 0
        for ep in range(1, max_epochs + 1):
            t0 = time.time()
            loss = self.train_epoch()
            if ep % eval_every and ep != max_epochs:
                continue
            m = evaluate(self.score, self.ds, split="val", k=20, target="owned",
                         n_users=val_users, n_boot=0)
            ndcg = m["ndcg@20"]
            self.history.append({"epoch": ep, "loss": loss, "val_ndcg@20": ndcg,
                                 "val_recall@20": m["recall@20"], "sec": time.time() - t0})
            if verbose:
                print(f"epoch {ep:3d}  loss {loss:.4f}  val ndcg@20 {ndcg:.4f}  "
                      f"recall@20 {m['recall@20']:.4f}")
            if ndcg > best:
                best, bad = ndcg, 0
                best_state = {k: v.detach().clone() for k, v in self.params.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        with torch.no_grad():                                    # restore the best epoch
            for k, v in best_state.items():
                self.params[k].copy_(v)
        self.best_val_ndcg = best
        return self

    # ---------------------------------------------------------------- scoring
    @torch.no_grad()
    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """[len(user_idx), n_items] scores; the evaluate() interface."""
        all_items = torch.arange(self.ds.n_items, device=self.device)
        Q, b = self.item_factors(all_items)
        pu = self.params["P"][torch.as_tensor(np.asarray(user_idx), device=self.device)]
        return (pu @ Q.T + b).float().cpu().numpy()
