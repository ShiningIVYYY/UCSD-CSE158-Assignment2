"""Data loading, filtering and splitting for the Steam project.

Usage
-----
    from src.data import build_dataset
    ds = build_dataset()                        # 5-core, per-user 80/10/10 split, seed 158
    ds_cold = build_dataset(cold_item_frac=0.1) # cold-start experiment

Every team member must use ``build_dataset`` so that all models are trained and
evaluated on exactly the same split. ``ds.split_hash`` should be identical on
every machine.

Notes on the raw files
----------------------
The ``.json.gz`` files are *Python literals* (single quotes, ``True``), not
strict JSON, so each line is parsed with ``ast.literal_eval``. Parsing the
71 MB users-items file takes a minute or two, so parsed tables are cached as
pickles in ``data/cache/``.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 158
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA_DIR / "cache"

# Interaction levels (monotonic behaviour chain, cf. Wan & McAuley, RecSys 2018)
NOT_OWNED, OWNED_UNPLAYED, PLAYED, RECOMMENDED = 0, 1, 2, 3


# ----------------------------------------------------------------------------
# Raw readers
# ----------------------------------------------------------------------------
def _read_literal_lines(fname: str) -> Iterator[dict]:
    path = DATA_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run ./scripts/download.sh first")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield ast.literal_eval(line)


def _cached(name: str, builder) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    df = builder()
    df.to_pickle(path)
    return df


def load_interactions() -> pd.DataFrame:
    """One row per (user, game) in a user's library.

    Columns: user_id, item_id, item_name, playtime_forever (minutes), playtime_2weeks.
    Users with empty libraries are absent. Duplicate (user, item) rows (the raw
    file lists a few users twice) are collapsed, keeping the larger playtime.
    """

    def build():
        rows = []
        for u in _read_literal_lines("australian_users_items.json.gz"):
            uid = u["user_id"]
            for it in u["items"]:
                rows.append((uid, str(it["item_id"]), it.get("item_name", ""),
                             int(it.get("playtime_forever", 0)), int(it.get("playtime_2weeks", 0))))
        df = pd.DataFrame(rows, columns=["user_id", "item_id", "item_name",
                                         "playtime_forever", "playtime_2weeks"])
        df = (df.sort_values("playtime_forever", ascending=False)
                .drop_duplicates(["user_id", "item_id"])
                .sort_values(["user_id", "item_id"])
                .reset_index(drop=True))
        return df

    return _cached("interactions", build)


def load_raw_user_count() -> Dict[str, int]:
    """Counts straight from the raw file, including empty libraries (for EDA)."""

    def build():
        rows = [(u["user_id"], int(u["items_count"]))
                for u in _read_literal_lines("australian_users_items.json.gz")]
        return pd.DataFrame(rows, columns=["user_id", "items_count"])

    return _cached("raw_users", build)


_POSTED_RE = re.compile(r"Posted ([A-Za-z]+ \d{1,2}(?:, \d{4})?)")


def _parse_posted(s: str) -> pd.Timestamp:
    m = _POSTED_RE.search(s or "")
    if not m or "," not in m.group(1):  # reviews from the crawl year omit the year
        return pd.NaT
    return pd.to_datetime(m.group(1), format="%B %d, %Y", errors="coerce")


def _parse_helpful(s: str):
    m = re.match(r"(\d[\d,]*) of (\d[\d,]*) people", s or "")
    if not m:
        return 0, 0
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


def load_reviews() -> pd.DataFrame:
    """Columns: user_id, item_id, recommend, posted (Timestamp or NaT), helpful_yes,
    helpful_total, review."""

    def build():
        rows = []
        for u in _read_literal_lines("australian_user_reviews.json.gz"):
            for r in u["reviews"]:
                hy, ht = _parse_helpful(r.get("helpful", ""))
                rows.append((u["user_id"], str(r["item_id"]), bool(r["recommend"]),
                             _parse_posted(r.get("posted", "")), hy, ht, r.get("review", "")))
        df = pd.DataFrame(rows, columns=["user_id", "item_id", "recommend", "posted",
                                         "helpful_yes", "helpful_total", "review"])
        return df.drop_duplicates(["user_id", "item_id"]).reset_index(drop=True)

    return _cached("reviews", build)


def _clean_price(p) -> float:
    if isinstance(p, (int, float)):
        return float(p)
    if isinstance(p, str) and "free" in p.lower():
        return 0.0
    return np.nan


def load_games() -> pd.DataFrame:
    """Game metadata from steam_games.json.gz, one row per item_id.

    Columns: item_id, title, genres (list), tags (list), specs (list), developer,
    publisher, price (float, free=0), is_free, early_access, release_date,
    release_year, metascore (float), sentiment.
    """

    def build():
        rows = []
        for g in _read_literal_lines("steam_games.json.gz"):
            if "id" not in g:
                continue
            price = _clean_price(g.get("price"))
            ms = g.get("metascore")
            rows.append(dict(
                item_id=str(g["id"]),
                title=g.get("app_name") or g.get("title"),
                genres=list(g.get("genres") or []),
                tags=list(g.get("tags") or []),
                specs=list(g.get("specs") or []),
                developer=g.get("developer"),
                publisher=g.get("publisher"),
                price=price,
                is_free=bool(price == 0.0),
                early_access=bool(g.get("early_access", False)),
                # 93% are YYYY-MM-DD; the rest ("Coming Soon", "TBA", "2017") become NaT
                release_date=pd.to_datetime(g.get("release_date"), format="%Y-%m-%d",
                                            errors="coerce"),
                metascore=float(ms) if isinstance(ms, (int, float)) else np.nan,
                sentiment=g.get("sentiment"),
            ))
        df = pd.DataFrame(rows).drop_duplicates("item_id").reset_index(drop=True)
        df["release_year"] = df["release_date"].dt.year
        return df

    return _cached("games", build)


def load_bundles() -> pd.DataFrame:
    """One row per (bundle, item). Columns: bundle_id, bundle_name, item_id."""

    def build():
        rows = []
        for b in _read_literal_lines("bundle_data.json.gz"):
            for it in b.get("items", []):
                rows.append((str(b["bundle_id"]), b.get("bundle_name"), str(it["item_id"])))
        return pd.DataFrame(rows, columns=["bundle_id", "bundle_name", "item_id"])

    return _cached("bundles", build)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
@dataclass
class SteamDataset:
    n_users: int
    n_items: int
    user2idx: Dict[str, int]
    item2idx: Dict[str, int]
    train: pd.DataFrame          # columns: u, i, playtime, played, level
    val: pd.DataFrame
    test: pd.DataFrame
    games: pd.DataFrame          # metadata indexed by item index i (NaN where unknown)
    cold_items: np.ndarray       # item indices removed from training (cold-start split)
    split_hash: str
    stats: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def idx2user(self) -> np.ndarray:
        return np.array(sorted(self.user2idx, key=self.user2idx.get))

    @property
    def idx2item(self) -> np.ndarray:
        return np.array(sorted(self.item2idx, key=self.item2idx.get))

    @property
    def train_matrix(self) -> sp.csr_matrix:
        """Binary user x item ownership matrix built from the training split only."""
        return sp.csr_matrix(
            (np.ones(len(self.train), dtype=np.float32), (self.train.u.values, self.train.i.values)),
            shape=(self.n_users, self.n_items))

    def item_popularity(self, played_only: bool = False) -> np.ndarray:
        """Number of training users owning (or having played) each item."""
        df = self.train[self.train.played] if played_only else self.train
        return np.bincount(df.i.values, minlength=self.n_items)

    def split(self, name: str) -> pd.DataFrame:
        return {"train": self.train, "val": self.val, "test": self.test}[name]

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.stats).T

    def __repr__(self) -> str:
        return (f"SteamDataset(users={self.n_users:,}, items={self.n_items:,}, "
                f"train={len(self.train):,}, val={len(self.val):,}, test={len(self.test):,}, "
                f"cold_items={len(self.cold_items):,}, split_hash={self.split_hash})")


def _stats(df: pd.DataFrame) -> Dict[str, float]:
    nu, ni = df.user_id.nunique(), df.item_id.nunique()
    return {"users": nu, "items": ni, "interactions": len(df),
            "density": len(df) / (nu * ni) if nu and ni else 0.0,
            "played_frac": float((df.playtime_forever > 0).mean()) if len(df) else 0.0}


def kcore(df: pd.DataFrame, min_user: int, min_item: int) -> pd.DataFrame:
    """Iteratively drop users with < min_user items and items with < min_item users."""
    while True:
        n = len(df)
        ic = df.item_id.map(df.item_id.value_counts())
        df = df[ic >= min_item]
        uc = df.user_id.map(df.user_id.value_counts())
        df = df[uc >= min_user]
        if len(df) == n:
            return df.reset_index(drop=True)


def _split_hash(*frames: pd.DataFrame) -> str:
    h = hashlib.md5()
    for tag, f in zip(b"tvs", frames):
        arr = np.ascontiguousarray(f[["u", "i"]].sort_values(["u", "i"]).values.astype(np.int64))
        h.update(bytes([tag]))
        h.update(arr.tobytes())
    return h.hexdigest()[:12]


def build_dataset(min_user: int = 5, min_item: int = 5, val_frac: float = 0.1,
                  test_frac: float = 0.1, cold_item_frac: float = 0.0,
                  seed: int = SEED) -> SteamDataset:
    """Build the shared train/val/test split.

    * Keeps the ``min_user``/``min_item`` k-core of the ownership graph.
    * ``level``: 1 = owned but never played, 2 = played (playtime > 0),
      3 = reviewed and recommended. ``played`` is ``level >= 2``.
    * Each user's library is split at random into train/val/test
      (``val_frac``/``test_frac``, at least one item each, at least one left for train).
      The library has no timestamps, so a temporal split is not possible.
    * With ``cold_item_frac > 0`` that fraction of items is removed from train and
      val entirely; all their interactions go to test (cold-start evaluation).
    """
    raw = load_interactions()
    core = kcore(raw, min_user, min_item)
    stats = {"raw": _stats(raw), f"{min_user}/{min_item}-core": _stats(core)}

    users = np.sort(core.user_id.unique())
    items = np.sort(core.item_id.unique())
    user2idx = {u: k for k, u in enumerate(users)}
    item2idx = {i: k for k, i in enumerate(items)}

    df = pd.DataFrame({
        "u": core.user_id.map(user2idx).values.astype(np.int64),
        "i": core.item_id.map(item2idx).values.astype(np.int64),
        "playtime": core.playtime_forever.values.astype(np.int64),
    })
    df["level"] = np.where(df.playtime > 0, PLAYED, OWNED_UNPLAYED)
    rev = load_reviews()
    rec = rev[rev.recommend]
    rec_keys = set(zip(rec.user_id.map(user2idx).dropna().astype(int),
                       rec.item_id.map(item2idx).dropna().astype(int)))
    is_rec = np.fromiter(((u, i) in rec_keys for u, i in zip(df.u.values, df.i.values)),
                         dtype=bool, count=len(df))
    df.loc[is_rec, "level"] = RECOMMENDED
    df["played"] = df.level >= PLAYED
    df = df.sort_values(["u", "i"]).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    cold_items = np.array([], dtype=np.int64)
    if cold_item_frac > 0:
        n_cold = int(round(cold_item_frac * len(items)))
        cold_items = np.sort(rng.choice(len(items), size=n_cold, replace=False))
    is_cold = np.isin(df.i.values, cold_items)
    warm = df[~is_cold].copy()

    # random rank of each interaction within its user's (warm) library
    warm["_key"] = rng.random(len(warm))
    warm = warm.sort_values(["u", "_key"])
    warm["_rank"] = warm.groupby("u").cumcount()
    n_u = warm.groupby("u")["i"].transform("size").values
    n_test = np.maximum(1, np.round(test_frac * n_u)).astype(int)
    n_val = np.maximum(1, np.round(val_frac * n_u)).astype(int)
    too_small = n_u < 3   # keep tiny warm libraries (possible in cold mode) entirely in train
    n_test[too_small], n_val[too_small] = 0, 0
    part = np.where(warm._rank < n_test, "test",
                    np.where(warm._rank < n_test + n_val, "val", "train"))
    cols = ["u", "i", "playtime", "played", "level"]
    train = warm[part == "train"][cols].sort_values(["u", "i"]).reset_index(drop=True)
    val = warm[part == "val"][cols].sort_values(["u", "i"]).reset_index(drop=True)
    test = pd.concat([warm[part == "test"][cols], df[is_cold][cols]])
    test = test.sort_values(["u", "i"]).reset_index(drop=True)

    games = (pd.DataFrame({"item_id": items})
             .merge(load_games(), on="item_id", how="left"))
    bundles = load_bundles().groupby("item_id").bundle_id.nunique()
    games["n_bundles"] = games.item_id.map(bundles).fillna(0).astype(int)
    games["in_bundle"] = games.n_bundles > 0
    names = core.drop_duplicates("item_id").set_index("item_id").item_name
    games["title"] = games.title.fillna(games.item_id.map(names))
    games.index.name = "i"

    for name, f in [("train", train), ("val", val), ("test", test)]:
        stats[name] = {"users": f.u.nunique(), "items": f.i.nunique(), "interactions": len(f),
                       "density": np.nan, "played_frac": float(f.played.mean())}

    return SteamDataset(
        n_users=len(users), n_items=len(items), user2idx=user2idx, item2idx=item2idx,
        train=train, val=val, test=test, games=games, cold_items=cold_items,
        split_hash=_split_hash(train, val, test), stats=stats)


if __name__ == "__main__":
    ds = build_dataset()
    print(ds)
    print(ds.summary().to_string())
    print("metadata coverage:", ds.games.genres.notna().mean().round(3))
    ds_cold = build_dataset(cold_item_frac=0.1)
    print(ds_cold)
