from src.eval import eval_users
TITLE = ds.games.title.fillna(ds.games.item_id).astype(str).values
# a user whose held-out test games include both played and never-played games, so the two targets differ
te_mix = ds.test.groupby("u").played.agg(["sum", "size"])
lib_n = ds.train.groupby("u").size()
mixed = te_mix[(te_mix["sum"] >= 2) & (te_mix["size"] - te_mix["sum"] >= 2)].index.intersection(lib_n[(lib_n >= 25) & (lib_n <= 60)].index)
u0 = int(np.random.default_rng(SEED).choice(np.asarray(mixed)))
tr0, te0 = ds.train[ds.train.u == u0], ds.test[ds.test.u == u0]
print(f"user {u0}: {len(tr0)} training games ({tr0.played.mean():.0%} played), {len(ds.val[ds.val.u == u0])} validation games, "
      f"{len(te0)} test games")
display(tr0.sort_values("playtime", ascending=False).head(6)
           .assign(title=lambda d: TITLE[d.i], hours=lambda d: (d.playtime / 60).round(1))[["title", "hours", "level"]]
           .rename(columns={"level": "level (1 owned-unplayed, 2 played, 3 recommended)"}).reset_index(drop=True))
display(te0.assign(title=lambda d: TITLE[d.i], relevant_owned=True, relevant_played=lambda d: d.played)
           [["title", "relevant_owned", "relevant_played"]].reset_index(drop=True))
n_cand = ds.n_items - len(tr0) - len(ds.val[ds.val.u == u0])
print(f"candidates to rank for this user: {n_cand:,} games; relevant: {len(te0)} (owned) / {int(te0.played.sum())} (played)")
