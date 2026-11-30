lib_size = ds.train.groupby("u").size()
quart = pd.qcut(lib_size, 4, labels=["Q1 (smallest)", "Q2", "Q3", "Q4 (largest)"])
SEG_MODELS = ["M0_pop_owned", "M1_itemknn", "M3b_bpr_hard", "M4p_bpr_propensity"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
seg_tables = {}
for ax, target in zip(axes, ("owned", "played")):
    tab = pd.concat({m: PER_USER[(m, target)].assign(q=lambda d: d.u.map(quart)).groupby("q", observed=True).ndcg.mean()
                     for m in SEG_MODELS}, axis=1)
    seg_tables[target] = tab
    tab.plot.bar(ax=ax, rot=0, color=["#8a94a3", "#c4622d", "#1f6a8f", "#2c7a4b"], width=0.8, legend=(target == "owned"))
    ax.set(title=f"Test NDCG@20 by library-size quartile, target = {target}", xlabel="quartile of training-library size",
           ylabel="NDCG@20")
axes[0].legend(frameon=False, fontsize=8)
plt.tight_layout(); plt.show()
pd.concat(seg_tables, axis=1).style.format("{:.3f}")
