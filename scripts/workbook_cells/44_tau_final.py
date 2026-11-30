from scipy.stats import kendalltau
FINAL_MODELS = [m for m in MAIN if m != "M0_random" and m in set(R.model)]
rk_rows, ranks = [], {}
for target in ("owned", "played"):
    t = R[(R.target == target) & R.model.isin(FINAL_MODELS)].pivot(index="model", columns="metric", values="value")
    for metric in ("recall@20", "auc", "hr@10_s100", "ndcg@10_s100"):
        tau, p = kendalltau(t["ndcg@20"], t[metric])
        rk_rows.append({"target": target, "metric compared with NDCG@20": metric, "Kendall τ": tau, "p": p, "models": len(t)})
    ranks[target] = t[["ndcg@20", "auc", "hr@10_s100"]].rank(ascending=False).astype(int).sort_values("ndcg@20")
display(pd.DataFrame(rk_rows).style.format({"Kendall τ": "{:+.2f}", "p": "{:.3f}"}).hide(axis="index"))
print("Rank of each model (1 = best) under three metrics, target = owned:")
ranks["owned"].rename(columns=lambda c: f"rank by {c}")
