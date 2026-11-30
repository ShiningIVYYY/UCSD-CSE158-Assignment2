PER_USER = {**p2_test_per_user, **test_per_user}          # (model, target) -> per-user test metrics
PAIRS = [("M1_itemknn", "M0_pop_owned"), ("M3_bpr_pop", "M2_bpr"), ("M3b_bpr_hard", "M3_bpr_pop"),
         ("M3b_bpr_hard", "M1_itemknn"), ("M4_bpr_multilevel", "M3b_bpr_hard"), ("M4w_bpr_weighted", "M3b_bpr_hard"),
         ("M4p_bpr_propensity", "M3b_bpr_hard"), ("M4p_bpr_propensity", "M1_itemknn"), ("M1p_itemknn_propensity", "M1_itemknn")]
boot_rng = np.random.default_rng(SEED)
sig = []
for target in ("owned", "played"):
    idx = None
    for a, b in PAIRS:
        A, B = PER_USER[(a, target)].set_index("u").ndcg, PER_USER[(b, target)].set_index("u").ndcg
        assert A.index.equals(B.index), "paired test needs identical users"
        d = (A - B).to_numpy()
        if idx is None:
            idx = boot_rng.integers(0, len(d), size=(2000, len(d)))
        means = d[idx].mean(1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
        sig.append({"target": target, "A": a, "B": b, "NDCG@20 A": A.mean(), "NDCG@20 B": B.mean(), "Δ (A − B)": d.mean(),
                    "Δ CI low": lo, "Δ CI high": hi, "p (bootstrap)": max(p, 1 / 2000) if p == 0 else p,
                    "A better for % users": (d > 0).mean() * 100, "B better for % users": (d < 0).mean() * 100})
sig = pd.DataFrame(sig)
sig["significant"] = np.where((sig["Δ CI low"] > 0) | (sig["Δ CI high"] < 0), "yes", "no")
sig.style.format({c: "{:+.4f}" for c in ["Δ (A − B)", "Δ CI low", "Δ CI high"]} |
                 {"NDCG@20 A": "{:.4f}", "NDCG@20 B": "{:.4f}", "p (bootstrap)": "{:.4f}",
                  "A better for % users": "{:.1f}", "B better for % users": "{:.1f}"}).hide(axis="index")
