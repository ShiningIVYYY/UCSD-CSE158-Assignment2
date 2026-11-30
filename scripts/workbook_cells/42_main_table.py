from pathlib import Path
from src.eval import load_results
R = load_results()
m5_file = Path("results/M5_content_bpr.csv")
if not m5_file.exists() and Path("results/p4/warm/M5_content_bpr.csv").exists():   # P4 writes into results/p4/
    R = pd.concat([R, pd.read_csv("results/p4/warm/M5_content_bpr.csv")])
R = R[R.split == "test"]
MAIN = ["M0_random", "M0_pop_owned", "M0_pop_played", "M1_itemknn", "M1p_itemknn_propensity", "M2_bpr", "M3_bpr_pop",
        "M3b_bpr_hard", "M4_bpr_multilevel", "M4_abl_no_unplayed", "M4_abl_no_rec", "M4w_bpr_weighted",
        "M4p_bpr_propensity", "M5_content_bpr"]
cols = [("owned", "ndcg@20"), ("owned", "recall@20"), ("played", "ndcg@20"), ("played", "recall@20"),
        ("owned", "auc"), ("owned", "hr@10_s100"), ("owned", "coverage@20"), ("owned", "avg_pop@20")]
main = (R.pivot_table(index="model", columns=["target", "metric"], values="value")
          .reindex([m for m in MAIN if m in set(R.model)])[cols])
best = main.drop(index="M0_random").max()
lowest_pop = main.drop(index="M0_random")[("owned", "avg_pop@20")].min()
def bold(col):
    target = lowest_pop if col.name == ("owned", "avg_pop@20") else best[col.name]
    return ["font-weight: bold" if (m != "M0_random" and np.isclose(v, target)) else "" for m, v in col.items()]
print("Bold: best value per column (for avg_pop@20, the least popularity-biased list).")
main.style.format("{:.4f}").apply(bold)
