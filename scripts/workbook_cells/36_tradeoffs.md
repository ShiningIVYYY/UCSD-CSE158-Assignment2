## 3.6 Trade-offs between the modeling approaches

| Model | Parameters / stored state | Training cost (measured below) | New games (cold start) | Interpretability | Main implementation challenge |
|---|---|---|---|---|---|
| M0 popularity | one count per game | one pass over the data | zero count, so never recommended | fully transparent | none; but 1% catalogue coverage |
| M1 ItemKNN | 9,192 × 9,192 similarity matrix (dense here, ~0.3 GB) | seconds (one sparse product) | no co-ownership, so never recommended | "because you own X" | memory grows with $I^2$; ties for games outside the top-$n$ neighbours |
| M2–M4 BPR | $(U+I)K+I$ ≈ 18.5M at $K=256$ | GPU minutes; the hard-negative variants score 8 candidates per positive | the ID vector is never trained, so the game gets a constant score | latent factors have no names | negative sampling, learning rate × $K$ interaction, early stopping |
| M4p reranker | one smoothed play share per game | none (counting) | prior play share only | explicit per-game penalty | choosing β (validation, played target) |
| M5 content BPR | BPR + $VK$ label vectors ($V$ = 291 labels) | BPR plus a sparse-dense product per batch | metadata vector available for 83.5% of held-out games | each label adds an explicit $p_u^\top t_f$ term | tag cleaning, vocabulary threshold, cold games competing with warm ones |
| Task B logistic regression | ~30 weights | seconds | uses content features | standardised coefficients | leave-one-out rates to avoid label leakage |

The cell below reads the **measured** training time of every trained model from this run. The BPR times come from the checkpoints and from P4's fit logs.
