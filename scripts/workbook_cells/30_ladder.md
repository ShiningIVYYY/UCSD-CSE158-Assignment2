## 3.1 Formulation and model ladder

**As an ML problem.** Task A is *top-K ranking from implicit feedback*. Each model learns a score function $s(u,i)$ from the training split.
The **inputs** are the user's training library (game IDs, lifetime playtime, review recommendations) and, for M5, game tags and genres.
The **output** is a score for every game, and we recommend the 20 highest-scoring games the user does not already own.
No ratings or explicit negatives exist, so a game missing from a library is *unobserved*, not disliked. This is why we use ranking objectives, not regression on a 0/1 label.

| Model | Score $s(u,i)$ | What is optimised | Course link |
|---|---|---|---|
| **M0** popularity | number of training owners (or players) of $i$ | nothing (counting) | baseline, Ch. 4 |
| **M1** ItemKNN | $\sum_{j \in I_u} \text{sim}(i,j)$, Jaccard over owner sets, top-$n$ neighbours | $n$ and similarity chosen on validation NDCG@20 | similarity-based recommendation, Ch. 4 |
| **M2** BPR-MF | $p_u^\top q_i + b_i$ | $-\sum \ln\sigma(s(u,i)-s(u,j)) + \lambda\lVert\Theta\rVert^2$ over (owned $i$, not-owned $j$) pairs | latent-factor models and BPR, Ch. 5 |
| **M3 / M3b** | same as M2 | same loss; $j$ drawn ∝ popularity$^{\alpha}$ (M3) or hardest of 8 candidates (M3b) | negative sampling |
| **M4** multi-level | same as M2 | adds pairs *played > owned-unplayed* inside the user's own library | behaviour chain (Wan & McAuley 2018) |
| **M4w** | same as M2 | BPR loss weighted by $1+\ln(1+\text{hours})$ | confidence weighting (Hu et al. 2008) |
| **M4p** | $s_{\text{M3b}}(u,i) + \beta \log \hat P(\text{play}\mid\text{own}, i)$ | no training; $\beta$ chosen on validation (played) | factorising $P(\text{play}) = P(\text{own})\,P(\text{play}\mid\text{own})$ |
| **M5** content-aware BPR | $p_u^\top(\gamma_i + \text{mean}_{f\in F_i} t_f) + b_i$ | BPR loss (M3b sampler) | features in latent-factor models (VBPR-style) |
| **Task B** | logistic regression on user, item and content features | class-balanced log-likelihood + L2 | classification, Ch. 3 |

The rest of Section 3 walks through the code of each family, including its hyper-parameter search on **validation**.
Test results for all models are in Section 4.
