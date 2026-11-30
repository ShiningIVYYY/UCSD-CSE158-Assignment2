# Conclusion

**Owned ≠ played, and the best model depends on which one you ask for.** All numbers are test NDCG@20 with 95% bootstrap CIs (Section 4.2).

| Question | Answer |
|---|---|
| Best model for **owned** | **ItemKNN** (Jaccard, 2 neighbours), 0.413. Even the best tuned BPR (M3b, 0.389) is significantly worse (paired test, Section 4.2.6). |
| Best model for **played** | **M4p** = M3b + β·log P(play \| own), 0.328, vs 0.293 for ItemKNN and 0.311 for M3b. It needs no extra training. |
| What helped BPR most | the negative sampler: uniform 0.326 → popularity$^{0.25}$ 0.378 → hard negatives 0.389 (owned), and lr 0.002 at $K=256$ |
| What moved accuracy from owned to played | multi-level pairs (M4), playtime weighting (M4w) and the play-propensity reranker (M4p). All three lose owned accuracy. M4p has the best played score, M4w the best balance. |
| Did the behaviour chain help? | only its *owned-unplayed* level. Removing it makes M4 identical to M3b; the *recommended* level (0.25% of interactions) has no effect. |
| Did content help? | not for warm games (M5 ≈ M3b). For new games, only the content-only variant reaches the top 20 (cold NDCG@20 0.023 vs ≈0). |
| Task B | whether an owned game gets played is mostly a property of the game and the user (AUC 0.863). This explains why a per-game propensity (M4p) works. |
| Who benefits | BPR beats ItemKNN on owned for the smallest libraries (Q1: 0.374 vs 0.347); ItemKNN wins as libraries grow. M4p is the best played model in every library-size quartile (Section 4.4.1). |
| Evaluation lesson | across 13 final models, sampled HR@10 and AUC are uncorrelated with full-ranking NDCG@20 (τ ≈ 0.1). Uniform BPR ranks 1st by AUC but 9th by NDCG@20 (Section 4.3). |

**Limitations.**

* There are no timestamps, so we use a random 80/10/10 split. "Will own" means "is in the library", not "will buy next".
* Each configuration was trained with one seed. Our CIs cover user sampling, not training randomness.
* $K$ was capped at 256 although accuracy was still rising (Section 3.3.3.7).
* The propensity is per game; a per-user version (exposure models, Liang et al. 2016) is the natural next step.
* The cold-start split holds out games at random after 5-core filtering, which is easier than a real new release.

**Future work.**

* A hybrid that routes new games to content-only M5.
* Per-user play propensity.
* Sequential models on the timestamped Steam reviews data (SASRec), with a chronological split.
