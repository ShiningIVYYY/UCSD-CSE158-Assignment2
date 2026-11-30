**→ Every step of the story survives a paired test.** All 18 comparisons have bootstrap CIs that exclude zero (p < 0.001 everywhere except M4 vs M3b on played, p = 0.001).

* **Owned:** ItemKNN beats the best BPR (M3b) by **+0.024 [+0.020, +0.028]**, so the owned winner is ItemKNN, not BPR. Every played-oriented variant pays a significant owned cost against M3b: −0.077 (M4), −0.029 (M4w), −0.041 (M4p).
* **Played:** M4p beats M3b by **+0.017 [+0.016, +0.019]** and ItemKNN by **+0.035 [+0.031, +0.040]**. M4's played gain over M3b is real but small (+0.005 [+0.002, +0.009]).
* **Per-user win rates show how the gain happens.** M4p is better than M3b for 47.5% of users and worse for only 17.9% on played; the rest are ties. The reranker rarely hurts a user's played list. On owned, its losses (45.2%) outnumber its wins (27.8%).
* The same propensity applied to ItemKNN (M1p) gives a similar played gain (+0.018), so the effect comes from the reranker, not from BPR.
