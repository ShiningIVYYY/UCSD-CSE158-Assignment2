# P4 presentation outline and speaker notes

Use the **owned and played cold-start plot** from the executed P4 notebook. The result slides refer to the 4,096-user pilot with a four-epoch cap.

## Slide 1 · Content-aware BPR (1:10)

**On the slide**

- Game vector = item-ID vector + mean of retained tag and genre vectors
- 270 tags, 21 genres, metadata coverage for 83.5% of held-out games
- P3 BPR settings, including eight hard-negative candidates
- Warm pilot NDCG@20, ID-only → M5  
  Owned **0.2406 → 0.2375** · Played **0.2144 → 0.2228**

**Speaker notes**

A game with training interactions can learn its own vector. M5 also gives games a shared vector based on the tags and genres in Steam metadata. The content vector is the average of the label vectors, which lets users transfer preferences learned from training games to games with similar metadata. In the code, `item_factors` returns the same combined vector during training and scoring. We keep P3's objective and hard-negative settings so the matched-budget pilot isolates the representation change. On the warm test, the point estimate falls slightly for owned NDCG and rises for played NDCG.

## Slide 2 · Cold-start ranking (1:20)

**On the slide**

- 919 games held out from both training and validation
- Cold items excluded from training negatives
- Full catalogue ranking, with cold games as the relevant set
- Owned cold NDCG@20  
  ID-only **0.00017** · M5 **0.00038** · M5 without ID vectors **0.01393**
- Owned AUC **0.8900 → 0.9407** for ID-only BPR versus M5

**Speaker notes**

We remove every interaction with 10% of the catalogue from training and validation. We also exclude those games from negatives so the optimizer never directly updates them. We rank all eligible games, so the cold games still compete with games backed by training feedback. Metadata improves overall owned ranking by AUC, while both full M5 Top-20 confidence intervals for the paired difference from ID-only BPR include zero. Removing the ID vectors during training raises cold NDCG@20 for both targets, with owned improvement of 0.01376 over ID-only BPR and a paired 95% interval of [0.01253, 0.01499]. It also lowers warm validation NDCG on the cold split. The result is consistent with warm and cold score competition affecting the Top-20. Our experiment cannot isolate the influence of that competition from how the user vectors change when we refit.

## Slide 3 · Steam bundles and behavior chains (1:20)

**On the slide**

| Paper | Reported Steam result | Team result |
|---|---|---|
| Pathak et al. (2017) | Bundle AUC 0.8624 → 0.90276 | Uniform to hard-negative BPR raises owned NDCG@20 from 0.3259 to 0.3891 |
| Wan & McAuley (2018) | Last-stage AUC 0.963 → 0.968 | Hard-negative to multilevel BPR raises played NDCG@20 from 0.3106 to 0.3159 |

**Speaker notes**

Pathak uses the Australian Steam community data to rank bundles. Their stronger model combines member games with bundle size and compatibility. Their cold-bundle test keeps constituent-game interactions available, while our experiment holds out game interactions. They match the popularity of positive and negative items for evaluation. We use all eligible candidates for AUC and change sampling during training. Wan and McAuley model successive behavior stages and evaluate recommendation as the last stage. Our M4 uses a simpler ranking loss with graded training labels. Both projects see value in behavior levels for the more explicit target, although our played target is much denser than their recommended target.

Sources: [Pathak et al., SIGIR 2017](https://cseweb.ucsd.edu/~jmcauley/pdfs/sigir17.pdf) and [Wan & McAuley, RecSys 2018](https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18b.pdf).

## Slide 4 · Temporal and sampled evaluation (1:10)

**On the slide**

| Sampled Hit@10 / NDCG@10 | Popularity | BPR | SASRec |
|---|---:|---:|---:|
| Kang & McAuley Steam reviews | 0.7172 / 0.4535 | 0.7061 / 0.4436 | 0.8729 / 0.6306 |
| Our archived owned test | 0.8520 / 0.6143 | 0.9446 / 0.7658 | — |

**Speaker notes**

Kang and McAuley use timestamps to predict the next Steam review interaction. Their test uses a user's latest event, scored against 100 random negatives. We use the same number of sampled negatives, but our ownership data supports a random holdout. The two tasks produce different popularity versus BPR orderings, so a score comparison across papers is useful mainly for explaining the evaluation conditions. In our own evaluation the full-catalogue ranking is the main result because the recommender has to choose its Top-20 from the entire eligible catalogue.

Source: [Kang & McAuley, ICDM 2018](https://arxiv.org/abs/1808.09781).
