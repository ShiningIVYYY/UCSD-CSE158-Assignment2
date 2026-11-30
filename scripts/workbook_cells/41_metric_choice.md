**Why these metrics, and not others.**

* **NDCG@20 is the primary metric.** It is used for model selection on owned validation data, and the choice was fixed before any test run. A user sees a short list, so errors in the top 20 matter and errors at rank 5,000 do not. NDCG also gives more credit to hits near the top. Recall@20 is reported alongside it.
* **AUC is reported but not used to select models.** It averages over *all* (relevant, non-relevant) pairs, so it is dominated by the thousands of obscure games every model ranks low. Popularity already reaches AUC 0.95 while recommending the same ~90 games to everyone.
* **Sampled HR@10 (1 positive vs 100 random negatives) is used only for comparison with SASRec.** Section 4.3 shows that it ranks our models almost in reverse order of the full-ranking metric, as Krichene & Rendle (2020) predict.
* **MSE and accuracy do not apply.** There are no ratings, and "not owned" is not a label.
* **Beyond accuracy.** Coverage@20, the mean popularity of recommended games and the long-tail share show *how* a model wins. A model can reach good accuracy by recommending only blockbusters.
* **Two targets.** We report every model on both *owned* and *played*. This shows which modeling choices trade one for the other: the central question of the project.
* **Uncertainty.** We give 95% bootstrap intervals over users. For comparisons between models, Section 4.2.6 uses **paired** bootstrap tests on the same users, which are much tighter than comparing two separate intervals.
