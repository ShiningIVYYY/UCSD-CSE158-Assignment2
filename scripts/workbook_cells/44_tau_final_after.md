**→ Across model families the disagreement is even starker.** Over the 13 final models, NDCG@20 and sampled HR@10 are essentially **uncorrelated** (τ = +0.08 on owned, p = 0.77), and so are NDCG@20 and AUC (τ = +0.10). Recall@20, also a full-ranking top-K metric, agrees (τ = +0.77).
The rank table shows two reversals:

* **Uniform BPR (M2)** is the *best* model by AUC and by sampled HR@10, but 9th of 13 by NDCG@20.
* **ItemKNN** is the *best* by NDCG@20, but 10th by AUC and by HR@10.

A team selecting by sampled HR@10, the protocol of the SASRec Steam benchmark, would ship the model whose top-20 lists are worst among the BPR variants. This is why NDCG@20 was fixed as the selection metric before any test run.
