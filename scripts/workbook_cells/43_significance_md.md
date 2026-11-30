### 4.2.6 Are the differences real? Paired bootstrap tests

Two models are evaluated on **the same 10,000 test users**, so the right test is paired. For each user we take the difference in NDCG@20 and resample users 2,000 times.
The table reports the mean difference, its 95% CI, a two-sided bootstrap p-value and the share of users for whom model A is strictly better than model B.
Pairing removes the large between-user variance that the separate CIs above include.
