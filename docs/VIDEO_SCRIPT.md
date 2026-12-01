# 视频录制脚本（约 20 分钟）

**讲者与分工**
- **Hanning Sheng**（P1 + P2）：开场、§1 任务、§2 数据与 EDA、Task B、§4 评估
- **Yilin Hu**（P3）：§3 模型阶梯、BPR 与负采样、played 模型（M4 / M4w / M4p）、结论
- **Junyi Guan**（P4）：M5 内容感知 BPR、建模权衡、冷启动、§5 相关工作

**幻灯片**：https://claude.ai/artifact/LoDCAeMgPCkmoC11LPjKvy （共 24 页，顺序与本脚本一致）

**录制时需要打开的窗口**
1. 幻灯片（全屏）
2. `workbook.html`（浏览器）
3. （可选）VS Code。所有代码都已经在 `workbook.html` 里：结果在对应小节，核心函数源码在末尾的 **Appendix A.1–A.7**，所以只开 workbook 就够了。

> **重要**：评分要求视频不能像自动生成的。下面的英文台词是草稿：
> - 每人先照着读两遍，然后**用自己的话讲**，不要逐字念。
> - 数字可以对照幻灯片说，但句子要按自己的习惯改。
> - 讲错一两个字不用重录，自然一点更好。

## 时间总览

| # | 时间 | 讲者 | 幻灯片 / 画面 | 时长 |
|---|---|---|---|---|
| 1 | 0:00 | Hanning | cover | 0:30 |
| 2 | 0:30 | Hanning | question | 0:40 |
| 3 | 1:10 | Hanning | task → **workbook §1.2** | 1:10 |
| 4 | 2:20 | Hanning | metrics | 0:50 |
| 5 | 3:10 | Hanning | data → **workbook 附录 A.1** | 0:55 |
| 6 | 4:05 | Hanning | longtail（可切 workbook §2.3 图） | 0:35 |
| 7 | 4:40 | Hanning | unplayed | 0:45 |
| 8 | 5:25 | Hanning | decisions | 0:20 |
| 9 | 5:45 | Hanning | taskb → **workbook §3.5** | 0:45 |
| 10 | 6:30 | **Yilin** | ladder | 0:45 |
| 11 | 7:15 | Yilin | bpr → **workbook 附录 A.4** | 2:00 |
| 12 | 9:15 | Yilin | played → **workbook 附录 A.5** | 1:15 |
| 13 | 10:30 | **Junyi** | content → **workbook 附录 A.6** | 1:20 |
| 14 | 11:50 | Junyi | tradeoffs | 0:40 |
| 15 | 12:30 | **Hanning** | protocol → **workbook 附录 A.2** | 1:00 |
| 16 | 13:30 | Hanning | results | 0:45 |
| 17 | 14:15 | Hanning | scatter | 0:30 |
| 18 | 14:45 | Hanning | significance | 0:40 |
| 19 | 15:25 | Hanning | sampled | 0:45 |
| 20 | 16:10 | Hanning | segments | 0:40 |
| 21 | 16:50 | **Junyi** | cold | 1:10 |
| 22 | 18:00 | Junyi | steam | 0:50 |
| 23 | 18:50 | Junyi | methods | 0:30 |
| 24 | 19:20 | **Yilin** | conclusion | 0:45 |

**合计约 20:05。**
- Hanning 约 10:50，Yilin 约 4:45，Junyi 约 4:30。
- 不要超过 22 分钟。超时的话先压缩 Hanning 的 §4 部分。

---

## Part 1 · Hanning Sheng（0:00 – 6:30）

### 1. cover（0:00，30 秒）
**画面**：幻灯片 1。

> Hi everyone. We're Hanning Sheng, Yilin Hu, and Junyi Guan, and this is our CSE 158 Assignment 2. I did the data processing, the EDA, the evaluation code, and Task B. Yilin built the BPR models, and Junyi did the content-aware model, cold start, and related work. The video follows our workbook section by section, so every number you see here is also printed in workbook.html.

### 2. question（0:30，40 秒）
**画面**：幻灯片 2。

> Our question starts from one number: about 36% of the games in a Steam library have never been launched. So if you train a recommender on ownership, an unplayed game counts exactly the same as a game someone played for 500 hours. We wanted to know whether we can predict which games people will actually play, not just which ones they'll own, and which modeling choices move us from one to the other. The plan: the task, the data, the models, evaluation, then related work.

### 3. task（1:10，1 分 10 秒）
**画面**：
- 先放幻灯片 3，讲 30 秒。
- 然后切到 `workbook.html` 的 **§1.2 "What one training example and one prediction look like"**。它在 §1 的最后、§2 标题之前，内容是一个代码单元格的 4 段输出：
  1. 一行文字：`user 26810: 55 training games (76% played), 7 validation games, 7 test games`
  2. 训练库表格，列出 title、hours、level，例如 Garry's Mod 278.2 小时
  3. 测试游戏表格，共 7 行，有 `relevant_owned` 和 `relevant_played` 两列
  4. 最后一行：`candidates to rank for this user: 9,130 games; relevant: 7 (owned) / 3 (played)`
- 讲的时候用鼠标依次指这 4 段。

> The task is top-20 recommendation. The input is a user's training library: which games they own, how long they've played each one, and their reviews. The model scores all 9,192 games, and we recommend the top 20 games the user doesn't already own. For ground truth, we hold out 20% of every library at random: 10% for validation and 10% for test.
>
> *（切到 workbook §1.2，指第 1 行输出）*
>
> Here's one real user from our split, user 26810. They have 55 games in training, and they've played 76% of them.
>
> *（指训练库表格）*
>
> This is the input: their games and playtime, for example 278 hours of Garry's Mod.
>
> *（指测试游戏表格）*
>
> And these are the 7 held-out test games, which are the ground truth. For the **owned** target, all 7 count as correct, so the owned column is all True. For **played**, only 3 of them count, because the user never launched the other 4, like Sonic Racing and RIFT.
>
> *（指最后一行）*
>
> The model has to rank 9,130 candidate games for this user, which is everything except what they already own in train and validation. Notice that those 4 unplayed test games are still in the candidate list. For the played target they count as wrong answers, so the model has to learn to push them down. That's what makes played harder.

### 4. metrics（2:20，50 秒）
**画面**：幻灯片 4。

> We have no ratings, so MSE or accuracy don't make sense here. Our main metric is NDCG@20 over the full catalogue, and we fixed that choice before we looked at any test result. The reason is that a user only sees the top of the list. AUC averages over thousands of obscure games, so we report it but never use it to choose a model. Our baselines are random, popularity, and a tuned ItemKNN. As sanity checks, the random model gets AUC 0.5 and an oracle gets 1.0, and that table is in §4.1. We tune on validation, touch test once, and every result has bootstrap confidence intervals.

### 5. data（3:10，55 秒）
**画面**：幻灯片 5 讲 30 秒，然后切到 `workbook.html` 末尾的附录 **A.1 `src/data.py`**，先指 `kcore`，再往下指 `build_dataset`。

> The data is the Australian Steam dataset crawled by Pathak, Gupta and McAuley. The files are Python literals rather than JSON, so we parse them with ast.literal_eval. We drop empty libraries and apply a 5-core filter. That leaves 62,936 users and 9,192 games, with about five million interactions.
>
> *（切到 workbook 附录 A.1）*
>
> This is the kcore function. It keeps removing users and games with fewer than five interactions until nothing changes. And here in build_dataset we split each user's library 80/10/10 with a fixed seed. We also hash the split, so every notebook in the team is guaranteed to use exactly the same data. There are no timestamps, so a temporal split isn't possible; that's a limitation we come back to at the end.

### 6. longtail（4:05，35 秒）
**画面**：幻灯片 6。可以快速切到 workbook §2.3 的 log-log 图，再切回来。

> Two things are extremely long-tailed. The top 1% of games get 27% of all interactions, and the median game has 56 owners while the most popular has almost 36,000. Library sizes too: the median user owns 38 games, but one owns almost 6,000. So popularity is a strong baseline we have to beat, we need smarter negative sampling, and we average metrics per user so heavy users don't dominate.

### 7. unplayed（4:40，45 秒）
**画面**：幻灯片 7。

> This slide is the main observation of the project. Only 63.8% of owned games are ever played, which matches the 64% that Wan and McAuley reported. Reviews are much rarer, under 1% of ownership, so "recommend" is too sparse to be our main target. And which games go unplayed is predictable from the game: cheap games, Strategy games, and games with no store page are left unplayed more often. We also expected bundles to explain unplayed games, but bundled games are actually played *more* often, so that hypothesis was wrong.

### 8. decisions（5:25，20 秒）
**画面**：幻灯片 8。

> This table summarises how each EDA finding turned into a design decision. The last two rows matter most: unplayed rates depend on the game, and most games have tags. Before the main models, I'll test that first point directly with Task B.

### 9. taskb（5:45，45 秒）
**画面**：
- 先放幻灯片 9，讲 15 秒。
- 然后切到 `workbook.html` 的 **§3.5 "Task B: will an owned game be played?"**，依次指以下 3 处：
  1. **§3.5.5 "Final model on the test split"** 的结果表：always played 0.500，game play rate only 0.823，logistic regression (all features) 0.863，表上方还有一行 95% CI。
  2. **§3.5.4 Ablation** 的表：only item behaviour 0.8227；all minus item behaviour 掉到 0.7677。
  3. （时间够的话）**§3.5.6** 的系数图，只扫一眼。

> Task B is a simpler question: given that a user owns a game, will they play it? It's a logistic regression with 30 features, and the play rates are computed leave-one-out so there's no leakage.
>
> *（切到 workbook §3.5.5，指结果表）*
>
> On the test split, always guessing "played" gives AUC 0.5. The game's play rate on its own already gives 0.823, and the full model reaches 0.863, with a tight confidence interval.
>
> *（往上滚到 §3.5.4，指 ablation 表）*
>
> The ablation shows why. Item behaviour alone gets 0.82, and removing it costs the most. So whether a game goes unplayed is mostly a property of the game, and that's exactly the idea Yilin uses in the propensity model. Over to Yilin.

---

## Part 2 · Yilin Hu（6:30 – 10:30）

### 10. ladder（6:30，45 秒）
**画面**：幻灯片 10。

> Thanks Hanning. For modeling, we treat this as ranking from implicit feedback. A game that's missing from your library isn't a game you dislike; you might just not have seen it. That's why we use BPR, which learns a pairwise order rather than a 0/1 label. We built a ladder of models where each step changes one thing: popularity, then ItemKNN, then BPR with three different negative samplers, then three ways to target played games, and finally Junyi's content-aware model.

### 11. bpr（7:15，2 分钟）
**画面**：幻灯片 11 讲 50 秒，然后切到 workbook 附录 **A.4 `src/models/bpr.py`**：
- 先指 `# BPR.sample_negatives`
- 再往上指 `# BPR._sample_hard_not_owned`
- 讲完切回幻灯片 11 右边的数字卡片（0.327 → 0.375 → 0.384，这几个数在 workbook §3.3 里也有）

> BPR scores a user-game pair as a dot product plus a game bias. For each owned game i, it samples a game j the user doesn't own and pushes i above j. What surprised us is how much the choice of j matters. With uniform negatives, M2, validation NDCG is 0.327. Sampling popular games as negatives, M3, raises it to 0.375. Hard negatives, M3b, reach 0.384.
>
> *（切到附录 A.4，指 sample_negatives）*
>
> Here's sample_negatives. If n_neg is above 1, we call the hard sampler. *（往上指 _sample_hard_not_owned）* The hard sampler draws 8 candidate games the user doesn't own, scores them with the current model, and keeps the highest-scoring one. So the model trains on the mistake it's most likely to make right now. A uniform negative is usually some obscure game the model already ranks low, so its gradient is almost zero and it doesn't teach anything.
>
> *（切回幻灯片）*
>
> One practical lesson: we first tuned at a small embedding size. When we moved to K = 256, the old learning rate didn't transfer. Dropping it from 0.005 to 0.002 gained 0.03 to 0.05 for every sampler. And with popularity sampling, if the exponent is too high, at 0.75 or above, accuracy collapses. That's a real trade-off between accuracy and diversity.

### 12. played（9:15，1 分 15 秒）
**画面**：幻灯片 12 讲 45 秒，然后切到 workbook 附录 **A.5 `src/models/propensity.py`**，指 `self.p_play = …` 和 `score` 里的 `base + self.beta * …` 这两行。

> Now the played target. We tried three ideas. M4 adds pairs inside the user's own library: played games above unplayed ones. M4w weights each pair by log playtime. M4p doesn't retrain at all. It factorises the probability of playing into "will own" times "will play given owned", so it just adds β times the log of the game's play rate to M3b's score.
>
> *（切到附录 A.5）*
>
> It's only a few lines. The play rate is smoothed toward the global average and computed from training data only. Then score is base plus β times log p. We chose β = 0.7 on validation, and re-checked it on a fresh sample of validation users. Now Junyi will talk about the content model.

---

## Part 3 · Junyi Guan（10:30 – 12:30）

### 13. content（10:30，1 分 20 秒）
**画面**：幻灯片 13 讲 40 秒，然后切到 workbook 附录 **A.6 `src/models/content_bpr.py`**，指 `ContentBPR` 里的 `item_factors`。

> Thanks Yilin. M5 gives every game a second vector built from its Steam tags and genres. We use 270 tags that appear in at least 20 games, plus 21 genres. A game's vector is its own learned ID vector plus the average of its tag vectors. Everything else is the same as M3b, including the hard negatives, so the only change is how a game is represented.
>
> *（切到附录 A.6，指 item_factors）*
>
> This item_factors method is where that happens. The tag matrix times the tag embeddings, plus the ID embedding if we keep it. Training, hard-negative scoring and inference all call this one method, so they can't get out of sync.
>
> *（切回幻灯片）*
>
> On normal, warm games the test NDCG is 0.388 owned and 0.310 played, basically the same as M3b. Once a game has interaction history, its ID vector already knows what the tags say. Where content does help is cold start, which I'll show later.

### 14. tradeoffs（11:50，40 秒）
**画面**：幻灯片 14。

> This table compares the models on more than accuracy. Popularity and ItemKNN are cheap and easy to explain: "because you own X". The BPR models have about 18.5 million parameters and take 13 to 50 minutes on a GPU. M4p adds no training cost at all. M5 adds tag vectors, and it's the only ranking model that gives a brand-new game a meaningful vector. The measured training times are in §3.6. Hanning will now go through the evaluation.

---

## Part 4 · Hanning Sheng（12:30 – 16:50）

### 15. protocol（12:30，1 分钟）
**画面**：幻灯片 15 讲 20 秒，然后切到 workbook 附录 **A.2 `src/eval.py`**，指 `evaluate` 开头的 `masked = …` 和 `scores[mask] = -np.inf` 这两行。

> Every model goes through one evaluation function, so the comparison is fair. We use the same 10,000 test users for every model.
>
> *（切到附录 A.2）*
>
> The function takes any model's score function. First we mask everything the user already owns outside the test split, by setting those scores to minus infinity. For the played target, relevant is only the played held-out games, but the unplayed held-out games are *not* masked; they stay as candidates and count as misses. Then we compute NDCG, recall, AUC, sampled HR, and bootstrap confidence intervals, all in one pass.

### 16. results（13:30，45 秒）
**画面**：幻灯片 16。

> Here are the test results. The confidence intervals are about plus or minus 0.005, so read this as two winners. For owned, ItemKNN is best with 0.413. With only 2 neighbours, it recommends close siblings of games you already own, for example other games from the same series. For played, M4p is best with 0.328. And notice that every model that improves played loses some owned accuracy.

### 17. scatter（14:15，30 秒）
**画面**：幻灯片 17，用鼠标指右边散点图。

> This scatter shows that trade-off directly. Moving up, to better played, means moving left, to worse owned. ItemKNN is furthest right, M4p is highest. The plain multi-level M4 is dominated: M4w and M4p are better on both targets. And when we remove the owned-unplayed level from M4, it goes straight back to M3b's position.

### 18. significance（14:45，40 秒）
**画面**：幻灯片 18。

> Are these differences real? We ran paired bootstrap tests on the same users. Pairing removes the variation between users, so the intervals are tight, and all 18 comparisons are significant. ItemKNN beats M3b on owned by 0.024. M4p beats M3b on played by 0.017, and it only makes things worse for about 18% of users. And the propensity reranker helps ItemKNN by almost the same amount, so the gain comes from the reranker itself, not from BPR.

### 19. sampled（15:25，45 秒）
**画面**：幻灯片 19。

> This is the evaluation lesson we found most interesting. Many papers use sampled HR@10: rank the true item against 100 random negatives. Across our 18 ItemKNN settings, sampled HR and full NDCG have Kendall tau of minus 0.4, which means they almost reverse the order. Across our final models, they're basically uncorrelated. Uniform BPR is first by AUC and by sampled HR, but ninth by NDCG. ItemKNN is the opposite. So if we'd picked models with sampled metrics, we'd have picked the wrong ones. This matches Krichene and Rendle's 2020 paper.

### 20. segments（16:10，40 秒）
**画面**：幻灯片 20。

> Finally, who benefits from which model? We split test users into quartiles by library size. For users with small libraries, BPR is better than ItemKNN. For big collectors, ItemKNN wins by a lot, because it sums similarities over the whole library, so more games means more evidence. For played, M4p is the best model in every quartile. Coverage is still limited: CF reduces popularity bias but doesn't remove it. Junyi will cover cold start.

---

## Part 5 · Junyi Guan（16:50 – 19:20）

### 21. cold（16:50，1 分 10 秒）
**画面**：幻灯片 21。

> For cold start, we removed 919 games, which is 10% of the catalogue, from training and validation, and asked every model to rank them for 10,000 users. Popularity and ItemKNN can't do it at all: the new games tie at the bottom, which is why their AUC is 0.05. That's not a bug. ID-only BPR also gets almost zero NDCG. Full M5 improves AUC from 0.85 to 0.91, so tags move new games up, but the warm games still have trained ID vectors and win the top 20. Only when we remove the ID vectors, the content-only M5, do new games actually reach the top 20: NDCG 0.023, and the paired interval is clearly above zero. The cost is 37% of warm accuracy, so the practical design is a hybrid: use the content-only scorer just for new games.

### 22. steam（18:00，50 秒）
**画面**：幻灯片 22。

> For related work, three earlier papers used Steam data, each for a different task. Pathak et al. ranked bundles and improved on plain BPR. We rank single games, and we improved BPR in a different way, with better negatives: owned NDCG goes from 0.326 to 0.389. Wan and McAuley modeled the purchase-play-review chain; our played share, 63.8%, matches their 64%, and we also see the chain help played but hurt owned. SASRec reported sampled HR@10 where popularity slightly beat BPR. In our data the order flips, and as Hanning showed, sampled metrics aren't reliable anyway. So we compare the direction of effects, not raw numbers.

### 23. methods（18:50，30 秒）
**画面**：幻灯片 23。

> Each of our models comes from a method paper, and this table shows whether Steam agrees. The biggest one: Dacrema and Rendle found that tuned simple baselines are hard to beat, and we confirmed that, since ItemKNN is our best model for owned. Over to Yilin to wrap up.

---

## Part 6 · Yilin Hu（19:20 – 20:05）

### 24. conclusion（19:20，45 秒）
**画面**：幻灯片 24。

> To sum up: the best model depends on what you're predicting. For owned games, a tuned ItemKNN is best at 0.413. For played games, BPR plus a simple per-game play propensity is best at 0.328, without any extra training. For new games, only the content-only model works. Our main limitations are the random split, because there are no timestamps, a single training seed, and per-game rather than per-user propensity. And the evaluation lesson: choose your metric before you look at test results, because sampled metrics would have picked the wrong models. Thanks for watching.

---

## 录制与剪辑清单
- [ ] 每人单独录自己的部分。用 OBS 或 Zoom 录屏，1080p，戴耳机麦克风。
- [ ] 切到 workbook 时，浏览器缩放到 125–150%，确保代码和表格看得清。
- [ ] 按上面的顺序拼接，在每次换人处加 1 秒淡入淡出。
- [ ] 总时长 18–22 分钟，导出 H.264 mp4。
- [ ] 上传到 Google Drive，设置"知道链接的任何人都可以查看"，把链接写进 `video_url.txt`。
- [ ] 运行 `python scripts/check_submission.py`。
- [ ] 中午前在 Gradescope 提交 `workbook.html` 和 `video_url.txt`。
