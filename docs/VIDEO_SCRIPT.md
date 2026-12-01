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
| 1 | 0:00 | Hanning | cover | 0:20 |
| 2 | 0:20 | Hanning | question | 0:30 |
| 3 | 0:50 | Hanning | task → **workbook §1.2** | 1:10 |
| 4 | 2:00 | Hanning | metrics | 0:35 |
| 5 | 2:35 | Hanning | data（只放幻灯片） | 0:30 |
| 6 | 3:05 | Hanning | longtail | 0:25 |
| 7 | 3:30 | Hanning | unplayed | 0:35 |
| 8 | 4:05 | Hanning | decisions | 0:10 |
| 9 | 4:15 | Hanning | taskb → **workbook §3.5.5** | 0:40 |
| 10 | 4:55 | **Yilin** | ladder | 0:45 |
| 11 | 5:40 | Yilin | bpr → **workbook 附录 A.4** | 2:00 |
| 12 | 7:40 | Yilin | played → **workbook 附录 A.5** | 1:15 |
| 13 | 8:55 | **Junyi** | content → **workbook 附录 A.6** | 1:20 |
| 14 | 10:15 | Junyi | tradeoffs | 0:40 |
| 15 | 10:55 | **Hanning** | protocol → **workbook 附录 A.2** | 1:00 |
| 16 | 11:55 | Hanning | results | 0:45 |
| 17 | 12:40 | Hanning | scatter | 0:30 |
| 18 | 13:10 | Hanning | significance | 0:40 |
| 19 | 13:50 | Hanning | sampled | 0:45 |
| 20 | 14:35 | Hanning | segments | 0:40 |
| 21 | 15:15 | **Junyi** | cold | 1:10 |
| 22 | 16:25 | Junyi | steam | 0:50 |
| 23 | 17:15 | Junyi | methods | 0:30 |
| 24 | 17:45 | **Yilin** | conclusion | 0:45 |

**计划合计约 18:30。**
- Hanning 约 9:15，Yilin 约 4:45，Junyi 约 4:30。
- 实际录制通常比计划慢 30% 左右（Part 1 第一版计划 6:30，实录 9 分钟），所以计划留短一些。每人录完先看一下时长：
  - Part 1 实录不超过 6:30
  - Yilin 合计不超过 6:00
  - Junyi 合计不超过 6:00
- 不要超过 22 分钟。超时的话先压缩 Hanning 的 §4 部分。

---

## Part 1 · Hanning Sheng（0:00 – 4:55）

> 精简版。目标是实际录制约 6 分钟以内。
> - 只切 workbook 两次：§1.2 和 §3.5。
> - data 和 decisions 两页只讲幻灯片，不切画面。

### 1. cover（0:00，20 秒）
**画面**：幻灯片 1。

> Hi, we're Hanning Sheng, Yilin Hu and Junyi Guan. I did the data, EDA, evaluation and Task B, Yilin built the BPR models, and Junyi did the content model, cold start and related work.

### 2. question（0:20，30 秒）
**画面**：幻灯片 2。

> About 36% of games in a Steam library are never launched. A recommender trained on ownership can't tell those apart from games people actually play. So our question is: can we predict which games a user will *play*, not just own, and which modeling choices make the difference?

### 3. task（0:50，1 分 10 秒）
**画面**：
- 幻灯片 3 讲 15 秒。
- 然后切到 `workbook.html` **§1.2**（§1 最后、§2 标题正上方），依次指这 3 处：
  1. 第一行 `user 26810: 55 training games …`
  2. 测试游戏表格里的两列 True/False
  3. 最后一行 `candidates to rank …`

> We recommend the top 20 games out of 9,192, and we hold out 20% of each library as validation and test.
>
> *（切到 workbook §1.2）*
>
> Here's one real user. They have 55 games in training, and 7 held-out test games. For the **owned** target, all 7 are correct answers. For **played**, only 3 are, because the user never launched the other 4. And those 4 stay in the candidate list, so if the model ranks them high, it's wrong. That's why played is the harder target.

### 4. metrics（2:00，35 秒）
**画面**：幻灯片 4。

> Our main metric is NDCG@20 on the full catalogue, chosen before we looked at test results, because users only see the top of the list. We also report AUC and sampled HR, but don't use them to pick models; you'll see why later. Baselines are random, popularity and a tuned ItemKNN, and everything has bootstrap confidence intervals.

### 5. data（2:35，30 秒）
**画面**：幻灯片 5（不切画面）。

> The data is the Australian Steam dataset from Pathak, Gupta and McAuley. After removing empty libraries and a 5-core filter, we have about 63,000 users, 9,200 games and five million interactions. The split is per user, 80/10/10, with a fixed seed. There are no timestamps, so it's a random split.

### 6. longtail（3:05，25 秒）
**画面**：幻灯片 6。

> Popularity is extremely skewed: the top 1% of games get 27% of all interactions. Library sizes are skewed too, from a median of 38 games to almost 6,000. So popularity is a strong baseline, and we average metrics per user.

### 7. unplayed（3:30，35 秒）
**画面**：幻灯片 7。

> The key observation: only 63.8% of owned games are ever played, the same as Wan and McAuley found. Reviews are too rare to be a main target. And whether a game goes unplayed depends mostly on the game: cheap games and Strategy games are left unplayed more often. We expected bundles to matter, but that turned out to be wrong.

### 8. decisions（4:05，10 秒）
**画面**：幻灯片 8（停留 10 秒，不用逐行讲）。

> This table maps each finding to a modeling decision. The last point, that unplayed depends on the game, I'll test directly with Task B.

### 9. taskb（4:15，40 秒）
**画面**：
- 幻灯片 9 讲 10 秒。
- 然后切到 `workbook.html` **§3.5.5 "Final model on the test split"**，指结果表的 4 行。

> Task B asks: given a user owns a game, will they play it? We use logistic regression with 30 features.
>
> *（切到 workbook §3.5.5）*
>
> On test, always guessing "played" gives AUC 0.5. The game's play rate alone gives 0.823, and the full model 0.863. So unplayed purchases are mostly a property of the game, and that's what Yilin builds on. Over to Yilin.

---

## Part 2 · Yilin Hu（4:55 – 8:55）

### 10. ladder（4:55，45 秒）
**画面**：幻灯片 10。

> Thanks Hanning. For modeling, we treat this as ranking from implicit feedback. A game that's missing from your library isn't a game you dislike; you might just not have seen it. That's why we use BPR, which learns a pairwise order rather than a 0/1 label. We built a ladder of models where each step changes one thing: popularity, then ItemKNN, then BPR with three different negative samplers, then three ways to target played games, and finally Junyi's content-aware model.

### 11. bpr（5:40，2 分钟）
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

### 12. played（7:40，1 分 15 秒）
**画面**：幻灯片 12 讲 45 秒，然后切到 workbook 附录 **A.5 `src/models/propensity.py`**，指 `self.p_play = …` 和 `score` 里的 `base + self.beta * …` 这两行。

> Now the played target. We tried three ideas. M4 adds pairs inside the user's own library: played games above unplayed ones. M4w weights each pair by log playtime. M4p doesn't retrain at all. It factorises the probability of playing into "will own" times "will play given owned", so it just adds β times the log of the game's play rate to M3b's score.
>
> *（切到附录 A.5）*
>
> It's only a few lines. The play rate is smoothed toward the global average and computed from training data only. Then score is base plus β times log p. We chose β = 0.7 on validation, and re-checked it on a fresh sample of validation users. Now Junyi will talk about the content model.

---

## Part 3 · Junyi Guan（8:55 – 10:55）

### 13. content（8:55，1 分 20 秒）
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

### 14. tradeoffs（10:15，40 秒）
**画面**：幻灯片 14。

> This table compares the models on more than accuracy. Popularity and ItemKNN are cheap and easy to explain: "because you own X". The BPR models have about 18.5 million parameters and take 13 to 50 minutes on a GPU. M4p adds no training cost at all. M5 adds tag vectors, and it's the only ranking model that gives a brand-new game a meaningful vector. The measured training times are in §3.6. Hanning will now go through the evaluation.

---

## Part 4 · Hanning Sheng（10:55 – 15:15）

### 15. protocol（10:55，1 分钟）
**画面**：幻灯片 15 讲 20 秒，然后切到 workbook 附录 **A.2 `src/eval.py`**，指 `evaluate` 开头的 `masked = …` 和 `scores[mask] = -np.inf` 这两行。

> Every model goes through one evaluation function, so the comparison is fair. We use the same 10,000 test users for every model.
>
> *（切到附录 A.2）*
>
> The function takes any model's score function. First we mask everything the user already owns outside the test split, by setting those scores to minus infinity. For the played target, relevant is only the played held-out games, but the unplayed held-out games are *not* masked; they stay as candidates and count as misses. Then we compute NDCG, recall, AUC, sampled HR, and bootstrap confidence intervals, all in one pass.

### 16. results（11:55，45 秒）
**画面**：幻灯片 16。

> Here are the test results. The confidence intervals are about plus or minus 0.005, so read this as two winners. For owned, ItemKNN is best with 0.413. With only 2 neighbours, it recommends close siblings of games you already own, for example other games from the same series. For played, M4p is best with 0.328. And notice that every model that improves played loses some owned accuracy.

### 17. scatter（12:40，30 秒）
**画面**：幻灯片 17，用鼠标指右边散点图。

> This scatter shows that trade-off directly. Moving up, to better played, means moving left, to worse owned. ItemKNN is furthest right, M4p is highest. The plain multi-level M4 is dominated: M4w and M4p are better on both targets. And when we remove the owned-unplayed level from M4, it goes straight back to M3b's position.

### 18. significance（13:10，40 秒）
**画面**：幻灯片 18。

> Are these differences real? We ran paired bootstrap tests on the same users. Pairing removes the variation between users, so the intervals are tight, and all 18 comparisons are significant. ItemKNN beats M3b on owned by 0.024. M4p beats M3b on played by 0.017, and it only makes things worse for about 18% of users. And the propensity reranker helps ItemKNN by almost the same amount, so the gain comes from the reranker itself, not from BPR.

### 19. sampled（13:50，45 秒）
**画面**：幻灯片 19。

> This is the evaluation lesson we found most interesting. Many papers use sampled HR@10: rank the true item against 100 random negatives. Across our 18 ItemKNN settings, sampled HR and full NDCG have Kendall tau of minus 0.4, which means they almost reverse the order. Across our final models, they're basically uncorrelated. Uniform BPR is first by AUC and by sampled HR, but ninth by NDCG. ItemKNN is the opposite. So if we'd picked models with sampled metrics, we'd have picked the wrong ones. This matches Krichene and Rendle's 2020 paper.

### 20. segments（14:35，40 秒）
**画面**：幻灯片 20。

> Finally, who benefits from which model? We split test users into quartiles by library size. For users with small libraries, BPR is better than ItemKNN. For big collectors, ItemKNN wins by a lot, because it sums similarities over the whole library, so more games means more evidence. For played, M4p is the best model in every quartile. Coverage is still limited: CF reduces popularity bias but doesn't remove it. Junyi will cover cold start.

---

## Part 5 · Junyi Guan（15:15 – 17:45）

### 21. cold（15:15，1 分 10 秒）
**画面**：幻灯片 21。

> For cold start, we removed 919 games, which is 10% of the catalogue, from training and validation, and asked every model to rank them for 10,000 users. Popularity and ItemKNN can't do it at all: the new games tie at the bottom, which is why their AUC is 0.05. That's not a bug. ID-only BPR also gets almost zero NDCG. Full M5 improves AUC from 0.85 to 0.91, so tags move new games up, but the warm games still have trained ID vectors and win the top 20. Only when we remove the ID vectors, the content-only M5, do new games actually reach the top 20: NDCG 0.023, and the paired interval is clearly above zero. The cost is 37% of warm accuracy, so the practical design is a hybrid: use the content-only scorer just for new games.

### 22. steam（16:25，50 秒）
**画面**：幻灯片 22。

> For related work, three earlier papers used Steam data, each for a different task. Pathak et al. ranked bundles and improved on plain BPR. We rank single games, and we improved BPR in a different way, with better negatives: owned NDCG goes from 0.326 to 0.389. Wan and McAuley modeled the purchase-play-review chain; our played share, 63.8%, matches their 64%, and we also see the chain help played but hurt owned. SASRec reported sampled HR@10 where popularity slightly beat BPR. In our data the order flips, and as Hanning showed, sampled metrics aren't reliable anyway. So we compare the direction of effects, not raw numbers.

### 23. methods（17:15，30 秒）
**画面**：幻灯片 23。

> Each of our models comes from a method paper, and this table shows whether Steam agrees. The biggest one: Dacrema and Rendle found that tuned simple baselines are hard to beat, and we confirmed that, since ItemKNN is our best model for owned. Over to Yilin to wrap up.

---

## Part 6 · Yilin Hu（17:45 – 18:30）

### 24. conclusion（17:45，45 秒）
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
