# Owned ≠ Played: predicting which Steam games users will actually play

**CSE 158/258 Assignment 2, Fall 2026.** This notebook accompanies our ~20-minute video, and the video follows it section by section.
Every number on the slides is printed in an output cell below. The code lives in this notebook and in the `src/` package of our repository.

**The question.** In the Australian Steam data, 36% of the games in a user's library have never been launched. A recommender trained on
ownership treats such a game exactly like one played for 500 hours. We study top-20 game recommendation with **two targets**, evaluated on the same held-out games:

* **owned**: predict which games are in the user's library;
* **played**: predict which games the user has actually played. Held-out games that are owned but never played count as wrong answers.

We then ask which model choices move accuracy from one target to the other.

| Section | Contents |
|---|---|
| [1. Predictive task](#1.-Predictive-task) | inputs/outputs, two targets, metrics, baselines, validity checks |
| [2. Exploratory analysis](#2.-Exploratory-analysis,-data-collection-and-pre-processing) | data source, 5-core filtering, long tails, the owned → played → recommended chain |
| [3. Modeling](#3.-Modeling) | M0 popularity, M1 ItemKNN, M2–M4 BPR family (negative sampling, multi-level, play propensity), M5 content-aware BPR, Task B logistic regression, trade-offs |
| [4. Evaluation](#4.-Evaluation) | protocol, test results with CIs, paired significance tests, sampled vs full ranking, segments, cold start, examples |
| [5. Related work](#5.-Related-work) | three Steam papers compared with our numbers, plus the method papers |
| [Conclusion](#Conclusion) | what worked, what did not, and limitations |

**Model ladder** (names are used throughout; results are in `results/<name>.csv`):
M0 popularity → M1 ItemKNN → M2 BPR (uniform negatives) → M3 BPR (popularity negatives) → M3b BPR (hard negatives)
→ M4 multi-level BPR / M4w playtime-weighted / M4p play-propensity reranker → M5 content-aware BPR. Task B is a side task: a logistic-regression model that predicts whether an owned game will be played.

**Reproducibility.** Seed 158 everywhere. The split is frozen (`split_hash = d7de5bf460aa`). Hyper-parameters are tuned on validation only, and each final model is evaluated on test once.
The latent-factor models are trained on a GPU by `scripts/train_final_p3.py` and `scripts/run_p4.py`. This notebook loads those checkpoints and result files only if their stored configuration matches the code below. Otherwise it trains the models itself.
