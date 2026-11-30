## 1.2 What one training example and one prediction look like

Below is one real evaluation user. The **input** is the training library: games and lifetime playtime.
The **ground truth** is the held-out test games. For the *played* target, only held-out games with playtime > 0 count as relevant.
The model has to score all 9,192 games. Games the user already owns in train or validation are masked.
