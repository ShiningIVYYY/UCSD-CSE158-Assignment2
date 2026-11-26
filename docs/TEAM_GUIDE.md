# 组员指南（必读）

这份文档告诉每位组员：第一次怎么把环境配好、每天怎么用 Git 协作、自己具体负责什么、什么时候交、交成什么样子。
有问题先看最后的 **常见问题**，还解决不了就在群里 @ leader。

完整的项目计划（选题理由、模型、评估、相关工作）见：https://claude.ai/artifact/JyDZn8z1xkVpTakLewAJ8R

---

## 0. 一句话了解项目

**Owned ≠ Played**：Steam 用户的游戏库里有 36% 的游戏从没玩过。我们做 Top-K 游戏推荐，分别评估“会拥有哪些游戏”和“会真正玩哪些游戏”，并比较一组从简单到复杂的模型：
流行度 → ItemKNN → BPR-MF → 负样本按流行度采样的 BPR → 多级 BPR → 内容感知 BPR。
另外有一个附加任务：用户买了某款游戏后，会不会去玩（逻辑回归）。

---

## 1. 第一次配置（今天完成，约 20 分钟）

### 1.1 接受仓库邀请
仓库是私有的。leader 会在 GitHub 上把你加为 collaborator，请到邮箱或 https://github.com/notifications 里点 **Accept invitation**。
没收到邀请的话，把你的 GitHub 用户名发到群里。

### 1.2 配置 Git（只需一次）
```bash
git config --global user.name  "你的 GitHub 用户名"
git config --global user.email "你 GitHub 账号绑定的邮箱"
```

### 1.3 克隆仓库
```bash
git clone https://github.com/ShiningIVYYY/UCSD-CSE158-Assignment2.git
cd UCSD-CSE158-Assignment2
```
如果提示输入密码：GitHub 不接受账号密码，需要用 Personal Access Token，或者先安装 GitHub CLI 并运行 `gh auth login`，按提示登录即可（推荐后者）。

### 1.4 Python 环境
需要 Python 3.9 或更高版本（Mac 自带的 3.9 就可以）。整个环境约 900 MB，主要是 PyTorch；只有 P3、P4 训练模型时需要 PyTorch。
**不想在本地安装的话，可以用 Google Colab**，见 1.7 节。
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows 用: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install               # 必做！提交时会自动清除 notebook 输出，避免合并冲突
```
`.venv/` 已经在 `.gitignore` 里，不会被提交。

### 1.5 下载数据
```bash
./scripts/download.sh              # 约 80 MB，下载到 data/，不会进 git
```
Windows 用户如果不能运行 `.sh` 文件，就打开这个脚本，把里面的 4 个链接手动下载到 `data/` 目录。

> ⚠️ 这些 `.json.gz` 文件**不是严格的 JSON**，每一行是一个 Python 字面量。必须用 `ast.literal_eval(line)` 解析，用 `json.loads` 会报错。
> 等 P1 的 `src/data.py` 合并后，大家统一调用它读取数据，不要自己再写一遍解析代码。

### 1.6 自检
```bash
git pull
ls data/                          # 应该能看到 4 个 .json.gz 文件
python -m src.data                # 第一次运行约 3 分钟（解析并缓存数据），之后约 15 秒
```
最后一步的输出里应该有 `split_hash=d7de5bf460aa`。**如果你的值不一样，马上在群里说**，否则我们的结果没法比较。
完成后在群里回复“环境 OK”。

### 1.7 不想在本地安装：用 Google Colab
Colab 自带 numpy、pandas、scikit-learn、PyTorch，不用安装任何东西，还可以用免费 GPU。在 Colab 新建一个 notebook，第一个单元格运行：
```python
from getpass import getpass
token = getpass("GitHub token: ")    # 在 GitHub → Settings → Developer settings → Personal access tokens 生成，勾选 repo 权限
!git clone https://{token}@github.com/ShiningIVYYY/UCSD-CSE158-Assignment2.git
%cd UCSD-CSE158-Assignment2
!bash scripts/download.sh
import sys; sys.path.insert(0, ".")
from src.data import build_dataset
ds = build_dataset(); print(ds)
```
用 `getpass` 输入 token，token 不会保存在 notebook 里。**不要把 token 直接写进代码或提交到仓库。**
注意：Colab 断开后文件会丢失，每次都要重新运行上面的单元格。改好的代码要在 Colab 里 `git add / commit / push`，或者下载下来在本地提交。

---

## 2. 每天的 Git 工作流

### 规则
- **不要直接往 `main` 推送代码。** 每个人在自己的分支上开发，通过 Pull Request（PR）合并。
- 分支命名：`p1-data`、`p2-eval`、`p3-bpr`、`p4-content`。做新的子任务时可以开新分支，例如 `p3-multilevel`。
- 共享的逻辑写在 `src/` 下的 `.py` 文件里；`notebooks/` 放各自的草稿 notebook，文件名带上自己的编号，例如 `bpr_P3.ipynb`。**不要修改别人的 notebook。**
- `workbook.ipynb`（最终提交版）只由 P1 编辑。

### 第一次创建自己的分支
```bash
git checkout main
git pull
git checkout -b p3-bpr             # 换成你自己的分支名
```

### 每天开始工作前：把 main 的最新代码同步到你的分支
```bash
git checkout main && git pull
git checkout p3-bpr
git merge main                     # 拿到别人已经合并的代码，比如 data.py 和 eval.py
```

### 提交并推送
```bash
git add src/models/bpr.py notebooks/bpr_P3.ipynb    # 明确列出文件，不要用 git add .
git commit -m "Add BPR-MF training loop with uniform negative sampling"
git push -u origin p3-bpr          # 第一次推送时加 -u，之后只需 git push
```
commit message 用英文写，说明这次改了什么，一行就够。

### 开 PR
1. 推送后打开仓库主页，点 **Compare & pull request**（或者运行 `gh pr create`）。
2. 标题写清楚做了什么；描述里写：
   - 改了哪些文件
   - 怎么验证的（跑了哪些代码，得到了哪些数字）
   - 需要 reviewer 重点看的地方
3. Reviewer 选 leader。leader 当天会审完并合并。
4. 合并后，回到第 2 节开头的步骤，把 main 同步到你的分支。

### 哪些东西不能提交
- `data/` 里的任何文件、`.json.gz`、`.mp4`、导出的 `.html`（这些都已在 `.gitignore` 里）
- 超过 10 MB 的文件（例如模型权重）。确实需要共享的，放到组里的 Google Drive。
- 密码、token 等任何密钥

---

## 3. 代码约定（所有人必须遵守）

这些约定保证四个人的结果能放进同一张表里比较。

### 3.1 统一随机种子
所有地方的随机种子都用 `SEED = 158`（numpy、torch、random 都要设置）。

### 3.2 数据接口（P1 在 `src/data.py` 中提供）
```python
from src.data import build_dataset
ds = build_dataset()   # 默认：5-core 过滤，每个用户的游戏按 80/10/10 随机分成 train/val/test，seed=158

ds.n_users, ds.n_items
ds.user2idx, ds.item2idx          # 原始 id 到连续整数下标的映射
ds.train, ds.val, ds.test         # DataFrame，列为: u, i, playtime, played(bool), level(int)
ds.train_matrix                   # scipy.sparse.csr_matrix [n_users, n_items]，值为 1
ds.games                          # 游戏元数据 DataFrame，按下标 i 对齐（含 genres, tags, price ...）
ds.split_hash                     # 数据划分的校验码，所有人的值必须相同

ds_cold = build_dataset(cold_item_frac=0.1)   # 冷启动实验：随机抽 10% 的游戏，从训练集中完全移除
ds_cold.cold_items                # 被移除的游戏下标
```
`level` 的定义：0 = 没有拥有，1 = 拥有但游戏时长为 0，2 = 玩过，3 = 写了评论并推荐。

✅ **`data.py` 已经完成并合并到 main。** 实际数字：5-core 过滤后共 62,936 个用户、9,192 款游戏；训练/验证/测试集分别有 4,055,653 / 508,897 / 508,897 条记录；63.8% 的游戏玩过；`split_hash = d7de5bf460aa`。
冷启动划分 `build_dataset(cold_item_frac=0.1)` 移除 919 款游戏，`split_hash = 5bc4e5dbf7df`。
`ds.games` 中有 84.6% 的游戏有元数据（类型、标签、价格）；`ds.games.in_bundle` 标记游戏是否出现在捆绑包中。
另外还有 `ds.item_popularity()` 可以直接用，它只用训练集计算各游戏的拥有人数。

### 3.3 模型接口
每个模型都要提供一个打分函数：
```python
def score_fn(user_idx: np.ndarray) -> np.ndarray:
    """返回形状为 [len(user_idx), ds.n_items] 的分数矩阵，分数越高越推荐。"""
```
不需要自己排除训练集中的游戏，`evaluate` 会自动处理。

### 3.4 评估接口（P2 在 `src/eval.py` 中提供）
```python
from src.eval import evaluate, save_results
m = evaluate(score_fn, ds, split="val", k=20, target="owned")   # target 可以是 "owned" 或 "played"
# m = {"recall@20": ..., "ndcg@20": ..., "auc": ..., "coverage@20": ..., "avg_pop@20": ...}
#     每个指标还会附带对应的 _ci_low 和 _ci_high（bootstrap 95% 置信区间）
save_results("bpr_uniform", m, split="test", target="played")
# 结果写入 results/bpr_uniform.csv，列为: model,split,target,metric,value,ci_low,ci_high
```
**不要自己写评估代码。** 所有数字都必须由 `evaluate` 计算，否则无法比较。

✅ **`eval.py` 已经完成并合并到 main**，用法和结果见 `notebooks/eval_P2.ipynb`。补充几点：
- **调参时**用 `evaluate(..., split="val", n_users=5000, n_boot=0)`，每次只要几秒；**最终结果**用 `split="test"` 和默认参数（1 万用户、200 次 bootstrap），只跑一次。
- **选模型统一看验证集上 `target="owned"` 的 NDCG@20。** 不要用 AUC 或采样 HR@10 选模型：在 ItemKNN 上，这两个指标和 NDCG@20 选出的模型正好相反（Kendall τ = −0.40）。
- **两个 target 都要跑**：`target="owned"` 和 `target="played"`。
- **结果命名**：`save_results("M2_bpr", r, split="test", target="owned")`。模型名以编号开头（M2_、M3_、M4_、M5_），方便在汇总表里排序。
- 冷启动实验：在 `build_dataset(cold_item_frac=0.1)` 上评估，传入 `item_subset=ds_cold.cold_items`。只看长尾游戏：传入 `item_subset=tail_items(ds)`。
- 汇总所有模型的结果：运行 `python scripts/make_summary.py`。

**要超过的基线（测试集 NDCG@20）：** ItemKNN 在 owned 上 0.413，在 played 上 0.293；流行度分别是 0.197 和 0.193。

### 3.5 防止数据泄漏（评审最容易抓的扣分点）
- 流行度、物品共现、用户的类型偏好、游戏的游玩比例等统计量，**只能用 `ds.train` 计算**。
- 调参只看 `split="val"`。确定最终参数后，**`split="test"` 只运行一次**。
- 冷启动实验里，模型不能看到 `cold_items` 在训练集中的任何交互。

### 3.6 Notebook 写法
评审不会运行我们的代码，只会看导出的 HTML。所以：
- 每段代码前用一个 Markdown 单元格说明：这段代码要做什么，为什么这样做。
- 图表都要有标题、坐标轴名称，有单位的要写单位（游戏时长单位是分钟）。
- 不要打印超长的输出。用 `df.head()`，不要直接打印整个 DataFrame。

---

## 4. 每个人的任务

每一项都对应 GitHub 上的一个 Issue。做完一项，就在 Issue 里打勾。

### P1 · 数据与整合（leader）
- [ ] 11/24：仓库骨架、`download.sh`（已完成）
- [ ] **11/25 18:00 前：`src/data.py`**，实现 3.2 节的全部接口，并在 PR 里贴出 `split_hash` 和过滤前后的统计数字
- [ ] EDA 图表（第 2 节）。每张图都要引出一个建模决策：
  - 游戏流行度的长尾分布（log-log 坐标）→ 说明为什么要讨论负采样方式
  - 每个用户游戏数的分布
  - 游戏时长的分布（log 坐标），以及 36% 时长为 0 → 说明为什么要用多级信号
  - 时长为 0 的比例按游戏类型、价格、是否在捆绑包中分组对比 → 引出任务 B
  - 评论中推荐的比例（88.5%）、标签出现频率
- [ ] 任务 B：逻辑回归预测“买了会不会玩”，指标用 AUC 和 BER，和“全部预测会玩”的基线比较
- [ ] 11/29：合并 `workbook.ipynb`；11/30：剪辑视频，导出 HTML，运行检查脚本

### P2 · 评估
- [ ] **11/25 18:00 前：`src/eval.py`**，实现 3.4 节的接口，并用流行度模型跑出第一组数字
  - 全量排序的 Recall@K 和 NDCG@K（排除训练集中已有的游戏）
  - AUC：每个用户的正样本和所有非训练游戏比较；为了速度可以对负样本采样
  - 采样评估：每个正样本配 100 个随机负样本，计算 HR@10 和 NDCG@10，口径与 SASRec 论文一致
  - 覆盖率@K、推荐游戏的平均流行度
  - 在用户层面做 bootstrap 置信区间；评估用户默认抽样 10,000 人
- [ ] M0 基线：随机排序（AUC 应接近 0.5）、按拥有人数排序、按游玩人数排序
- [ ] M1：ItemKNN（Jaccard 相似度）
- [ ] 分析：采样评估和全量排序评估的结果对比（模型排名是否变化）；按用户游戏数四分位、热门/长尾游戏分组的结果
- [ ] 11/28：汇总所有模型的主结果表（`results/summary.csv`，以及一张可以直接放进幻灯片的表）
- [ ] 视频：第 1 节和第 4 节

### P3 · 隐因子模型
- [ ] M2：BPR-MF，均匀负采样（PyTorch，批量训练，在 val 上做 early stopping）
- [ ] M3：负样本按 流行度^α 采样，α 在 {0.25, 0.5, 0.75, 1.0} 中选
- [ ] M4：多级 BPR，按 `level` 构造训练对：
  - 以概率 p 从没拥有的游戏中采样负样本，否则从用户库中 level 更低的游戏里采样
  - 可选：用 `log(1 + playtime)` 给损失加权
  - 消融实验：分别去掉 level 1 和 level 3，看效果变化
- [ ] 超参数搜索：隐因子维度 K ∈ {16, 32, 64}，正则化系数 λ，学习率；画出 K 对 NDCG 影响的敏感性曲线
- [ ] 所有结果都用 `target="owned"` 和 `target="played"` 各跑一遍
- [ ] 视频：第 3 节前半部分（M0–M4 的代码讲解），以及最后的结论

### P4 · 内容与文献
- [ ] 11/25：关联 `steam_games` 和 `item_id`，统计匹配率，建立标签和类型的词表（低频标签过滤掉）
- [ ] M5：内容感知 BPR，物品向量 = γ_i + mean(标签向量)
- [ ] 冷启动实验：在 `build_dataset(cold_item_frac=0.1)` 上比较流行度、BPR、M5，以及“只用内容部分”的 M5
- [ ] 第 5 节相关工作：精读 3 篇 Steam 论文（链接在计划页面），做对比表，把我们的数字和论文的数字放在一起，并解释差异
- [ ] 可选，**仅在 11/28 之前所有必做项都完成时才做**：在 v2 数据上做序列推荐模型 FPMC
- [ ] 视频：第 3 节后半部分和第 5 节

---

## 5. 时间线和检查点

| 日期 | 必须完成 |
|---|---|
| **11/24 周二** | 每个人完成第 1 节的环境配置，在群里回复“环境 OK”；读一遍三篇 Steam 论文的实验部分 |
| **11/25 周三 18:00** | 🔴 P1 合并 `data.py`，P2 合并 `eval.py`（其他人都在等这两样） |
| 11/26 周四（感恩节） | 各自推进；出门的人提前在群里说 |
| 11/27 周五 | 所有必做模型都能跑出 val 上的结果 |
| **11/28 周六** | 🔴 **冻结结果**：test 上的数字写进 `results/`，之后不再修改模型。晚上开 1 小时会，确定视频要讲的故事 |
| 11/29 周日 | 每个人把自己部分的 Markdown 说明交给 P1；做好自己负责的幻灯片 |
| **11/30 周一** | 🔴 每个人录好自己的部分，**20:00 前**上传到组里的 Google Drive |
| **12/1 周二中午** | 🔴 P1 提交。所有人确认 Gradescope 上提交成功 |
| 第 11 周 | 🔴 **每个人自己完成互评**，提交 `responses.txt`（每人单独计 4 分，不做就没有） |

每天晚上 10 点前在群里汇报一次进度，格式如下：
```
[P3] 今天：BPR 跑通，val NDCG@20 = 0.xx
明天：负采样两个版本
卡住：无 / 有（具体描述）
```

---

## 6. 幻灯片和视频

- 使用 P1 发出的统一模板。每页左上角写所属小节，例如 `§3 Modeling`。
- **幻灯片上的每个数字都必须从 `results/*.csv` 或 notebook 的输出中复制。** 和 notebook 对不上的话，评分标准规定该部分直接判 1 分。
- **自己讲，用自己的话讲。** 不要用 AI 配音，不要照着 AI 生成的稿子念，不要用一键生成的幻灯片，否则会被判定为自动生成，同样只有 1 分。可以准备提纲，但讲的时候要自然。
- 录制方式：Zoom 或 QuickTime 录屏，幻灯片和 notebook（浏览器里打开的 HTML）交替展示。导出 mp4 格式（H.264 编码），分辨率 1080p 或 720p 均可。
- 严格控制时长（见下表），超时的部分 P1 会剪掉。

| 部分 | 讲解人 | 时长 |
|---|---|---|
| 开场与目录 | P1 | 0:45 |
| §1 预测任务 | P2 | 2:45 |
| §2 EDA | P1 | 3:30 |
| §3 建模（M0–M4） | P3 | 3:00 |
| §3 建模（M5 与冷启动） | P4 | 2:30 |
| §4 评估 | P2 | 4:30 |
| §5 相关工作 | P4 | 2:30 |
| 结论 | P3 | 0:30 |

---

## 7. 常见问题

**`git push` 被拒绝（rejected）**
远程有你本地没有的提交。先运行 `git pull`，再 `git push`。

**合并时出现冲突（CONFLICT）**
打开冲突文件，找到 `<<<<<<<` 和 `>>>>>>>` 之间的内容，保留正确的版本，删掉这些标记，然后运行 `git add 文件名 && git commit`。如果冲突出在 `.ipynb` 文件，或者你没把握，不要硬改，直接在群里找 leader。

**不小心在 main 上改了代码**
还没提交的话：运行 `git stash`，再 `git checkout -b 你的分支名`，然后 `git stash pop`，改动就转到你的分支上了。
已经提交但没推送的话：在群里问 leader。

**不小心提交了数据文件或大文件**
**不要推送**，马上在群里说。推送之后再删就麻烦多了。

**我的 `split_hash` 和别人的不一样**
先确认 `git pull` 拿到了最新的 `data.py`，再确认 `data/` 里的文件是用 `download.sh` 下载的。还不一样的话，把 Python、numpy 和 pandas 的版本号发到群里。

**BPR 训练太慢**
先用 `ds.train` 抽样 2 万个用户调通代码；把 batch size 调大（4096 或更大）；把 K 设为 16。全量训练放到晚上跑。

**我的模型比流行度基线还差**
在 Steam 数据上这很常见：SASRec 论文中，流行度的 HR@10 是 0.7172，BPR 只有 0.7061。先检查有没有 bug（比如训练集里的游戏有没有被排除、下标有没有对齐），然后在群里说，我们一起决定是继续调参，还是把它作为一个负面结果来解释。
