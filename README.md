# 机器学习导论 · 大作业 —— 多模态会话情感分析

> 中国科学院大学《机器学习导论》课程大作业（5 人小组）
> **赛题**：[CCF BDCI 训练赛「多模态会话情感分析」](https://www.datafountain.cn/competitions/981)（DataFountain 平台，数据来自 IEMOCAP 数据集）
> **任务**：对对话中每一句话做情绪**六分类** `0=happy, 1=sad, 2=neutral, 3=angry, 4=excited, 5=frustrated`
> **评测指标**：Weight-F1（本地用 `eval_weight_f1.py`，与平台一致）

## 学习与答辩

**[从选题到答辩，完整学习手册](docs/STUDY.md)**　含选题和五人分工、各模型原理、张量维度与手算、实验复盘、逐页讲稿、答问演练及源码索引。

在 ChatGPT 中可直接说「请读取 DREAMERhyh/ml-intro-final-project 仓库 main 分支的 docs/STUDY.md，按开头的助教指引，从第一节开始带我学习，每次只讲一节。」

## 最终结果与汇报材料

最终方案为 **GCAF-Net 五种子概率平均 80% + 文本上下文逻辑回归 20%**。在固定的 24 个验证对话上 Weight-F1 为 **0.7316**。在 96 个训练对话内部按对话分三折复核，合并折外得分由 **0.6583** 提高到 **0.6693**，三折均提高。固定该配方，在全部 120 段训练对话上补做分组五折，合并折外结果由 **0.6825** 提高到 **0.6906**，增量 **+0.0082**。两次内部复核共享样本，固定验证集参与过选模。赛题格式的 1,623 行预测在 [`predictions/submission.csv`](predictions/submission.csv)。

- [课程报告 PDF](report/大作业报告.pdf)、[LaTeX 源稿](report/review/main.tex)、[补实验与图表复现](report/review/README.md)、[展示 PPT](report/课堂展示.pptx)和[六分钟逐页讲稿](report/逐页汇报讲稿.md)
- [离线验证样例演示](demo/最终结果演示.html)、[定稿分数与核验记录](experiments/final_results.json)和[分组复核明细](experiments/ensemble_grouped.json)
- [最终方案复现说明](code/ensemble/README.md)及[课程提交说明](docs/进度交接.md)

---

## 🚀 新成员快速开始（约 10 分钟）

### 第 1 步：克隆仓库
```bash
git clone https://github.com/DREAMERhyh/ml-intro-final-project.git
cd ml-intro-final-project
```
> 没装 git？装 [Git](https://git-scm.com/) 或 [GitHub Desktop](https://desktop.github.com/)；实在不行找组长要 zip 包。

### 第 2 步：放数据
打开 [DataFountain 赛题 981](https://www.datafountain.cn/competitions/981)，登录后在「数据」页获取赛题数据。组员也可使用已有群文件 `data_981.zip`。将八个原始文件解压到项目根目录的 `data/`，目录结构如下。
```
ml-intro-final-project/
└── data/
    ├── train_ids.csv / test_ids.csv
    ├── text_features.pkl / audio_features.pkl / visual_features.pkl
    ├── IDs.pkl / train_label.pkl / Speakers.pkl
```

### 第 3 步：装环境
```bash
pip install -r requirements.txt
```

### 第 4 步：校验现有结果

在项目根目录运行 `python code/ensemble/finalize.py --verify`，检查验证 ID、六类概率、预测行数、投票配方和提交文件校验值。若需重跑模型或重新导出，见[复现说明](code/ensemble/README.md)。

---

## 📊 数据与统一约定（全组必读）

### 数据概况（已探明）
| 项 | 值 |
|----|----|
| 数据总量 | 151 个对话、7433 句 |
| 训练集 | 120 个对话、5810 句（`train_ids.csv`） |
| 测试集 | 31 个对话、1623 句（`test_ids.csv`） |
| 文本特征 | 1024 维/句（`text_features.pkl`） |
| 音频特征 | 1582 维/句（`audio_features.pkl`） |
| 视觉特征 | 342 维/句（`visual_features.pkl`） |
| 标签 | int 0-5（句子级，`train_label.pkl`） |

所有 pkl 都是 `dict{dialog名: 列表}`，例如 `text_features['dialog_1']` 是 `dialog_1` 里每句话的 1024 维向量列表（与 `IDs.pkl`、`train_label.pkl` 同索引一一对应）。

> 🚨 **数据红线**：`train_label.pkl` 包含全部 151 个对话的标签（**含 31 个测试集的对话**）。**测试集标签禁止用于训练 / 调参 / 模型选择**（平台以提交分为准）；代码层已加护栏，请勿绕过。

### ⚠️ 统一约定（三件套，所有人都遵守，方便最后集成）
1. **划分**：一律用 `split.npz`（**按对话划分**：96 训练对话 / 24 验证对话，防止同对话句子泄漏）。
   用法：`d = np.load('split.npz', allow_pickle=True); d['train']; d['val']`
2. **指标**：一律用 `eval_weight_f1.py` 的 `weight_f1()` 报告验证集分数。
3. **输出**：预测统一放 `predictions/`：
   - `{模块}_val_probs.csv`：`id, p0, p1, p2, p3, p4, p5`（验证集六类概率）
   - `{模块}_test_pred.csv`：一列 `test_pred`（0-5 整数，**1623 行**，按 test_ids.csv 对话顺序 × 对话内句子顺序）

---

## 🧩 五人分工（认领表）

| 模块 | 负责人 | 目录 | 方法数 |
|------|--------|------|--------|
| M1 多模态融合网络（PyTorch） | 组长 | [`code/fusion/`](code/fusion/) | ⑤ |
| M2 文本单模态（SVM/LR/XGBoost） | 贺誉程 | [`code/text/`](code/text/) | ① |
| M3 音频单模态 | 吴竞宸 | [`code/audio/`](code/audio/) | ② |
| M4 视觉单模态 | 沈祺涵 | [`code/visual/`](code/visual/) | ③ |
| M5 三模态拼接融合（LightGBM） | 王衍智 | [`code/concat/`](code/concat/) | ④ |
| 概率投票与统一验收 | 组长收尾，复用各模块交付 | [`code/ensemble/`](code/ensemble/) | ⑥ |

---

## 📁 目录结构

```
├── data/               # 数据（不进仓库，从群文件获取）
├── split.npz           # 统一训练/验证划分（96/24 对话）
├── eval_weight_f1.py   # 统一评分脚本
├── requirements.txt    # Python 依赖
├── docs/               # 项目文档
│   ├── 大作业执行计划.md
│   └── 大作业分工任务卡.md   ← 认领后看这里
├── 赛题调研/            # 前期调研（38 个候选赛题对比、本赛题分析）
├── code/               # 代码（按模块分目录，见各自 README）
├── predictions/        # 各模块预测输出（统一格式）
├── experiments/        # 实验记录（每人一份：{模块}_记录.md）
└── report/             # 报告 + PPT（后期）
```

## 📅 协作与提交

- **每周**：群里报一次进度（模块 + 验证集 Weight-F1 + 本周做了什么）
- **报错**：把完整报错贴群，或直接发给 AI 让它修复（别自己硬改代码）
- **分支策略**：全员统一在 `main` 分支工作（各写各的目录，不会互相打扰，不需要单独开分支）。每次开工前先拉取，做完立刻推：
  ```bash
  git pull                                        # 开工前先拉
  git add code/你的模块 predictions experiments   # 只加自己的东西
  git commit -m "text: svm 基线 0.55"
  git push
  ```
  如果 push 被拒（说 non-fast-forward），再 `git pull` 一次然后重新 push 即可；若报冲突看不懂，把完整报错贴群里。
- **课程提交**：按老师群通知，12 月 22 日当日第 6 个展示，每组 6 分钟汇报和 3 分钟提问。代码及 PDF 报告于 **12 月 31 日**前提交，材料注明 AI 工具及使用范围。
