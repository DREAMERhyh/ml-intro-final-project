# 机器学习导论 · 大作业 —— 多模态会话情感分析

> 中国科学院大学《机器学习导论》课程大作业（5 人小组）
> **赛题**：[CCF BDCI 训练赛「多模态会话情感分析」](https://www.datafountain.cn/competitions/981)（DataFountain 平台，数据来自 IEMOCAP 数据集）
> **任务**：对对话中每一句话做情绪**六分类** `0=happy, 1=sad, 2=neutral, 3=angry, 4=excited, 5=frustrated`
> **评测指标**：Weight-F1（本地用 `eval_weight_f1.py`，与平台一致）

---

## 🚀 新成员快速开始（约 10 分钟）

### 第 1 步：克隆仓库
```bash
git clone https://github.com/DREAMERhyh/ml-intro-final-project.git
cd ml-intro-final-project
```
> 没装 git？装 [Git](https://git-scm.com/) 或 [GitHub Desktop](https://desktop.github.com/)；实在不行找组长要 zip 包。

### 第 2 步：放数据
从**群文件**下载 `data_981.zip`，解压到项目根目录，确保最终结构是：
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

### 第 4 步：领任务开工
看 **[docs/大作业分工任务卡.md](docs/大作业分工任务卡.md)**，认领一个模块，把你的那张任务卡里的「AI 提示词」复制给 AI 助手（Claude / DeepSeek / 豆包都行），按提示词产出代码，放进对应的 `code/` 子文件夹。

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
| M2 文本单模态（SVM/LR/XGBoost） | **待认领** | [`code/text/`](code/text/) | ① |
| M3 音频单模态 | **待认领** | [`code/audio/`](code/audio/) | ② |
| M4 视觉单模态 | **待认领** | [`code/visual/`](code/visual/) | ③ |
| M5 三模态拼接融合（LightGBM） | **待认领** | [`code/concat/`](code/concat/) | ④ |
| 集成 + 消融（收尾阶段） | 全员 | [`code/ensemble/`](code/ensemble/) | ⑥ |

> 认领方式：在群里说一声 + 把上表「负责人」改成自己名字提交（或让组长改）。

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

## 📅 节奏约定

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
- **截止倒计时**：课程结束后一周内提交；17-18 周 PPT 展示（详见 docs/大作业执行计划.md）
