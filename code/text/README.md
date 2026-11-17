# M2 · 文本单模态（认领人：贺誉程）

用 `text_features.pkl`（1024 维/句）做情绪六分类，对比 SVM / 逻辑回归 / XGBoost。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M2」
- **运行**：从项目根目录执行 `python code/text/text_model.py`。可用 `--threads 4 --xgb-trees 200` 指定 CPU 线程和 XGBoost 树数。
- **模型比较**：按统一划分比较校准后的 RBF-SVM、逻辑回归和 XGBoost；验证分数选模，测试集不读取标签。
- **第一轮上下文优化**：先运行上面的单句基线，再执行 `python code/text/optimize_text.py --threads 4`。它比较仅由同一对话文本构造的邻句特征；若分数提升，更新正式预测。第一轮最佳为“当前句+前句+后句”的逻辑回归（C=0.001），验证集 Weight-F1 **0.6472**；原单句基线 **0.6037**。
- **第二轮优化（当前正式模型）**：再运行 `python code/text/optimize_text_v2.py --threads 4`。最佳为“当前句+邻句均值+对话中心化”的逻辑回归（C=0.001，无概率平滑），验证集 Weight-F1 **0.6747**。这里的对话中心化只使用文本向量，不使用标签；运行时需要完整对话的文本特征。
- **训练对话内交叉验证**：执行 `python code/text/cv_text.py --threads 4 --folds 5`，固定比较第一轮与第二轮模型。当前版在 5 折均更好；合并折外预测的 Weight-F1 为 **0.6550**，上一版 **0.6252**。这项检查不修改正式预测。
- **交付**：
  - `predictions/text_val_probs.csv`（验证集六类概率）
  - `predictions/text_test_pred.csv`（1623 行 test_pred）
  - `experiments/text_记录.md`（实验记录）
  - `experiments/text_优化记录.md`（上下文优化记录）
  - `experiments/text_二轮优化记录.md`（对话中心化与平滑比较）
  - `experiments/text_分组交叉验证.md`（96 个训练对话内的折外比较）
  - `figures/text_confusion_matrix.png`（最佳模型混淆矩阵）
