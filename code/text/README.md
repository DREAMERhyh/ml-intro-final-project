# M2 · 文本单模态（认领人：待认领）

用 `text_features.pkl`（1024 维/句）做情绪六分类，对比 SVM / 逻辑回归 / XGBoost。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M2」
- **代码放这里**：`text_model.py`
- **交付**：
  - `predictions/text_val_probs.csv`（验证集六类概率）
  - `predictions/text_test_pred.csv`（1623 行 test_pred）
  - `experiments/text_记录.md`（实验记录）
  - 混淆矩阵图放 `report/figures/`（或本目录下 figures/）
