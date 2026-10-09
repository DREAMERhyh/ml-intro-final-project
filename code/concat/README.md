# M5 · 三模态拼接融合（认领人：待认领）

把文本(1024) + 音频(1582) + 视觉(342) = **2948 维**拼接后，用 LightGBM / XGBoost 训练。
这是报告里的关键对照组：「简单拼接 vs 深度融合谁更强」。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M5」
- **代码放这里**：`concat_model.py`
- **交付**：
  - `predictions/concat_val_probs.csv`（验证集六类概率）
  - `predictions/concat_test_pred.csv`（1623 行 test_pred）
  - `experiments/concat_记录.md`（实验记录）
  - 特征重要性图（哪些模态特征最重要，报告里有用！）
