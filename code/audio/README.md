# M3 · 音频单模态（认领人：Dandelom）

用 `audio_features.pkl`（1582 维/句）做情绪六分类，对比 SVM / 逻辑回归 / XGBoost。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M3」
- **代码放这里**：`audio_model.py`
- **交付**：
  - `predictions/audio_val_probs.csv`（验证集六类概率）
  - `predictions/audio_test_pred.csv`（1623 行 test_pred）
  - `experiments/audio_记录.md`（实验记录）
  - 混淆矩阵图
