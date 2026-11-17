# M3 · 音频单模态（认领人：吴竞宸）

用 `audio_features.pkl`（1582 维/句）做情绪六分类，对比 SVM / 逻辑回归 / XGBoost。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M3」
- **正式模型**：标准化 + 逻辑回归（`C=0.001`），输入为当前句音频、前后邻句的音频均值、当前句相对于同对话同说话人的音频均值的偏差。验证集准确率 48.62%，Weight-F1 0.4859。
- **生成正式预测**：在项目根目录运行 `.\.venv\Scripts\python.exe code/audio/export_predictions.py`。
- **复现实验**：`audio_model.py` 比较单句模型，`explore_audio.py` 比较上下文和集成方案。
- **交付**：
  - `predictions/audio_val_probs.csv`（验证集六类概率）
  - `predictions/audio_test_pred.csv`（1623 行 test_pred）
  - `experiments/audio_记录.md`、`experiments/audio_扩展实验.md`（实验记录）
  - `figures/audio_confusion_matrix.png`（正式模型混淆矩阵）
