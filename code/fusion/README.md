# M1 · 多模态深度融合网络（认领人：组长）

PyTorch 实现：三模态编码器（MLP）→ 注意力/门控融合 → 分类头（六分类）。
探索「深度融合 vs 简单拼接（M5）谁更强」，并做模态贡献分析。

统一数据划分、评分和最终集成步骤见[复现说明](../ensemble/README.md)。
- **最终实现**：`gcaf_model.py` 定义网络，`finalize_gcaf.py` 训练五个种子。早期对照见 `fusion_model.py`。
- **交付**：
  - `predictions/fusion_val_probs.csv`（验证集六类概率）
  - `predictions/fusion_test_pred.csv`（1623 行 test_pred）
  - `experiments/fusion_记录.md`（含消融实验：去掉某模态掉多少分）
  - 训练曲线 + 混淆矩阵图
- **环境**：RTX 4070 8GB；数据小（5810 训练句），几分钟内可跑完一轮
