# 集成（收尾阶段 · 全员配合）

把 M2/M3/M4/M5/M1 五路模型的验证集概率汇总，做**加权投票 / Stacking**，输出最终预测。

- **前置**：`predictions/` 下已收齐 5 个 `{模块}_val_probs.csv`
- **做法**（到时候让 AI 写）：
  1. 读 5 路 val 概率 + 真实标签，网格搜索最优权重（或训练一个 Logistic 元分类器）
  2. 用同一组权重融合 5 路 test 预测 → `predictions/ensemble_test_pred.csv`（最终提交文件）
  3. 写 `experiments/ensemble_记录.md`：各权重、提升幅度、结论
- **主责**：待定（收尾阶段认领）
