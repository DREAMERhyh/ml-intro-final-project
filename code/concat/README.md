# M5 · 三模态拼接融合（认领账号：FkerGranger）

把文本(1024) + 音频(1582) + 视觉(342) = **2948 维**拼接后，用 LightGBM / XGBoost 训练。
这是报告里的关键对照组：「简单拼接 vs 深度融合谁更强」。

- **任务卡（含 AI 提示词）**：见 [docs/大作业分工任务卡.md](../../docs/大作业分工任务卡.md) → 「任务卡 M5」
- **代码放这里**：`concat_model.py`
- **交付**：
  - `predictions/concat_val_probs.csv`（验证集六类概率）
  - `predictions/concat_test_pred.csv`（1623 行 test_pred）
  - `experiments/concat_记录.md`（实验记录）
  - 特征重要性图（哪些模态特征最重要，报告里有用！）

## 运行

在项目根目录执行（Windows PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/concat/requirements.txt
.\.venv\Scripts\python.exe code/concat/concat_model.py
```

默认用4个CPU线程，LightGBM和XGBoost各比较两组参数，最多500轮；
可用 `--jobs 4 --rounds 500` 调整。无需安装PyTorch或CUDA。

沿用公共数据工具的测试标签护栏和统一Weight-F1；训练前检查对话划分、
句子ID、各模态维度和数据对齐。仅在训练子集拟合模型，在验证集选择候选。
早停使用多分类logloss。验证概率保留为96个训练对话模型的预测；
测试预测则使用固定最佳参数和轮数、在全部120个训练对话上重训的模型。

结果还包括 `experiments/concat_results.json` 和
`figures/concat_confusion_matrix.png`。JSON记录版本、参数、耗时、分数，
实验记录区分验证成绩与尚未获取的平台成绩。

训练结束后可独立检查交付文件：

```powershell
.\.venv\Scripts\python.exe code/concat/check_outputs.py
```

本机环境的精确版本保存在 `requirements-lock.txt`；同为Python 3.14的
Windows环境可改用该文件安装，以复现本次依赖版本。
