# 最终概率投票与复现

最终提交采用 GCAF-Net 五种子平均概率的 80% 与文本上下文逻辑回归概率的 20%，对每句六类概率取最大值对应的类别。

| 评估协议 | GCAF-Net | 加文本投票 |
|---|---:|---:|
| 固定 24 个验证对话 | 0.7243 | **0.7316** |
| 96 个训练对话内三折分组，合并折外 | 0.6583 | **0.6693** |

先在固定验证集探索小幅增加文本权重的效果，进入分组复核后固定文本权重为 0.2。每个外折另留训练侧对话做早停，两个模型共用拟合对话。采用投票的规则是合并折外得分提高且至少两折提高，实测三折均提高。五路等权诊断在固定验证集为 0.7140。

## 校验已交付文件

在项目根目录放置赛题原始数据，安装 `requirements.txt`，运行：

```bash
python code/ensemble/finalize.py --verify
```

它检查统一验证 ID、概率格式、各模块测试概率的最大类别、投票结果和 `predictions/submission.csv` 的校验值。提交为 `test_pred` 单列、1,623 行 0 至 5 的整数，顺序为 `test_ids.csv` 内的对话顺序 × `IDs.pkl` 的句子顺序。收尾程序只访问官方训练对话的标签。

## 复现命令

```bash
# 在训练对话内部重跑三折复核，生成 experiments/ensemble_grouped.json
python code/ensemble/validate_grouped.py

# 从 M1 归档、M2–M5 原方案生成概率并复核历史预测
python code/ensemble/finalize.py

# 验证全部定稿产物，再生成可离线打开的 HTML 演示
python code/ensemble/finalize.py --verify
python code/ensemble/make_demo.py

# 复跑 XGBoost 单句与邻句特征对照，需要 CUDA 版 XGBoost
python code/fusion/exp_vs_concat.py --context-control
```

若从头训练 M1，先运行 `python code/fusion/finalize_gcaf.py` 生成五种子概率归档。M2–M5 的完整模型搜索与参数见各模块 README。收尾时复用它们冻结的最优方案。M5 的验证模型在 96 个对话上拟合，测试模型沿用原方案的 120 对话重训，最终两路投票使用 M1、M2。

收尾运行使用 Python 3.12.12。档案复现使用 NumPy 2.5.5、pandas 2.3.1、SciPy 1.18.1、scikit-learn 1.9.1、LightGBM 4.7.0、Narwhals 2.28.0 和 PyTorch 2.10.0+cu126。分组复核运行使用 scikit-learn 1.7.1、PyTorch 2.10.0+cu126，在 RTX 4070 Laptop GPU 上完成。依赖或 CPU/GPU 差异可能影响浮点边界，最终概率导出逐一对照冻结的组员交付。只验收已有文件时无需模型训练。

## 结果文件

- `predictions/{模块}_test_probs.csv` 为各模块的六类测试概率，带句子 ID。
- `predictions/ensemble_val_probs.csv` 和 `predictions/ensemble_test_probs.csv` 为两路投票概率。`predictions/final_test_probs.csv` 对应最终方案。
- `experiments/final_results.json` 记录统一指标、混淆矩阵、复现差异和提交散列。`experiments/ensemble_grouped.json` 记录各折对话、早停轮次和差值区间。
- `demo/最终结果演示.html` 从验证预测生成，支持离线查看三个真实样例。按空格演示文本权重从 0% 增至 20%，拖动滑块可重算所选句子的六类概率。数字键 1–3 切换样例，R 复位。
