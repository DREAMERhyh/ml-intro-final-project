# M3 音频单模态实验记录

使用每句 1582 维的官方音频特征，按 `split.npz` 划分对话。
96 个对话（4582 句）用于训练，24 个对话（1228 句）用于验证。
本轮是单句特征基线比较。正式预测见扩展实验及 `code/audio/export_predictions.py`。

## 验证结果

| 模型 | 参数 | Weight-F1 | Macro-F1 | 拟合耗时（秒） |
| --- | --- | ---: | ---: | ---: |
| XGBoost | n_estimators=400, learning_rate=0.06, max_depth=6, subsample=0.8, colsample_bytree=0.6, balanced | 0.4293 | 0.3957 | 42.6 |
| XGBoost | n_estimators=400, learning_rate=0.06, max_depth=4, subsample=0.8, colsample_bytree=0.6, balanced | 0.4419 | 0.4089 | 16.7 |
| 逻辑回归 | C=0.001 | 0.4407 | 0.4018 | 1.1 |
| 逻辑回归 | C=0.01 | 0.4257 | 0.3928 | 1.4 |
| 逻辑回归 | C=0.1 | 0.3925 | 0.3687 | 2.5 |
| RBF-SVM | C=1, gamma=scale | 0.4279 | 0.3865 | 44.0 |
| RBF-SVM | C=4, gamma=scale | 0.4339 | 0.4000 | 52.6 |
| RBF-SVM | C=16, gamma=scale | 0.4315 | 0.3978 | 46.7 |

按验证集 Weight-F1 选中 **XGBoost**（n_estimators=400, learning_rate=0.06, max_depth=4, subsample=0.8, colsample_bytree=0.6, balanced），得分 **0.4419**。
首行 XGBoost 复用组长音频对照配置，相对历史参考值 0.4293 的差值为 +0.0000。
上述分数使用同一验证集报告和选模。

标准化只用训练数据。XGBoost 额外裁剪到 ±5 并使用逆频率样本权重。
SVM 用训练集中按对话分组的三折预测做 sigmoid 概率校准，每折独立拟合标准化。

## 最优模型分类报告

```text
              precision    recall  f1-score   support

       happy     0.3676    0.1689    0.2315       148
         sad     0.7037    0.5390    0.6104       282
     neutral     0.3056    0.5366    0.3894       164
       angry     0.5226    0.5226    0.5226       199
     excited     0.2378    0.2313    0.2345       147
  frustrated     0.4459    0.4861    0.4651       288

    accuracy                         0.4422      1228
   macro avg     0.4305    0.4141    0.4089      1228
weighted avg     0.4644    0.4422    0.4419      1228
```

## 复现

Python 3.14.3，NumPy 2.5.5，scikit-learn 1.9.1，XGBoost 3.4.1。

```powershell
.\.venv\Scripts\python.exe code/audio/audio_model.py --device cuda --threads 8
```
