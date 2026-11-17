# M4 视觉单模态实验记录

负责人：沈祺涵；运行时间：2026-11-17T23:02:32+08:00。

## 数据与实验协议

- 仅使用官方 342 维视觉特征；未使用文本、音频、说话人或邻句特征。
- 统一 split.npz：训练 96 对话/4582 句，验证 24 对话/1228 句，测试 31 对话/1623 句。
- train_label.pkl 即使含测试标签，代码也只查询官方训练对话的标签，测试分支不传标签。
- 所有模型均为训练数据拟合 StandardScaler，再 clip[-5,5]；验证与测试只 transform。
- SVM 使用训练对话内部的 StratifiedGroupKFold 三折 sigmoid 概率校准，每折独立拟合预处理，最后在全部 96 个训练对话上拟合分类器。
- 六类概率 argmax 后调用统一 weight_f1() 评分；不使用 SVM 未校准的 predict() 分数选模。
- 固定搜索 18 组（SVM 6、逻辑回归 8、XGBoost 4）；均在同一验证集比较和选模，存在选择偏差，分数不是独立无偏测试成绩。
- 最优模型只使用 96 个训练对话拟合；没有合并训练与验证重新训练。验证概率与测试预测来自同一已拟合模型。
- 随机种子 42；线程 8；XGBoost device=cpu；没有多种子或跨模型集成。

## 类别分布

| 标签 | 类别 | 训练句数 | 验证句数 |
|---|---|---:|---:|
| 0 | happy | 356 | 148 |
| 1 | sad | 557 | 282 |
| 2 | neutral | 1160 | 164 |
| 3 | angry | 734 | 199 |
| 4 | excited | 595 | 147 |
| 5 | frustrated | 1180 | 288 |

## 各模型最优结果

| 模型 | 最优参数 | Weight-F1 | Macro-F1 | Accuracy |
|---|---|---:|---:|---:|
| SVM | `{"C": 1.0, "class_weight": null, "gamma": "scale"}` | 0.2546 | 0.2658 | 0.2956 |
| 逻辑回归 | `{"C": 0.001, "class_weight": "balanced", "max_iter": 3000}` | 0.3504 | 0.3462 | 0.3469 |
| XGBoost | `{"colsample_bytree": 0.6, "learning_rate": 0.06, "max_depth": 3, "n_estimators": 400, "sample_weight": "balanced", "subsample": 0.8}` | 0.3424 | 0.3350 | 0.3396 |

最终选择 **逻辑回归**，验证集 Weight-F1 **0.3504**。相同分数时保留搜索顺序中先出现的配置。

## 全部基础调参结果

| 序号 | 模型 | 参数 | Weight-F1 | Macro-F1 | 拟合秒数 |
|---:|---|---|---:|---:|---:|
| 1 | SVM | `{"C": 0.1, "class_weight": null, "gamma": "scale"}` | 0.2073 | 0.2228 | 5.16 |
| 2 | SVM | `{"C": 0.1, "class_weight": "balanced", "gamma": "scale"}` | 0.1796 | 0.1868 | 5.83 |
| 3 | SVM | `{"C": 1.0, "class_weight": null, "gamma": "scale"}` | 0.2546 | 0.2658 | 4.70 |
| 4 | SVM | `{"C": 1.0, "class_weight": "balanced", "gamma": "scale"}` | 0.2136 | 0.2169 | 4.94 |
| 5 | SVM | `{"C": 10.0, "class_weight": null, "gamma": "scale"}` | 0.2513 | 0.2593 | 6.15 |
| 6 | SVM | `{"C": 10.0, "class_weight": "balanced", "gamma": "scale"}` | 0.2538 | 0.2612 | 6.04 |
| 7 | 逻辑回归 | `{"C": 0.001, "class_weight": null, "max_iter": 3000}` | 0.2788 | 0.2796 | 0.10 |
| 8 | 逻辑回归 | `{"C": 0.001, "class_weight": "balanced", "max_iter": 3000}` | 0.3504 | 0.3462 | 0.08 |
| 9 | 逻辑回归 | `{"C": 0.01, "class_weight": null, "max_iter": 3000}` | 0.3028 | 0.2999 | 0.13 |
| 10 | 逻辑回归 | `{"C": 0.01, "class_weight": "balanced", "max_iter": 3000}` | 0.3305 | 0.3216 | 0.13 |
| 11 | 逻辑回归 | `{"C": 0.1, "class_weight": null, "max_iter": 3000}` | 0.2907 | 0.2845 | 0.28 |
| 12 | 逻辑回归 | `{"C": 0.1, "class_weight": "balanced", "max_iter": 3000}` | 0.3099 | 0.3011 | 0.27 |
| 13 | 逻辑回归 | `{"C": 1.0, "class_weight": null, "max_iter": 3000}` | 0.2964 | 0.2919 | 0.49 |
| 14 | 逻辑回归 | `{"C": 1.0, "class_weight": "balanced", "max_iter": 3000}` | 0.2999 | 0.2923 | 0.40 |
| 15 | XGBoost | `{"colsample_bytree": 0.6, "learning_rate": 0.06, "max_depth": 3, "n_estimators": 400, "sample_weight": "uniform", "subsample": 0.8}` | 0.3099 | 0.3076 | 6.19 |
| 16 | XGBoost | `{"colsample_bytree": 0.6, "learning_rate": 0.06, "max_depth": 3, "n_estimators": 400, "sample_weight": "balanced", "subsample": 0.8}` | 0.3424 | 0.3350 | 6.03 |
| 17 | XGBoost | `{"colsample_bytree": 0.6, "learning_rate": 0.06, "max_depth": 6, "n_estimators": 400, "sample_weight": "uniform", "subsample": 0.8}` | 0.3042 | 0.3019 | 21.48 |
| 18 | XGBoost | `{"colsample_bytree": 0.6, "learning_rate": 0.06, "max_depth": 6, "n_estimators": 400, "sample_weight": "balanced", "subsample": 0.8}` | 0.3180 | 0.3133 | 21.45 |

## 实验发现

- 本轮各模型最优 Weight-F1 排序：逻辑回归 0.3504 > XGBoost 0.3424 > SVM 0.2546。
- 训练类别数量从 356 到 1180 不等，因此同时比较不加权与 balanced 配置；最终仍以 Weight-F1 选择。
- 最优模型验证集错误最多的类别方向：
  - 真实 frustrated → 预测 angry：81 句。
  - 真实 sad → 预测 frustrated：67 句。
  - 真实 angry → 预测 frustrated：57 句。
  - 真实 sad → 预测 neutral：55 句。
  - 真实 happy → 预测 excited：48 句。
- 上述结论只针对本次划分及有限参数搜索；视觉单模态的信息量及具体混淆应结合下表和混淆矩阵理解。

## 最优模型分类报告

```text
              precision    recall  f1-score   support

       happy     0.3960    0.3986    0.3973       148
         sad     0.5591    0.3688    0.4444       282
     neutral     0.1921    0.2073    0.1994       164
       angry     0.2966    0.3920    0.3377       199
     excited     0.3401    0.4558    0.3895       147
  frustrated     0.3281    0.2917    0.3088       288

    accuracy                         0.3469      1228
   macro avg     0.3520    0.3524    0.3462      1228
weighted avg     0.3675    0.3469    0.3504      1228
```

## 实现注意事项

- 数据加载逐对话检查 (句数,342)、有限值、标签长度/取值和 ID 唯一性，防止 reshape 掩盖对齐错误。
- SVM 不使用已弃用的 SVC(probability=True)，显式按对话分组做概率校准；校准不接触验证标签。
- p0..p5 根据 model.classes_ 映射并检查范围与行和；测试顺序保留 test_ids.csv × 对话内句序。
- 本次运行所有候选模型均完成拟合，没有未收敛的逻辑回归配置。

## 交付与复现

- predictions/visual_val_probs.csv：1228 行，id,p0,p1,p2,p3,p4,p5。
- predictions/visual_test_pred.csv：1623 行，单列 test_pred，整数 0..5，无行索引。
- figures/visual_confusion_matrix.png：完整六类的验证集混淆矩阵。
- experiments/visual_results.json：全部参数、分数、环境与最优配置的机器可读记录。

环境：Python 3.12.10；numpy 2.5.5；pandas 3.1.1；scikit-learn 1.9.1；xgboost 3.4.1；matplotlib 3.11.2。

```powershell
.\.venv\Scripts\python.exe code/visual/visual_model.py --device cpu --threads 8 --seed 42
```
