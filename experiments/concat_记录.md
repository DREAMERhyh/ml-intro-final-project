# M5 三模态拼接实验记录

固定 split.npz：96个训练对话/4582句，24个验证对话/1228句；测试31对话/1623句。
文本1024维+音频1582维+视觉342维，共2948维。随机种子42，CPU训练。
早停监控验证集多分类logloss，耐心35轮；用验证集Weight-F1选择4组候选中的最优模型。
这是同一验证集上的初步调参结果，不是独立测试分数。测试标签从未用于训练、调参或选择。

| 模型 | Weight-F1 | 最佳轮数 | 耗时（秒） | 参数 |
|---|---:|---:|---:|---|
| lightgbm | 0.656918 | 97 | 26.24 | {"learning_rate": 0.05, "num_leaves": 15, "max_depth": -1, "min_child_samples": 30, "colsample_bytree": 0.8, "reg_lambda": 5} |
| lightgbm | 0.652582 | 95 | 40.61 | {"learning_rate": 0.05, "num_leaves": 31, "max_depth": -1, "min_child_samples": 20, "colsample_bytree": 0.8, "reg_lambda": 5} |
| xgboost | 0.649091 | 225 | 77.53 | {"learning_rate": 0.05, "max_depth": 3, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5} |
| xgboost | 0.655179 | 144 | 117.58 | {"learning_rate": 0.05, "max_depth": 5, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5} |

最优模型：lightgbm；验证Weight-F1：0.656918。
按模态汇总gain占比：{"text": 0.6036996427071445, "audio": 0.28393165684008115, "visual": 0.11236870045277432}。
重要性受模态维数、相关性和树的分裂偏好影响，不能单凭此图断言某模态必然更重要，后续可做去模态消融。

验证概率由仅训练96个对话的最优模型产生；测试预测由固定最佳参数及轮数、使用全部120个训练对话重训的模型产生。
测试输出严格遵循test_ids.csv对话顺序和IDs.pkl句内顺序，仅含test_pred列。

环境版本、每次实验参数见同目录concat_results.json。
复现：在项目根目录运行 `.venv\Scripts\python.exe code/concat/concat_model.py`。
