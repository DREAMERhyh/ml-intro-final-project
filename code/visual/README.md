# M4 · 视觉单模态（认领人：沈祺涵）

用 `visual_features.pkl`（342 维/句）做情绪六分类，对比 SVM / 逻辑回归 / XGBoost。代码带中文注释，全部结果由真实运行生成。

## 在项目根目录运行

本机项目根目录为 `D:\机器学习导论`，虚拟环境为根目录下的 `.venv`：

```powershell
.\.venv\Scripts\python.exe code/visual/visual_model.py --device cpu --threads 8 --seed 42
```

无需先激活虚拟环境。脚本根据自身位置寻找项目文件，从其他工作目录运行也可以。默认使用 CPU；`--device cuda` 仅切换 XGBoost 的计算设备。

如果需要重建环境，使用 Python 3.12 创建虚拟环境，再安装本模块记录的依赖版本：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code/visual/requirements.txt
```

## 数据与防泄漏约定

- 原始数据放在根目录 `data/`。本模块只读取 `visual_features.pkl`、`train_label.pkl`、`IDs.pkl`、`train_ids.csv` 和 `test_ids.csv`，不依赖其他模态特征。
- 使用公共 `load_split()` 读取仓库原有 `split.npz`：96 个训练对话/4582 句，24 个验证对话/1228 句；测试为 31 个对话/1623 句。
- 逐对话检查视觉矩阵为 `(句数,342)`，并检查有限值、标签、ID 唯一性、划分互斥和官方训练集覆盖关系。
- 标签类序固定为 `0=happy, 1=sad, 2=neutral, 3=angry, 4=excited, 5=frustrated`。
- `train_label.pkl` 含测试标签，但代码只允许对官方训练对话取标签，测试展开分支不传入标签。
- 所有模型使用 `StandardScaler → clip[-5,5] → 分类器`；标准化只拟合训练样本。
- SVM 使用训练对话内三折 `StratifiedGroupKFold` 的 sigmoid 概率校准。每折独立拟合预处理，同一对话不会跨折；随后分类器拟合全部训练对话。
- 最优配置按验证概率 argmax 的统一 `weight_f1()` 选择；同时报告 Macro-F1 和准确率。相同分数保留先出现的配置。
- 同一验证集用于调参与报告，有选择偏差。最终没有合并训练与验证重训，验证和测试输出来自同一已拟合模型。

## 固定基础调参范围

| 模型 | 调参范围 | 配置数 |
|---|---|---:|
| RBF-SVM | `C=0.1,1,10`；`class_weight=None,balanced`；`gamma=scale` | 6 |
| 逻辑回归 | `C=0.001,0.01,0.1,1`；`class_weight=None,balanced`；`max_iter=3000` | 8 |
| XGBoost | `max_depth=3,6`；样本等权/逆频率加权；`n_estimators=400, learning_rate=0.06, subsample=0.8, colsample_bytree=0.6` | 4 |

默认随机种子 42，单进程顺序比较 18 组配置，不做上下文扩展或跨模型集成。逻辑回归不收敛会报错，不静默采用未收敛结果。

## 输出与验收

每次完整运行会更新以下本模块文件，实际参数及分数见实验记录：

| 文件（相对项目根目录） | 内容 |
|---|---|
| `predictions/visual_val_probs.csv` | 1228 行，列为 `id,p0,p1,p2,p3,p4,p5`；句子 ID 来自 `IDs.pkl` |
| `predictions/visual_test_pred.csv` | 1623 行，只有 `test_pred` 一列，整数 0..5 |
| `figures/visual_confusion_matrix.png` | 最优模型的六分类验证集混淆矩阵 |
| `experiments/visual_记录.md` | 三模型最优配置、全部搜索分数、分类报告、混淆分析、复现命令 |
| `experiments/visual_results.json` | 机器可读的参数、分数、环境及最优模型信息 |

CSV 不写行索引。验证按 `split['val']` 的对话顺序 × 对话内句序展开；测试严格按 `test_ids.csv` 的对话顺序 × 对话内句序展开。概率按模型类别映射到 p0..p5，检查范围和行和。

## 边界检查

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s code/visual -p "test_*.py" -v
```

检查测试标签禁止访问、逐句顺序、错误特征形状、非法标签/概率、重复 ID 以及校准折对话互斥。完整训练命令另行验证真实数据与所有交付物。

任务来源：[M4 任务卡](../../docs/大作业分工任务卡.md)、[全组统一约定](../../README.md)。数据和 `.venv` 按仓库约定不提交。
