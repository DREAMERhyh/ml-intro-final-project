# 多模态会话情感分析 · 报告与补充实验

## 阅读和编译

本目录的 main.pdf 为十页报告。main.tex 为可编辑中文源稿，architecture.tex 是第 4 页的 TikZ 架构图。其余五幅矢量图来自 plots.py。已保存图形，单独编译不需要数据集或 Python。在此目录用 XeLaTeX 连续编译两次，主文件名为 main.tex。直接编译生成不含学号的版本。排版使用 Windows 宋体、微软雅黑、Times New Roman 与 Arial。参考文献链接在第 10 页。

## 复核路径

以下命令均从包含 code、experiments、predictions、report 和 split.npz 的项目根目录执行，先按项目说明放置赛题数据。只复算固定验证集已有交付，可运行第一条。其余各条按需使用。

~~~powershell
python -B code/ensemble/finalize.py --verify
python -B report/review/plots.py
python -B report/review/replicate.py
python -B report/review/audit.py
~~~

- 第 1 条对照原先的概率、ID、指标和测试输出，不训练。
- 第 2 条读取原始实验记录、官方训练数据和本目录的 replication.json，重绘图 1、3、4、5、6，覆盖本目录同名图。图 2 随主文件编译。
- 第 3 条重新拟合 35 个网络和 5 个文本分类器，写入本目录的 replication.json 以及本地 data/report_review_cache/。如需保留现有补实验，请在副本上运行。该步骤不会更改原五个模块的模型、预测或实验记录。运行后如需更新图形，重新执行第 2 条。正文以已交付的运行结果为准。
- 第 4 条需要第 3 条生成的缓存。通过累加对话混淆矩阵复算五折结果、重采样区间和视觉对照，同时检查固定验证集的投票分析。不随包提供逐句缓存。

补实验使用 Windows、Python 3.12.12、NumPy 2.1.3、pandas 2.3.1、scikit-learn 1.7.1、PyTorch 2.10.0+cu126、Matplotlib 3.10.3、RTX 4070 Laptop GPU。GPU 计算与软件版本差异可能引起末位及早停差异。原各组依赖版本见各自记录。文本历史五折和原投票三折只按历史记录引用，两者均在原 96 段内进行。

## 数据和公式对应

- 图 1 由官方训练对话按 split.npz 分组。固定每段类别数，随机顺序的基准为同类相邻对期望数之和除以段内相邻对总数。
- 表 2 和图 6 主要来自 experiments/final_results.json。表 2 的视觉 SVM 和 XGBoost 来自 experiments/visual_results.json。单次完整网络的宏 F1 用 code/fusion/fusion_seeds_val_probs.npz 中 va[0] 的最大概率类别与本地验证标签计算。
- 图 3 使用 experiments 下的音频扩展记录、两轮文本优化记录和 context_tree_comparison.json。图 4a、4b 使用 code/fusion/results_gcaf_matrix.json，图 4c 使用本轮配对训练。相对差值从对应来源的可用精度计算。图 4a 是四位小数旧矩阵之差，图 4c 是未舍入的配对分数之差。
- 图 5 左侧来自 experiments/ensemble_grouped.json，右侧来自 replication.json。后者不打乱分组，内层只取一次早停划分。模型、权重和随机种子事先固定。两种内部复核有样本重叠。
- 表 3 为固定验证集的一次真实改判，三个列值分别取自 fusion_val_probs.csv、text_reproduced_val_probs.csv 与 ensemble_val_probs.csv。校验脚本可从本地数据定位实例。所有补充分析均未使用测试真值。

