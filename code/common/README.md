# 公共工具

放全组共用的工具代码，例如：

- `data_utils.py`：统一的数据加载函数（读 pkl / split.npz / 展开对话为句子矩阵）
- 统一的评估封装（调用根目录 `eval_weight_f1.py`）
- 统一的预测保存函数（保证 `predictions/` 输出格式一致）

> 谁在任务里写了通用性好、可能被复用的函数，就提取到这里，改成分函数 + 注释，让其他人直接 `from common.data_utils import ...` 用。
