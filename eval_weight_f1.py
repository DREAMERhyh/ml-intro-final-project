# -*- coding: utf-8 -*-
"""统一评分脚本 —— Weight-F1（与平台评测指标一致）
用法：
    from eval_weight_f1 import weight_f1
    score = weight_f1(y_true, y_pred)
其中 y_true / y_pred 为一维标签数组，取值 0-5：
    0=happy, 1=sad, 2=neutral, 3=angry, 4=excited, 5=frustrated
"""
from sklearn.metrics import f1_score


def weight_f1(y_true, y_pred):
    """加权 F1：按各类别样本数占比加权求和（平台指标，越接近 1 越好）"""
    return f1_score(y_true, y_pred, average="weighted")


def macro_f1(y_true, y_pred):
    """宏平均 F1（辅助参考：每类等权，可以看出少数类表现）"""
    return f1_score(y_true, y_pred, average="macro")


if __name__ == "__main__":
    y = [0, 1, 2, 3, 4, 5, 3, 2, 1, 0]
    print("自测（完美预测应为 1.0）：", weight_f1(y, y))
