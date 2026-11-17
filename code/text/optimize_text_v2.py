"""M2 第二轮优化：对话文本中心化与邻句概率平滑。"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code" / "text")]

from common.data_utils import IDX2LABEL, load_final
from eval_weight_f1 import macro_f1, weight_f1
from optimize_text import context_features
from text_model import check_data

CLASSES = np.array(sorted(IDX2LABEL))
NAMES = [IDX2LABEL[int(i)] for i in CLASSES]
ALPHAS = (0.0, 0.2, 0.3)


def dialogue_centered(data):
    """只利用当前对话的文本向量计算全局中心，不读取情绪标签。"""
    text = data["text"]
    dialogs = np.asarray(data["dialog"])
    centered = np.empty_like(text)
    for dialog in dict.fromkeys(dialogs):
        rows = np.flatnonzero(dialogs == dialog)
        centered[rows] = text[rows] - text[rows].mean(axis=0)
    return centered


def feature_sets(data):
    context = context_features(data)
    centered = dialogue_centered(data)
    return {
        "当前句+前句+后句": context["当前句+前句+后句"],
        "当前句+邻句均值+对话中心化": np.hstack((context["当前句+邻句均值"], centered)),
        "当前句+前句+后句+对话中心化": np.hstack((context["当前句+前句+后句"], centered)),
    }


def smooth_probs(probs, dialogs, alpha):
    """只在同一对话内平滑相邻句概率，边界复用当前句。"""
    if alpha == 0:
        return probs
    result = np.empty_like(probs)
    dialogs = np.asarray(dialogs)
    for dialog in dict.fromkeys(dialogs):
        rows = np.flatnonzero(dialogs == dialog)
        p = probs[rows]
        previous = np.vstack((p[:1], p[:-1]))
        following = np.vstack((p[1:], p[-1:]))
        result[rows] = (1 - alpha) * p + alpha * (previous + following) / 2
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("线程数必须为正整数")

    train, val, test = load_final()
    check_data(train, val, test)
    existing = pd.read_csv(ROOT / "predictions/text_val_probs.csv")
    if existing["id"].tolist() != val["ids"]:
        raise ValueError("已有验证集预测的 ID 顺序不一致")
    existing_score = weight_f1(val["y"], existing[[f"p{i}" for i in CLASSES]].to_numpy().argmax(axis=1))
    print(f"现有正式模型 Weight-F1={existing_score:.4f}", flush=True)

    tr_x, va_x, te_x = (feature_sets(part) for part in (train, val, test))
    configs = [("当前句+前句+后句", 0.001)]
    configs += [(name, c) for name in list(tr_x)[1:] for c in (0.0003, 0.001, 0.003)]
    rows = []
    best = None
    with threadpool_limits(limits=args.threads):
        for feature, c in configs:
            print(f"训练 {feature} / C={c}...", flush=True)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
            start = perf_counter()
            model.fit(tr_x[feature], train["y"])
            if not np.array_equal(model.classes_, CLASSES):
                raise ValueError("模型类别顺序异常")
            probs = model.predict_proba(va_x[feature])
            elapsed = perf_counter() - start
            for alpha in ALPHAS:
                adjusted = smooth_probs(probs, val["dialog"], alpha)
                pred = CLASSES[adjusted.argmax(axis=1)]
                score = weight_f1(val["y"], pred)
                macro = macro_f1(val["y"], pred)
                rows.append((feature, c, alpha, score, macro, elapsed))
                print(f"  平滑={alpha:.1f} Weight-F1={score:.4f}", flush=True)
                if best is None or score > best[3]:
                    best = (feature, c, alpha, score, macro, model, adjusted)

        feature, c, alpha, score, macro, model, val_probs = best
        if score > existing_score:
            test_probs = smooth_probs(model.predict_proba(te_x[feature]), test["dialog"], alpha)

    lines = [
        "# M2 第二轮优化：对话中心化与概率平滑", "",
        "只用文本特征；对话中心化和邻句概率仅由同一对话计算，无测试标签。",
        "标准化只在 96 个训练对话上拟合；在固定的 24 个验证对话上比较配置。", "",
        f"本轮开始时正式模型 Weight-F1：**{existing_score:.4f}**。", "",
        "| 特征 | C | 邻句概率权重 | Weight-F1 | Macro-F1 | 训练秒数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(f"| {f} | {c0} | {a:.1f} | {s:.4f} | {m:.4f} | {t:.1f} |" for f, c0, a, s, m, t in rows)
    lines += ["", f"最佳配置：**{feature}，C={c}，邻句概率权重={alpha:.1f}**，Weight-F1 **{score:.4f}**。", ""]

    if score > existing_score:
        output = pd.DataFrame(val_probs, columns=[f"p{i}" for i in CLASSES])
        output.insert(0, "id", val["ids"])
        test_output = pd.DataFrame({"test_pred": CLASSES[test_probs.argmax(axis=1)]})
        if output.shape != (1228, 7) or test_output.shape != (1623, 1):
            raise ValueError("导出预测形状不正确")
        if not np.allclose(val_probs.sum(axis=1), 1, atol=1e-5):
            raise ValueError("验证概率行和不为 1")
        output.to_csv(ROOT / "predictions/text_val_probs.csv", index=False)
        test_output.to_csv(ROOT / "predictions/text_test_pred.csv", index=False)
        pred = CLASSES[val_probs.argmax(axis=1)]
        display = ConfusionMatrixDisplay.from_predictions(
            val["y"], pred, labels=CLASSES, display_labels=NAMES,
            cmap="Blues", colorbar=False, xticks_rotation=25,
        )
        display.ax_.set_title(f"M2 text v2: Logistic Regression | Weight-F1 {score:.4f}")
        display.figure_.tight_layout()
        display.figure_.savefig(ROOT / "figures/text_confusion_matrix.png", dpi=180)
        plt.close(display.figure_)
        lines += [f"正式预测已更新，比本轮开始时提高 **{score - existing_score:+.4f}**。", ""]
    else:
        lines += ["本轮未超过现有模型，正式预测未改动。", ""]
    lines += [
        "这些分数共用同一验证集，反复选模可能高估提升；暂无独立测试分数。",
        "从头复现：依次运行 `text_model.py`、`optimize_text.py`、`optimize_text_v2.py`。", "",
    ]
    (ROOT / "experiments/text_二轮优化记录.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"本轮最佳 Weight-F1={score:.4f}；正式预测 {'已更新' if score > existing_score else '未更改'}", flush=True)


if __name__ == "__main__":
    main()
