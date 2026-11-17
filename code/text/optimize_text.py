"""M2 扩展实验：仅使用文本特征构造对话上下文，并和单句基线比较。"""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code" / "text")]

from common.data_utils import IDX2LABEL, load_final
from eval_weight_f1 import macro_f1, weight_f1
from text_model import check_data

CLASSES = np.array(sorted(IDX2LABEL))
NAMES = [IDX2LABEL[int(i)] for i in CLASSES]
SEED = 42


def context_features(data):
    """邻句只从同一对话取文本向量；不读取标签，也不跨对话取邻句。"""
    text = data["text"]
    dialogs = np.asarray(data["dialog"])
    neighbor = np.empty_like(text)
    previous = np.empty_like(text)
    following = np.empty_like(text)
    for dialog in dict.fromkeys(dialogs):
        rows = np.flatnonzero(dialogs == dialog)
        features = text[rows]
        # 边界复用当前句；这保持了固定维度且不会跨到其他对话。
        previous[rows] = np.vstack((features[:1], features[:-1]))
        following[rows] = np.vstack((features[1:], features[-1:]))
        neighbor[rows] = (previous[rows] + following[rows]) / 2
    return {
        "当前句+邻句均值": np.hstack((text, neighbor)),
        "当前句+前句+后句": np.hstack((text, previous, following)),
    }


def candidates(train, threads):
    folds = list(
        StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(
            train["text"], train["y"], train["dialog"]
        )
    )
    for feature in ("当前句+邻句均值", "当前句+前句+后句"):
        for c in (0.001, 0.01, 0.1):
            yield feature, "逻辑回归", f"C={c}", make_pipeline(
                StandardScaler(), LogisticRegression(C=c, max_iter=2000)
            )
    for feature in ("当前句+邻句均值", "当前句+前句+后句"):
        for c in (0.5, 1):
            base = make_pipeline(StandardScaler(), SVC(C=c, gamma="scale"))
            yield feature, "RBF-SVM", f"C={c}", CalibratedClassifierCV(
                base, cv=folds, method="sigmoid", ensemble=False
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("线程数必须为正整数")

    train, val, test = load_final()
    check_data(train, val, test)
    train_x, val_x, test_x = (context_features(part) for part in (train, val, test))
    baseline = pd.read_csv(ROOT / "predictions/text_val_probs.csv")
    if baseline["id"].tolist() != val["ids"]:
        raise ValueError("现有文本基线的验证 ID 顺序与统一划分不一致")
    baseline_score = weight_f1(val["y"], baseline[[f"p{i}" for i in CLASSES]].to_numpy().argmax(axis=1))
    print(f"当前单句基线 Weight-F1={baseline_score:.4f}", flush=True)

    rows = []
    best = None
    with threadpool_limits(limits=args.threads):
        for feature, name, params, model in candidates(train, args.threads):
            print(f"训练 {feature} / {name}（{params}）...", flush=True)
            start = perf_counter()
            model.fit(train_x[feature], train["y"])
            if not np.array_equal(model.classes_, CLASSES):
                raise ValueError("模型类别顺序异常")
            probs = model.predict_proba(val_x[feature])
            pred = CLASSES[probs.argmax(axis=1)]
            score = weight_f1(val["y"], pred)
            macro = macro_f1(val["y"], pred)
            seconds = perf_counter() - start
            rows.append((feature, name, params, score, macro, seconds))
            print(f"  Weight-F1={score:.4f}，Macro-F1={macro:.4f}，耗时 {seconds:.1f}s", flush=True)
            if best is None or score > best[3]:
                best = (feature, name, params, score, macro, model, probs)

        # 用同一训练划分拟合的最佳模型产生测试预测，绝不使用测试标签。
        feature, name, params, score, macro, model, val_probs = best
        if score > baseline_score:
            test_pred = model.predict(test_x[feature])

    lines = [
        "# M2 文本上下文优化实验", "",
        "> 本文记录第一轮优化；若已运行第二轮，当前正式分数见 `experiments/text_二轮优化记录.md`。", "",
        "使用 `split.npz` 的固定训练/验证对话；只从同一对话的文本向量构造邻句特征。",
        "标准化和 SVM 概率校准只用训练对话，测试标签未读取。", "",
        f"原始单句正式模型 Weight-F1：**{baseline_score:.4f}**。", "",
        "| 特征 | 模型 | 参数 | Weight-F1 | Macro-F1 | 耗时/秒 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    lines.extend(f"| {f} | {n} | {p} | {s:.4f} | {m:.4f} | {t:.1f} |" for f, n, p, s, m, t in rows)
    lines += ["", f"最佳上下文配置：**{feature} / {name}（{params}）**，Weight-F1 **{score:.4f}**。", ""]

    if score > baseline_score:
        output = pd.DataFrame(val_probs, columns=[f"p{i}" for i in CLASSES])
        output.insert(0, "id", val["ids"])
        test_output = pd.DataFrame({"test_pred": test_pred.astype(int)})
        if output.shape != (1228, 7) or test_output.shape != (1623, 1):
            raise ValueError("预测输出形状不正确")
        if not np.allclose(val_probs.sum(axis=1), 1, atol=1e-5):
            raise ValueError("预测概率行和不为 1")
        output.to_csv(ROOT / "predictions/text_val_probs.csv", index=False)
        test_output.to_csv(ROOT / "predictions/text_test_pred.csv", index=False)
        best_pred = CLASSES[val_probs.argmax(axis=1)]
        display = ConfusionMatrixDisplay.from_predictions(
            val["y"], best_pred, labels=CLASSES, display_labels=NAMES,
            cmap="Blues", colorbar=False, xticks_rotation=25,
        )
        display.ax_.set_title(f"M2 text context: {'Logistic Regression' if name == '逻辑回归' else name} | Weight-F1 {score:.4f}")
        display.figure_.tight_layout()
        display.figure_.savefig(ROOT / "figures/text_confusion_matrix.png", dpi=180)
        plt.close(display.figure_)
        matrix = confusion_matrix(val["y"], best_pred, labels=CLASSES)
        np.fill_diagonal(matrix, 0)
        i, j = np.unravel_index(matrix.argmax(), matrix.shape)
        lines += [
            f"正式预测已替换为该上下文模型，较单句基线提升 **{score - baseline_score:+.4f}**。",
            f"最大混淆：{NAMES[i]} → {NAMES[j]}，{matrix[i, j]} 句。", "",
        ]
    else:
        lines += ["上下文模型未超过单句基线，正式预测文件保持原样。", ""]
    lines += [
        "同一验证集被反复用于调参和选模，提升可能含选择偏差；没有独立测试分数。",
        "复现命令：`python code/text/optimize_text.py --threads 4`", "",
    ]
    (ROOT / "experiments/text_优化记录.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"最佳上下文 Weight-F1={score:.4f}；正式模型 {'已更新' if score > baseline_score else '未更改'}", flush=True)


if __name__ == "__main__":
    main()
