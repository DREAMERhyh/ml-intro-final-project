"""M2 文本单模态：比较 SVM、逻辑回归和 XGBoost 并导出统一预测。"""

import argparse
import platform
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]

from common.data_utils import IDX2LABEL, load_final
from eval_weight_f1 import macro_f1, weight_f1

CLASSES = np.array(sorted(IDX2LABEL))
NAMES = [IDX2LABEL[int(i)] for i in CLASSES]
SEED = 42


def candidate_models(train, threads, xgb_trees):
    """基础调参；SVM 的概率校准按对话分折，只使用训练集。"""
    folds = list(
        StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED).split(
            train["text"], train["y"], train["dialog"]
        )
    )
    for c in (1, 4):
        base = make_pipeline(StandardScaler(), SVC(C=c, gamma="scale"))
        yield "RBF-SVM", f"C={c}, gamma=scale", CalibratedClassifierCV(
            base, cv=folds, method="sigmoid", ensemble=False
        )
    for c in (0.01, 0.1, 1):
        yield "逻辑回归", f"C={c}", make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=2000)
        )
    for depth in (3, 5):
        yield "XGBoost", f"n_estimators={xgb_trees}, max_depth={depth}", XGBClassifier(
            n_estimators=xgb_trees,
            max_depth=depth,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            num_class=len(CLASSES),
            tree_method="hist",
            n_jobs=threads,
            random_state=SEED,
            eval_metric="mlogloss",
        )


def check_data(train, val, test):
    """先检查划分、维度和 ID，避免输出看似合理却行序错误。"""
    for name, part, expected in (("训练", train, 4582), ("验证", val, 1228), ("测试", test, 1623)):
        if part["text"].shape != (expected, 1024) or len(part["ids"]) != expected:
            raise ValueError(f"{name}集维度/ID 数量异常：{part['text'].shape}, {len(part['ids'])}")
        if not np.isfinite(part["text"]).all():
            raise ValueError(f"{name}集含 NaN 或无穷值")
    if "y" in test:
        raise ValueError("测试集不应加载标签")
    if not np.array_equal(np.unique(train["y"]), CLASSES):
        raise ValueError("训练集缺少某些情绪类别")
    if set(train["dialog"]) & set(val["dialog"]):
        raise ValueError("训练对话与验证对话重叠")


def write_report(rows, best, val, best_pred, threads, xgb_trees):
    matrix = confusion_matrix(val["y"], best_pred, labels=CLASSES)
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)
    true_idx, pred_idx = np.unravel_index(errors.argmax(), errors.shape)
    lines = [
        "# M2 文本单模态实验记录", "",
        "> 本文记录单句基线。若已运行后续优化，正式预测与最终分数见 `experiments/text_二轮优化记录.md`。", "",
        "## 数据与协议", "",
        "使用 `text_features.pkl` 的 1024 维句级特征；按 `split.npz` 划分 96 个训练对话（4582 句）、24 个验证对话（1228 句）。",
        "全部模型只在训练集拟合；测试集标签未读取。SVM 概率校准使用训练集内的对话分组折。",
        "以下配置在同一个验证集比较并选择，分数不代表独立测试集成绩。", "",
        "## 模型比较", "",
        "| 模型 | 参数 | Weight-F1 | Macro-F1 | 拟合时间/秒 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {r['name']} | {r['params']} | {r['weighted']:.4f} | {r['macro']:.4f} | {r['seconds']:.1f} |"
        for r in rows
    )
    lines += [
        "", "## 最终选择", "",
        f"选择 **{best['name']}（{best['params']}）**，验证集 Weight-F1 **{best['weighted']:.4f}**。", "",
        "## 分类报告", "", "```text",
        classification_report(
            val["y"], best_pred, labels=CLASSES, target_names=NAMES,
            digits=4, zero_division=0,
        ).rstrip(),
        "```", "",
        "## 发现与局限", "",
        f"- 最大的一项混淆是 {NAMES[true_idx]} 被预测成 {NAMES[pred_idx]}，共 {errors[true_idx, pred_idx]} 句；可结合原始语境分析原因。",
        "- 本模型只使用文本特征，没有使用音频、视觉或对话上下文；与其他模块的分数应在同一划分下比较。",
        "- 多组参数在同一验证集上比较，最终分数可能有选择偏差。", "",
        "## 复现", "",
        f"Python {platform.python_version()}；NumPy {np.__version__}；scikit-learn {sklearn.__version__}；XGBoost {xgboost.__version__}。",
        f"命令：`python code/text/text_model.py --threads {threads} --xgb-trees {xgb_trees}`", "",
    ]
    (ROOT / "experiments").mkdir(exist_ok=True)
    (ROOT / "experiments/text_记录.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4, help="CPU 线程数")
    parser.add_argument("--xgb-trees", type=int, default=200, help="XGBoost 树数")
    args = parser.parse_args()
    if args.threads < 1 or args.xgb_trees < 1:
        parser.error("线程数和树数必须为正整数")

    train, val, test = load_final()
    check_data(train, val, test)
    print(f"数据就绪：训练 {len(train['y'])} 句，验证 {len(val['y'])} 句，测试 {len(test['ids'])} 句", flush=True)

    rows = []
    best = None
    best_model = None
    best_probs = None
    with threadpool_limits(limits=args.threads):
        for name, params, model in candidate_models(train, args.threads, args.xgb_trees):
            print(f"训练 {name}（{params}）...", flush=True)
            start = perf_counter()
            model.fit(train["text"], train["y"])
            seconds = perf_counter() - start
            if not np.array_equal(model.classes_, CLASSES):
                raise ValueError(f"类别顺序异常：{model.classes_}")
            probs = model.predict_proba(val["text"])
            pred = CLASSES[probs.argmax(axis=1)]
            weighted = weight_f1(val["y"], pred)
            macro = macro_f1(val["y"], pred)
            row = dict(name=name, params=params, weighted=weighted, macro=macro, seconds=seconds)
            rows.append(row)
            print(f"  Weight-F1={weighted:.4f}，Macro-F1={macro:.4f}，耗时 {seconds:.1f}s", flush=True)
            if best is None or weighted > best["weighted"]:
                best, best_model, best_probs = row, model, probs

        # 为了与验证分数同口径，测试预测使用在训练划分上拟合的同一个模型。
        test_pred = best_model.predict(test["text"])

    best_pred = CLASSES[best_probs.argmax(axis=1)]
    prob_columns = [f"p{i}" for i in CLASSES]
    val_output = pd.DataFrame(best_probs, columns=prob_columns)
    val_output.insert(0, "id", val["ids"])
    test_output = pd.DataFrame({"test_pred": test_pred.astype(int)})
    if val_output.shape != (1228, 7) or test_output.shape != (1623, 1):
        raise ValueError("导出行数或列数与统一规格不符")
    if not np.allclose(best_probs.sum(axis=1), 1, atol=1e-5):
        raise ValueError("验证集概率行和不为 1")

    (ROOT / "predictions").mkdir(exist_ok=True)
    (ROOT / "figures").mkdir(exist_ok=True)
    val_output.to_csv(ROOT / "predictions/text_val_probs.csv", index=False)
    test_output.to_csv(ROOT / "predictions/text_test_pred.csv", index=False)
    display = ConfusionMatrixDisplay.from_predictions(
        val["y"], best_pred, labels=CLASSES, display_labels=NAMES,
        cmap="Blues", colorbar=False, xticks_rotation=25,
    )
    display.ax_.set_title(f"M2 text: {best['name']} | Weight-F1 {best['weighted']:.4f}")
    display.figure_.tight_layout()
    display.figure_.savefig(ROOT / "figures/text_confusion_matrix.png", dpi=180)
    plt.close(display.figure_)
    write_report(rows, best, val, best_pred, args.threads, args.xgb_trees)
    print(f"最佳：{best['name']}（{best['params']}），Weight-F1={best['weighted']:.4f}")
    print("已生成 predictions/text_*.csv、figures/text_confusion_matrix.png、experiments/text_记录.md")


if __name__ == "__main__":
    main()
