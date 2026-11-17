"""Train and compare sentence-level audio emotion classifiers."""

import argparse
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
import xgboost
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]
from common.data_utils import IDX2LABEL, load_final
from eval_weight_f1 import macro_f1, weight_f1

CLASSES = list(IDX2LABEL)
NAMES = list(IDX2LABEL.values())
SEED = 42


def clip_features(features):
    return features.clip(-5, 5)


def make_xgboost_baseline(max_depth, device, threads):
    return make_pipeline(
        StandardScaler(),
        FunctionTransformer(clip_features),
        XGBClassifier(
            n_estimators=400, learning_rate=0.06, max_depth=max_depth,
            subsample=0.8, colsample_bytree=0.6,
            objective="multi:softprob", num_class=len(CLASSES), tree_method="hist",
            device=device, random_state=SEED, n_jobs=threads,
        ),
    )


def candidates(train, device, threads):
    for max_depth in (6, 4):
        config = (f"n_estimators=400, learning_rate=0.06, max_depth={max_depth}, "
                  "subsample=0.8, colsample_bytree=0.6")
        model = make_xgboost_baseline(max_depth, device, threads)
        weights = compute_sample_weight("balanced", train["y"])
        yield "XGBoost", config + ", balanced", model, {"xgbclassifier__sample_weight": weights}

    for c in (0.001, 0.01, 0.1):
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=2000),
        )
        yield "逻辑回归", f"C={c}", model, {}

    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train["audio"], train["y"], train["dialog"]))
    for c in (1, 4, 16):
        # Put scaling inside the estimator so each calibration fold fits its own scaler.
        estimator = make_pipeline(StandardScaler(), SVC(C=c, gamma="scale"))
        model = CalibratedClassifierCV(estimator, cv=folds, method="sigmoid", ensemble=False)
        yield "RBF-SVM", f"C={c}, gamma=scale", model, {}


def save_results(val, rows, val_probs, device, threads):
    best = max(rows, key=lambda row: row[2])
    val_pred = np.asarray(CLASSES)[val_probs.argmax(axis=1)]
    report = classification_report(
        val["y"], val_pred, labels=CLASSES, target_names=NAMES, digits=4, zero_division=0,
    )
    lines = [
        "# M3 音频单模态实验记录",
        "",
        "使用每句 1582 维的官方音频特征，按 `split.npz` 划分对话。",
        "96 个对话（4582 句）用于训练，24 个对话（1228 句）用于验证。",
        "本轮是单句特征基线比较。正式预测见扩展实验及 `code/audio/export_predictions.py`。",
        "",
        "## 验证结果",
        "",
        "| 模型 | 参数 | Weight-F1 | Macro-F1 | 拟合耗时（秒） |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {name} | {config} | {weighted:.4f} | {macro:.4f} | {elapsed:.1f} |"
        for name, config, weighted, macro, elapsed in rows
    )
    baseline_delta = rows[0][2] - 0.4293
    lines.extend([
        "",
        f"按验证集 Weight-F1 选中 **{best[0]}**（{best[1]}），得分 **{best[2]:.4f}**。",
        f"首行 XGBoost 复用组长音频对照配置，相对历史参考值 0.4293 的差值为 {baseline_delta:+.4f}。",
        "上述分数使用同一验证集报告和选模。",
        "",
        "标准化只用训练数据。XGBoost 额外裁剪到 ±5 并使用逆频率样本权重。",
        "SVM 用训练集中按对话分组的三折预测做 sigmoid 概率校准，每折独立拟合标准化。",
        "",
        "## 最优模型分类报告",
        "",
        "```text",
        report.rstrip(),
        "```",
        "",
        "## 复现",
        "",
        f"Python {platform.python_version()}，NumPy {np.__version__}，"
        f"scikit-learn {sklearn.__version__}，XGBoost {xgboost.__version__}。",
        "",
        "```powershell",
        f".\\.venv\\Scripts\\python.exe code/audio/audio_model.py --device {device} --threads {threads}",
        "```",
        "",
    ])
    (ROOT / "experiments/audio_记录.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="XGBoost training device")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    train, val, _ = load_final()
    rows = []
    best_score = -1
    with threadpool_limits(limits=args.threads):
        for name, config, model, fit_args in candidates(train, args.device, args.threads):
            print(f"开始 {name} ({config})", flush=True)
            start = perf_counter()
            model.fit(train["audio"], train["y"], **fit_args)
            elapsed = perf_counter() - start
            if not np.array_equal(model.classes_, CLASSES):
                raise ValueError(f"预期类别顺序 {CLASSES}，实际 {model.classes_}")
            probs = model.predict_proba(val["audio"])
            pred = np.asarray(CLASSES)[probs.argmax(axis=1)]
            weighted = weight_f1(val["y"], pred)
            rows.append((name, config, weighted, macro_f1(val["y"], pred), elapsed))
            print(f"Weight-F1={weighted:.4f} ({elapsed:.1f}s)", flush=True)
            if weighted > best_score:
                best_score, best_probs = weighted, probs

        save_results(val, rows, best_probs, args.device, args.threads)


if __name__ == "__main__":
    main()
