# -*- coding: utf-8 -*-
"""M4：视觉单模态六分类，比较 SVM、逻辑回归和 XGBoost。"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import pickle
import platform
import sys
from time import perf_counter
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]
# 绘图缓存也放在项目虚拟环境内；使用非交互后端，终端运行无需弹出窗口。
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
import xgboost
from xgboost import XGBClassifier

from common.data_utils import IDX2LABEL, load_split
from eval_weight_f1 import macro_f1, weight_f1

CLASSES = np.arange(6)
NAMES = [IDX2LABEL[int(label)] for label in CLASSES]
DIMENSION = 342


def flatten_visual_dialogs(dialogs, features, ids, *, labels=None, allowed_labels=()):
    """严格按给定对话顺序、句子顺序展开；只允许对官方训练对话取标签。"""
    dialogs = list(dialogs)
    if not dialogs or len(dialogs) != len(set(dialogs)):
        raise ValueError("对话列表不能为空或含重复项")
    if labels is not None and not set(dialogs).issubset(set(allowed_labels)):
        # 必须先检查，再访问 labels[d]；即使 pkl 含测试标签也不允许使用。
        raise ValueError("禁止读取测试集或未知对话的标签")
    matrices, targets, sentence_ids, groups = [], [], [], []
    for dialog in dialogs:
        if dialog not in features or dialog not in ids:
            raise ValueError(f"缺少对话的视觉特征或句子 ID：{dialog}")
        dialog_ids = [str(item) for item in ids[dialog]]
        matrix = np.asarray(features[dialog], dtype=np.float32)
        if not dialog_ids or matrix.shape != (len(dialog_ids), DIMENSION):
            raise ValueError(f"{dialog} 特征形状或句子数错误：{matrix.shape}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"{dialog} 存在 NaN 或无穷特征")
        if labels is not None:
            if dialog not in labels:
                raise ValueError(f"训练/验证对话缺少标签：{dialog}")
            target = np.asarray(labels[dialog])
            if (target.shape != (len(dialog_ids),)
                    or not np.issubdtype(target.dtype, np.integer)
                    or not np.isin(target, CLASSES).all()):
                raise ValueError(f"{dialog} 标签长度、类型或取值不符合六分类要求")
            targets.append(target.astype(np.int64))
        matrices.append(matrix)
        sentence_ids.extend(dialog_ids)
        groups.extend([dialog] * len(dialog_ids))
    if any(not item for item in sentence_ids) or len(sentence_ids) != len(set(sentence_ids)):
        raise ValueError("句子 ID 不能为空或重复")
    result = {"visual": np.vstack(matrices), "ids": sentence_ids, "dialog": np.asarray(groups)}
    if labels is not None:
        result["y"] = np.concatenate(targets)
    return result


def load_visual_data():
    """只读取视觉及索引文件，沿用公共 split，不依赖其他模态输入。"""
    data_dir = ROOT / "data"

    def read_pickle(name):
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少数据文件：{path}；请先解压群文件 data_981.zip")
        with path.open("rb") as stream:
            return pickle.load(stream)

    def read_dialogs(name):
        frame = pd.read_csv(data_dir / name, dtype=str, keep_default_na=False)
        if "ids" not in frame.columns:
            raise ValueError(f"{name} 缺少 ids 列")
        dialogs = frame["ids"].tolist()
        if any(not d for d in dialogs) or len(dialogs) != len(set(dialogs)):
            raise ValueError(f"{name} 含空白或重复对话")
        return dialogs

    features = read_pickle("visual_features.pkl")
    ids = read_pickle("IDs.pkl")
    labels = read_pickle("train_label.pkl")
    official_train = read_dialogs("train_ids.csv")
    official_test = read_dialogs("test_ids.csv")
    train_dialogs, val_dialogs = load_split()
    if (len(official_train), len(official_test), len(train_dialogs), len(val_dialogs)) != (120, 31, 96, 24):
        raise ValueError("对话数量与项目协议 120/31、96/24 不符")
    if (set(train_dialogs) & set(val_dialogs)
            or set(official_train) & set(official_test)
            or set(train_dialogs) | set(val_dialogs) != set(official_train)):
        raise ValueError("训练、验证、测试划分交叉或不覆盖官方训练对话")
    train = flatten_visual_dialogs(train_dialogs, features, ids, labels=labels, allowed_labels=official_train)
    val = flatten_visual_dialogs(val_dialogs, features, ids, labels=labels, allowed_labels=official_train)
    # 测试分支不传 labels，永远不查询 labels[test_dialog]。
    test = flatten_visual_dialogs(official_test, features, ids)
    for name, group, expected in [("训练", train, 4582), ("验证", val, 1228), ("测试", test, 1623)]:
        if group["visual"].shape != (expected, DIMENSION):
            raise ValueError(f"{name}矩阵不符合项目约定：{group['visual'].shape}")
        print(f"{name}集：{len(set(group['dialog']))} 对话，{group['visual'].shape}", flush=True)
    combined_ids = train["ids"] + val["ids"] + test["ids"]
    if len(combined_ids) != len(set(combined_ids)):
        raise ValueError("不同数据集合之间有重复句子 ID")
    if not np.array_equal(np.unique(train["y"]), CLASSES):
        raise ValueError("训练集未覆盖全部六个类别")
    return train, val, test


def clip_features(features):
    """与报告统一：训练集 z-score 后裁剪至 [-5,5]。"""
    return np.clip(features, -5, 5)


def preprocessing_model(classifier):
    # 将预处理放进 Pipeline，确保 SVM 校准每折只用该折训练样本拟合。
    return make_pipeline(StandardScaler(), FunctionTransformer(clip_features), classifier)


def calibration_folds(train, seed):
    """概率校准仅在 96 个训练对话内部进行，保持整个对话不跨折。"""
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(splitter.split(train["visual"], train["y"], train["dialog"]))
    for fit_idx, calibration_idx in folds:
        if set(train["dialog"][fit_idx]) & set(train["dialog"][calibration_idx]):
            raise ValueError("概率校准折存在对话泄漏")
        for indices in (fit_idx, calibration_idx):
            if not np.array_equal(np.unique(train["y"][indices]), CLASSES):
                raise ValueError("概率校准某折缺少类别，请检查分组划分")
    return folds


def candidates(train, seed, device, threads):
    """预先固定的 18 组基础调参；不根据测试集或中途验证结果扩展搜索。"""
    folds = calibration_folds(train, seed)
    for c in (0.1, 1.0, 10.0):
        for class_weight in (None, "balanced"):
            params = {"C": c, "gamma": "scale", "class_weight": class_weight}
            estimator = preprocessing_model(SVC(**params, cache_size=512, random_state=seed))
            model = CalibratedClassifierCV(estimator, method="sigmoid", cv=folds, ensemble=False, n_jobs=1)
            yield "SVM", params, model, {}
    for c in (0.001, 0.01, 0.1, 1.0):
        for class_weight in (None, "balanced"):
            params = {"C": c, "class_weight": class_weight, "max_iter": 3000}
            model = preprocessing_model(LogisticRegression(**params, random_state=seed))
            yield "逻辑回归", params, model, {}
    for depth in (3, 6):
        for weighting in ("uniform", "balanced"):
            params = {"max_depth": depth, "n_estimators": 400, "learning_rate": 0.06,
                      "subsample": 0.8, "colsample_bytree": 0.6, "sample_weight": weighting}
            model = preprocessing_model(XGBClassifier(
                max_depth=depth, n_estimators=400, learning_rate=0.06,
                subsample=0.8, colsample_bytree=0.6, objective="multi:softprob",
                num_class=6, tree_method="hist", device=device, n_jobs=threads, random_state=seed,
            ))
            fit_args = {}
            if weighting == "balanced":
                fit_args["xgbclassifier__sample_weight"] = compute_sample_weight("balanced", train["y"])
            yield "XGBoost", params, model, fit_args


def ordered_probabilities(probabilities, classes, expected_rows):
    """将模型内部类序映射到 p0..p5，并检查输出是否合法。"""
    classes = np.asarray(classes)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if classes.shape != (6,) or not np.array_equal(np.sort(classes), CLASSES):
        raise ValueError(f"模型类别必须恰好为 0..5，实际：{classes}")
    if probabilities.shape != (expected_rows, 6):
        raise ValueError(f"概率矩阵形状不正确：{probabilities.shape}")
    probabilities = probabilities[:, np.argsort(classes)]
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError("模型概率存在非有限值、越界或行和不为 1")
    return probabilities


def model_probabilities(model, features):
    return ordered_probabilities(model.predict_proba(features), model.classes_, len(features))


def write_record(train, val, rows, best, val_pred, args, matrix):
    """根据真实运行结果生成记录，不预填成绩或结论。"""
    per_model = [max((row for row in rows if row["model"] == name), key=lambda r: r["weight_f1"])
                 for name in ("SVM", "逻辑回归", "XGBoost")]
    versions = {"Python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__, "matplotlib": matplotlib.__version__}
    params_text = lambda params: json.dumps(params, ensure_ascii=False, sort_keys=True)
    lines = [
        "# M4 视觉单模态实验记录", "",
        f"负责人：沈祺涵；运行时间：{datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')}。", "",
        "## 数据与实验协议", "",
        "- 仅使用官方 342 维视觉特征；未使用文本、音频、说话人或邻句特征。",
        "- 统一 split.npz：训练 96 对话/4582 句，验证 24 对话/1228 句，测试 31 对话/1623 句。",
        "- train_label.pkl 即使含测试标签，代码也只查询官方训练对话的标签，测试分支不传标签。",
        "- 所有模型均为训练数据拟合 StandardScaler，再 clip[-5,5]；验证与测试只 transform。",
        "- SVM 使用训练对话内部的 StratifiedGroupKFold 三折 sigmoid 概率校准，每折独立拟合预处理，最后在全部 96 个训练对话上拟合分类器。",
        "- 六类概率 argmax 后调用统一 weight_f1() 评分；不使用 SVM 未校准的 predict() 分数选模。",
        "- 固定搜索 18 组（SVM 6、逻辑回归 8、XGBoost 4）；均在同一验证集比较和选模，存在选择偏差，分数不是独立无偏测试成绩。",
        "- 最优模型只使用 96 个训练对话拟合；没有合并训练与验证重新训练。验证概率与测试预测来自同一已拟合模型。",
        f"- 随机种子 {args.seed}；线程 {args.threads}；XGBoost device={args.device}；没有多种子或跨模型集成。", "",
        "## 类别分布", "", "| 标签 | 类别 | 训练句数 | 验证句数 |", "|---|---|---:|---:|",
    ]
    train_counts = np.bincount(train["y"], minlength=6)
    val_counts = np.bincount(val["y"], minlength=6)
    lines.extend(f"| {label} | {NAMES[label]} | {train_counts[label]} | {val_counts[label]} |" for label in range(6))
    lines += ["", "## 各模型最优结果", "", "| 模型 | 最优参数 | Weight-F1 | Macro-F1 | Accuracy |", "|---|---|---:|---:|---:|"]
    lines.extend(f"| {r['model']} | `{params_text(r['params'])}` | {r['weight_f1']:.4f} | {r['macro_f1']:.4f} | {r['accuracy']:.4f} |" for r in per_model)
    lines += ["", f"最终选择 **{best['model']}**，验证集 Weight-F1 **{best['weight_f1']:.4f}**。相同分数时保留搜索顺序中先出现的配置。", "",
              "## 全部基础调参结果", "", "| 序号 | 模型 | 参数 | Weight-F1 | Macro-F1 | 拟合秒数 |", "|---:|---|---|---:|---:|---:|"]
    lines.extend(f"| {i} | {r['model']} | `{params_text(r['params'])}` | {r['weight_f1']:.4f} | {r['macro_f1']:.4f} | {r['fit_seconds']:.2f} |" for i, r in enumerate(rows, 1))
    ranked = sorted(per_model, key=lambda r: r["weight_f1"], reverse=True)
    confusion_pairs = sorted(((int(matrix[i, j]), i, j) for i in range(6) for j in range(6) if i != j), reverse=True)
    lines += ["", "## 实验发现", "",
              "- 本轮各模型最优 Weight-F1 排序：" + " > ".join(f"{r['model']} {r['weight_f1']:.4f}" for r in ranked) + "。",
              f"- 训练类别数量从 {int(train_counts.min())} 到 {int(train_counts.max())} 不等，因此同时比较不加权与 balanced 配置；最终仍以 Weight-F1 选择。",
              "- 最优模型验证集错误最多的类别方向："]
    lines.extend(f"  - 真实 {NAMES[i]} → 预测 {NAMES[j]}：{count} 句。" for count, i, j in confusion_pairs[:5] if count)
    lines += ["- 上述结论只针对本次划分及有限参数搜索；视觉单模态的信息量及具体混淆应结合下表和混淆矩阵理解。", "",
              "## 最优模型分类报告", "", "```text",
              classification_report(val["y"], val_pred, labels=CLASSES, target_names=NAMES, digits=4, zero_division=0).rstrip(), "```", "",
              "## 实现注意事项", "",
              "- 数据加载逐对话检查 (句数,342)、有限值、标签长度/取值和 ID 唯一性，防止 reshape 掩盖对齐错误。",
              "- SVM 不使用已弃用的 SVC(probability=True)，显式按对话分组做概率校准；校准不接触验证标签。",
              "- p0..p5 根据 model.classes_ 映射并检查范围与行和；测试顺序保留 test_ids.csv × 对话内句序。",
              "- 本次运行所有候选模型均完成拟合，没有未收敛的逻辑回归配置。", "",
              "## 交付与复现", "",
              "- predictions/visual_val_probs.csv：1228 行，id,p0,p1,p2,p3,p4,p5。",
              "- predictions/visual_test_pred.csv：1623 行，单列 test_pred，整数 0..5，无行索引。",
              "- figures/visual_confusion_matrix.png：完整六类的验证集混淆矩阵。",
              "- experiments/visual_results.json：全部参数、分数、环境与最优配置的机器可读记录。", "",
              "环境：" + "；".join(f"{name} {version}" for name, version in versions.items()) + "。", "",
              "```powershell",
              f".\\.venv\\Scripts\\python.exe code/visual/visual_model.py --device {args.device} --threads {args.threads} --seed {args.seed}", "```", ""]
    (ROOT / "experiments" / "visual_记录.md").write_text("\n".join(lines), encoding="utf-8")
    result = {"seed": args.seed, "threads": args.threads, "device": args.device, "versions": versions,
              "selection": "same validation set; maximum weighted F1 of probability argmax; no refit on validation",
              "train_shape": list(train["visual"].shape), "val_shape": list(val["visual"].shape),
              "best": best, "per_model_best": per_model, "all_candidates": rows}
    (ROOT / "experiments" / "visual_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="XGBoost 计算设备，默认 CPU")
    parser.add_argument("--threads", type=int, default=8, help="计算线程数，默认 8")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子，默认 42")
    args = parser.parse_args()
    if args.threads < 1 or args.seed < 0:
        parser.error("threads 必须为正整数，seed 必须非负")
    train, val, test = load_visual_data()
    rows, best_model, best_row, best_probs = [], None, None, None
    with threadpool_limits(limits=args.threads):
        for number, (name, params, model, fit_args) in enumerate(candidates(train, args.seed, args.device, args.threads), 1):
            print(f"[{number}/18] 开始 {name} {json.dumps(params, ensure_ascii=False)}", flush=True)
            start = perf_counter()
            # 将不收敛视为错误，避免把未完成优化的配置当成正式成绩。
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(train["visual"], train["y"], **fit_args)
            elapsed = perf_counter() - start
            probs = model_probabilities(model, val["visual"])
            pred = CLASSES[probs.argmax(axis=1)]
            row = {"model": name, "params": params, "weight_f1": float(weight_f1(val["y"], pred)),
                   "macro_f1": float(macro_f1(val["y"], pred)), "accuracy": float(accuracy_score(val["y"], pred)),
                   "fit_seconds": round(elapsed, 4)}
            rows.append(row)
            print(f"  验证 Weight-F1={row['weight_f1']:.4f}，Macro-F1={row['macro_f1']:.4f}，拟合 {elapsed:.2f}s", flush=True)
            if best_row is None or row["weight_f1"] > best_row["weight_f1"]:
                best_model, best_row, best_probs = model, row, probs
        test_probs = model_probabilities(best_model, test["visual"])
    val_pred = CLASSES[best_probs.argmax(axis=1)]
    test_pred = CLASSES[test_probs.argmax(axis=1)]
    for folder in ("predictions", "figures", "experiments"):
        (ROOT / folder).mkdir(exist_ok=True)
    output = pd.DataFrame(best_probs, columns=[f"p{i}" for i in CLASSES])
    output.insert(0, "id", val["ids"])
    output.to_csv(ROOT / "predictions" / "visual_val_probs.csv", index=False)
    pd.DataFrame({"test_pred": test_pred}).to_csv(ROOT / "predictions" / "visual_test_pred.csv", index=False)
    matrix = confusion_matrix(val["y"], val_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(8.4, 7.0))
    display = ConfusionMatrixDisplay(matrix, display_labels=NAMES)
    display.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=35, values_format="d")
    ax.set_title(f"M4 Visual | { {'SVM': 'SVM', '逻辑回归': 'Logistic regression', 'XGBoost': 'XGBoost'}[best_row['model']]} | Weighted F1 {best_row['weight_f1']:.4f}")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "visual_confusion_matrix.png", dpi=180)
    plt.close(fig)
    write_record(train, val, rows, best_row, val_pred, args, matrix)
    print(f"完成：最优 {best_row['model']}，Weight-F1={best_row['weight_f1']:.4f}；全部 M4 交付已生成。", flush=True)


if __name__ == "__main__":
    main()
