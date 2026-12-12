# -*- coding: utf-8 -*-
"""对照实验：简单拼接 + GBDT（M5 参考基线）vs GCAF 深度融合

用途：报告核心对比"深度融合 vs 简单拼接"；同时给 M5 组员一个可复核的参考实现。
协议与 GCAF 完全一致：同一 split、同一 z-score+clip、同一 Weight-F1。
"""
import os
import sys
import json
from argparse import ArgumentParser
from importlib.metadata import version

import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import build_scalers, MODALITIES, CLIP  # noqa: E402


def flatten(dialogs, raw, scalers):
    """拼接三模态特征（同一协议：z-score + clip）"""
    parts = {m: [] for m in MODALITIES}
    for d in dialogs:
        n = len(raw["ids"][d])
        for m in MODALITIES:
            arr = np.asarray(raw[m][d], dtype=np.float32).reshape(n, -1)
            parts[m].append(scalers[m].transform(arr).clip(-CLIP, CLIP))
    X = np.hstack([np.vstack(parts[m]) for m in MODALITIES])
    y = np.concatenate([np.asarray(raw["label"][d], dtype=np.int64) for d in dialogs])
    return X, y


def add_adjacent_means(x, dialogs, raw):
    """拼接前后话轮的均值，首尾用当前句补齐，不跨对话。"""
    features = []
    start = 0
    for dialog in dialogs:
        end = start + len(raw["ids"][dialog])
        batch = x[start:end]
        previous = np.vstack([batch[:1], batch[:-1]])
        following = np.vstack([batch[1:], batch[-1:]])
        features.append(np.hstack([batch, (previous + following) / 2]))
        start = end
    return np.vstack(features)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--context-control", action="store_true", help="只比较固定 XGBoost 的单句与邻句均值特征")
    args = parser.parse_args()
    raw = load_raw()
    tr_d, va_d = load_split()
    scalers = build_scalers(raw, tr_d)
    X_tr, y_tr = flatten(tr_d, raw, scalers)
    X_va, y_va = flatten(va_d, raw, scalers)
    print("拼接特征:", X_tr.shape, X_va.shape)

    # 组合：XGBoost 多分类（基础调参 + inverse-freq 样本权重）
    w_tr = (len(y_tr) / (6 * np.bincount(y_tr, minlength=6)))[y_tr]
    clf = XGBClassifier(
        objective="multi:softprob", num_class=6,
        n_estimators=600, learning_rate=0.06, max_depth=6,
        subsample=0.8, colsample_bytree=0.6,
        tree_method="hist", device="cuda", random_state=42, n_jobs=4 if args.context_control else -1,
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    prob = clf.predict_proba(X_va)
    f1 = f1_score(y_va, prob.argmax(1), average="weighted")
    print(f"[concat + XGBoost] val Weight-F1 = {f1:.4f}")

    if args.context_control:
        clf.fit(add_adjacent_means(X_tr, tr_d, raw), y_tr, sample_weight=w_tr)
        context_pred = clf.predict(add_adjacent_means(X_va, va_d, raw))
        context_f1 = float(f1_score(y_va, context_pred, average="weighted"))
        target = os.path.join(ROOT, "experiments", "context_tree_comparison.json")
        with open(target, "w", encoding="utf-8") as file:
            json.dump({"concat": float(f1), "concat_with_adjacent_mean": context_f1, "seed": 42,
                       "n_estimators": 600, "xgboost": version("xgboost")}, file, indent=2)
            file.write("\n")
        print(f"[concat + neighbor means + XGBoost] val Weight-F1 = {context_f1:.4f}")
        return

    # 单模态同协议对照（补充数字）
    single = {}
    for m in MODALITIES:
        Xm_tr = np.vstack([np.asarray(raw[m][d], dtype=np.float32).reshape(len(raw["ids"][d]), -1)
                           for d in tr_d])
        Xm_va = np.vstack([np.asarray(raw[m][d], dtype=np.float32).reshape(len(raw["ids"][d]), -1)
                           for d in va_d])
        Xm_tr = scalers[m].transform(Xm_tr).clip(-CLIP, CLIP)
        Xm_va = scalers[m].transform(Xm_va).clip(-CLIP, CLIP)
        wm = (len(y_tr) / (6 * np.bincount(y_tr, minlength=6)))[y_tr]
        clf_m = XGBClassifier(objective="multi:softprob", num_class=6, n_estimators=400,
                              learning_rate=0.06, max_depth=6, subsample=0.8,
                              colsample_bytree=0.6, tree_method="hist", device="cuda",
                              random_state=42, n_jobs=-1)
        clf_m.fit(Xm_tr, y_tr, sample_weight=wm)
        fm = f1_score(y_va, clf_m.predict_proba(Xm_va).argmax(1), average="weighted")
        single[m] = round(float(fm), 4)
        print(f"[single {m:6s} + XGBoost] val Weight-F1 = {fm:.4f}")

    results = {"concat_xgb": round(float(f1), 4), "single": single,
               "gcaf_single": 0.7114, "gcaf_5seed": 0.7243}
    with open(os.path.join(ROOT, "code", "fusion", "results_vs_concat.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\n汇总:", json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
