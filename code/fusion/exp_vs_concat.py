# -*- coding: utf-8 -*-
"""对照实验：简单拼接 + GBDT（M5 参考基线）vs GCAF 深度融合

用途：报告核心对比"深度融合 vs 简单拼接"；同时给 M5 组员一个可复核的参考实现。
协议与 GCAF 完全一致：同一 split、同一 z-score+clip、同一 Weight-F1。
"""
import os
import sys
import json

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


def main():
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
        tree_method="hist", device="cuda", random_state=42, n_jobs=-1,
    )
    clf.fit(X_tr, y_tr, sample_weight=w_tr)
    prob = clf.predict_proba(X_va)
    f1 = f1_score(y_va, prob.argmax(1), average="weighted")
    print(f"[concat + XGBoost] val Weight-F1 = {f1:.4f}")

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
