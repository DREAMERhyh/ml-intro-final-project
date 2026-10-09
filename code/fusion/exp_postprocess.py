# -*- coding: utf-8 -*-
"""推理后处理实验（不重训模型，用已保存的 5-seed 概率）

1. 先验校正（logit adjustment，τ 扫描）——针对 val 分布偏移（见记忆：val 偏难）
2. 对话内概率平滑（窗口/插值系数扫描）——利用对话情绪连续性
3. test 端先验估计（预测分布 + BBSE 视角）与稳健性建议

红线：全程只用 val 标签调参（标准做法，报告注明）；不触碰 test 标签。
"""
import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FUS = os.path.join(ROOT, "code", "fusion")

d = np.load(os.path.join(FUS, "fusion_seeds_val_probs.npz"), allow_pickle=True)
va = d["va"].mean(0)          # (1228, 6) 5-seed 平均
te = d["te"].mean(0)          # (1623, 6)
y_va = d["y_va"]
ids_va = d["ids_va"]

# 训练先验 与 句子->对话映射
raw_label = pickle.load(open(os.path.join(ROOT, "data", "train_label.pkl"), "rb"))
split = np.load(os.path.join(ROOT, "split.npz"), allow_pickle=True)
y_tr = np.concatenate([np.asarray(raw_label[d], dtype=np.int64) for d in split["train"]])
prior_train = np.bincount(y_tr, minlength=6) / len(y_tr)

ids_pkl = pickle.load(open(os.path.join(ROOT, "data", "IDs.pkl"), "rb"))
sid2dlg = {s: dlg for dlg, sids in ids_pkl.items() for s in sids}


def adj_prior(p, prior, tau):
    lg = np.log(p + 1e-12) - tau * np.log(prior + 1e-12)
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


def smooth_ids(p, ids, win, alpha):
    groups = {}
    for i, s in enumerate(ids):
        groups.setdefault(sid2dlg.get(s, s), []).append(i)
    out = p.copy()
    for idxs in groups.values():
        sub = p[idxs]
        sm = np.stack([sub[max(0, i - win):i + win + 1].mean(0) for i in range(len(idxs))])
        out[idxs] = (1 - alpha) * sub + alpha * sm
    return out


baseline = f1_score(y_va, va.argmax(1), average="weighted")
print(f"baseline val Weight-F1 = {baseline:.4f}\n")

results = {"baseline": round(float(baseline), 4)}

print("== 1) 先验校正（logit adjustment，train 先验）==")
for tau in [0.25, 0.5, 0.75, 1.0]:
    f = f1_score(y_va, adj_prior(va, prior_train, tau).argmax(1), average="weighted")
    results[f"prior_tau{tau}"] = round(float(f), 4)
    print(f"  τ={tau:.2f}: {f:.4f}")

print("\n== 2) 对话内平滑 ==")
for win in [1, 2, 3]:
    for alpha in [0.3, 0.5, 0.7]:
        f = f1_score(y_va, smooth_ids(va, ids_va, win, alpha).argmax(1), average="weighted")
        results[f"smooth_w{win}_a{alpha}"] = round(float(f), 4)
        print(f"  win={win}, α={alpha}: {f:.4f}")

print("\n== 3) 组合（最佳先验 τ + 最佳平滑）==")
best_prior = max([0.25, 0.5, 0.75, 1.0], key=lambda t: results[f"prior_tau{t}"])
best_smooth = max([(w, a) for w in [1, 2, 3] for a in [0.3, 0.5, 0.7]],
                  key=lambda wa: results[f"smooth_w{wa[0]}_a{wa[1]}"])
p_comb = smooth_ids(adj_prior(va, prior_train, best_prior), ids_va, *best_smooth)
f_comb = f1_score(y_va, p_comb.argmax(1), average="weighted")
results["combo_best"] = round(float(f_comb), 4)
results["combo_config"] = {"prior_tau": best_prior, "smooth": list(best_smooth)}
print(f"  τ={best_prior} + win={best_smooth[0]},α={best_smooth[1]} → {f_comb:.4f}")

print("\n== 4) 分布分析 ==")
print("  train 先验 :", np.round(prior_train, 3))
print("  val  预测分布:", np.round(va.mean(0), 3))
print("  test 预测分布:", np.round(te.mean(0), 3))
print("  val 真值分布:", np.round(np.bincount(y_va, minlength=6) / len(y_va), 3))

# 稳健候选：仅做温和平滑（win=1, α=0.5）的 test 预测（对 val 验证过且超参少）
p_te_smooth = smooth_ids(te, d["ids_te"], 1, 0.5)
np.save(os.path.join(FUS, "postprocess_te_smooth.npy"), p_te_smooth)
pd.DataFrame({"test_pred": p_te_smooth.argmax(1)}).to_csv(
    os.path.join(ROOT, "predictions", "fusion_test_pred_smoothed.csv"), index=False)

# val 与 test 上平滑的验证数字（供决定是否采用）
f_val_smooth = f1_score(y_va, smooth_ids(va, ids_va, 1, 0.5).argmax(1), average="weighted")
results["smooth_w1_a0.5_only"] = round(float(f_val_smooth), 4)
print(f"\n  [候选方案] 仅温和平滑 win=1,α=0.5：val {f_val_smooth:.4f}（baseline {baseline:.4f}）")
print("  test 平滑预测已存 predictions/fusion_test_pred_smoothed.csv（候选，未覆盖正式版）")

with open(os.path.join(FUS, "results_postprocess.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\n结果已存 code/fusion/results_postprocess.json")
