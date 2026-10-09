# -*- coding: utf-8 -*-
"""M1 最终版：GCAF-Net 5-seed 训练 → 概率平均 → 正式交付文件

产出：
  predictions/fusion_val_probs.csv    （5-seed 平均后的验证集概率，格式 id,p0..p5）
  predictions/fusion_test_pred.csv    （5-seed 平均后测试集预测，1623 行）
  code/fusion/fusion_seeds_val_probs.npz  （单 seed 概率，供分析与集成）
  code/fusion/fusion_alpha.npz            （某 seed 的注意力权重，供可视化）
"""
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import DialogData, build_scalers, train_gcaf, predict  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_raw()
    tr_d, va_d = load_split()
    scalers = build_scalers(raw, tr_d)
    train_ds = DialogData(tr_d, raw, scalers, device)
    val_ds = DialogData(va_d, raw, scalers, device)
    test_ds = DialogData(raw["test_ids"], raw, scalers, device, with_label=False)
    y_tr = np.concatenate([raw["label"][d] for d in tr_d])
    y_va = np.concatenate([raw["label"][d] for d in va_d])

    va_probs_list, te_probs_list = [], []
    ids_va, ids_te, alpha_saved = None, None, None
    per_seed = {}
    t0 = time.time()
    for seed in SEEDS:
        model, f1, _ = train_gcaf(train_ds, val_ds, y_tr, y_va, seed=seed, device=device,
                                  tag=f"final-seed{seed}")
        pv, ids_va_, av = predict(model, val_ds, device=device)
        pt, ids_te_, _ = predict(model, test_ds, device=device)
        va_probs_list.append(pv)
        te_probs_list.append(pt)
        ids_va, ids_te = ids_va_, ids_te_
        per_seed[seed] = f1
        if seed == 42:
            alpha_saved = av

    va_avg = np.mean(va_probs_list, axis=0)
    te_avg = np.mean(te_probs_list, axis=0)
    f1_avg = f1_score(y_va, va_avg.argmax(1), average="weighted")
    f1_mean_seeds = float(np.mean(list(per_seed.values())))
    f1_std_seeds = float(np.std(list(per_seed.values())))

    print(f"\n单 seed: {per_seed}")
    print(f"单 seed 均值±std: {f1_mean_seeds:.4f} ± {f1_std_seeds:.4f}")
    print(f"5-seed 概率平均: {f1_avg:.4f}")

    # ---- 正式交付文件 ----
    val_df = pd.DataFrame(va_avg, columns=[f"p{i}" for i in range(6)])
    val_df.insert(0, "id", ids_va)
    val_df.to_csv(os.path.join(ROOT, "predictions", "fusion_val_probs.csv"), index=False)

    test_df = pd.DataFrame({"test_pred": te_avg.argmax(1)})
    test_df.to_csv(os.path.join(ROOT, "predictions", "fusion_test_pred.csv"), index=False)
    assert len(test_df) == 1623, f"test_pred 行数错误: {len(test_df)}"

    # ---- 中间物料 ----
    np.savez(os.path.join(ROOT, "code", "fusion", "fusion_seeds_val_probs.npz"),
             va=np.stack(va_probs_list), te=np.stack(te_probs_list),
             y_va=y_va, ids_va=np.array(ids_va), ids_te=np.array(ids_te))
    np.savez(os.path.join(ROOT, "code", "fusion", "fusion_alpha.npz"),
             alpha=alpha_saved, y_va=y_va)
    cm = confusion_matrix(y_va, va_avg.argmax(1))
    with open(os.path.join(ROOT, "code", "fusion", "final_result.json"), "w", encoding="utf-8") as f:
        json.dump({
            "per_seed": per_seed,
            "seed_mean": f1_mean_seeds, "seed_std": f1_std_seeds,
            "ensembled_val_f1": float(f1_avg),
            "confusion_matrix": cm.tolist(),
            "elapsed_sec": round(time.time() - t0, 1),
        }, f, ensure_ascii=False, indent=2)
    print("最终交付文件已生成。用时 %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
