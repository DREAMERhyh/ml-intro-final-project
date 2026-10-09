# -*- coding: utf-8 -*-
"""M1 主实验：训练 GCAF-Net（全开关）→ 验证集概率 / 测试集预测 / 训练历史

用法：python code/fusion/run_gcaf.py
产出：
  predictions/fusion_val_probs.csv   (id, p0..p5)
  predictions/fusion_test_pred.csv   (test_pred, 1623 行)
  code/fusion/gcaf_seed42.pt         模型权重
  code/fusion/run_gcaf_seed42.json   训练历史与分数
  code/fusion/alpha_val.npy          验证集注意力/门控权重（可视化用）
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import DialogData, build_scalers, train_gcaf, predict  # noqa: E402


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
    print(f"训练对话 {len(train_ds)} / 验证对话 {len(val_ds)} / 测试对话 {len(test_ds)}")

    model, f1, hist = train_gcaf(train_ds, val_ds, y_tr, y_va, seed=42, device=device)

    # ---- 验证集概率 ----
    probs_va, ids_va, alpha_va = predict(model, val_ds, device=device)
    val_df = pd.DataFrame(probs_va, columns=[f"p{i}" for i in range(6)])
    val_df.insert(0, "id", ids_va)
    val_df.to_csv(os.path.join(ROOT, "predictions", "fusion_val_probs.csv"), index=False)

    # ---- 测试集预测 ----
    probs_te, ids_te, alpha_te = predict(model, test_ds, device=device)
    test_df = pd.DataFrame({"test_pred": probs_te.argmax(1)})
    test_df.to_csv(os.path.join(ROOT, "predictions", "fusion_test_pred.csv"), index=False)
    print(f"fusion_test_pred.csv 行数 = {len(test_df)}（应为 1623）")

    # ---- 保存训练物料 ----
    np.save(os.path.join(ROOT, "code", "fusion", "alpha_val.npy"), alpha_va)
    torch.save(model.state_dict(), os.path.join(ROOT, "code", "fusion", "gcaf_seed42.pt"))
    with open(os.path.join(ROOT, "code", "fusion", "run_gcaf_seed42.json"), "w", encoding="utf-8") as f:
        json.dump({"f1": f1, "history": hist}, f, ensure_ascii=False, indent=2)
    print("完成。")


if __name__ == "__main__":
    main()
