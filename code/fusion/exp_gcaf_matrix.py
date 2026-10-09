# -*- coding: utf-8 -*-
"""GCAF-Net 实验矩阵（报告核心素材）

1. 组件消融 ：no_attn / no_gate / no_context / no_aux
2. 模态消融 ：单模态×3 / 双模态×3（[MISS] 嵌入替换，训练推理一致）
3. 类权重对照：cw_none / cw_full（默认 sqrt）
4. 多 seed   ：42-46

结果存 code/fusion/results_gcaf_matrix.json
"""
import os
import sys
import json
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import DialogData, build_scalers, train_gcaf  # noqa: E402

EXPS = [
    ("full",            {}, {}),
    ("no_attn",         {"use_attn": False}, {}),
    ("no_gate",         {"use_gate": False}, {}),
    ("no_context",      {"use_context": False}, {}),
    ("no_aux",          {"use_aux": False}, {}),
    ("mod_text_only",   {"use_modalities": ("text",)}, {}),
    ("mod_audio_only",  {"use_modalities": ("audio",)}, {}),
    ("mod_visual_only", {"use_modalities": ("visual",)}, {}),
    ("mod_t+a",         {"use_modalities": ("text", "audio")}, {}),
    ("mod_t+v",         {"use_modalities": ("text", "visual")}, {}),
    ("mod_a+v",         {"use_modalities": ("audio", "visual")}, {}),
    ("cw_none",         {}, {"cw_mode": "none"}),
    ("cw_full",         {}, {"cw_mode": "full"}),
    ("seed43",          {}, {"seed": 43}),
    ("seed44",          {}, {"seed": 44}),
    ("seed45",          {}, {"seed": 45}),
    ("seed46",          {}, {"seed": 46}),
]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_raw()
    tr_d, va_d = load_split()
    scalers = build_scalers(raw, tr_d)
    train_ds = DialogData(tr_d, raw, scalers, device)
    val_ds = DialogData(va_d, raw, scalers, device)
    y_tr = np.concatenate([raw["label"][d] for d in tr_d])
    y_va = np.concatenate([raw["label"][d] for d in va_d])

    results = {}
    t_all = time.time()
    for name, mk, tk in EXPS:
        _, f1, _ = train_gcaf(train_ds, val_ds, y_tr, y_va,
                              model_kwargs=mk, device=device, tag=name, **tk)
        results[name] = round(f1, 4)

    print(f"\n=== GCAF 实验矩阵（总耗时 {time.time() - t_all:.0f}s）===")
    for k, v in results.items():
        print(f"  {k:16s}: {v:.4f}")

    with open(os.path.join(ROOT, "code", "fusion", "results_gcaf_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
