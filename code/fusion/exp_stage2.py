# -*- coding: utf-8 -*-
"""Stage2: 超参 / 改进扫描（每配置几秒，快速对比）"""
import os
import sys
import json

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
import fusion.fusion_model as fm  # noqa: E402


def class_weights(y):
    """inverse-frequency 类别权重"""
    freq = np.bincount(y, minlength=6).astype(np.float64)
    return len(y) / (6 * freq)


def main():
    data = fm.prepare_data()
    dims = tuple(data[f"tr_{m}"].shape[1] for m in fm.MODALITIES)
    cw = class_weights(data["y_tr"])
    print("class weights:", np.round(cw, 3))

    experiments = [
        ("B-baseline", lambda: fm.AttentionFusionNet(dims), {}),
        ("B+cw", lambda: fm.AttentionFusionNet(dims), {"class_weight": cw}),
        ("B-hid384-d0.4", lambda: fm.AttentionFusionNet(dims, hid=384, drop=0.4), {}),
        ("B-hid128-d0.2", lambda: fm.AttentionFusionNet(dims, hid=128, drop=0.2), {}),
        ("B-lr5e4", lambda: fm.AttentionFusionNet(dims), {"lr": 5e-4}),
        ("B-lr2e3", lambda: fm.AttentionFusionNet(dims), {"lr": 2e-3}),
        ("B+cw-hid384-d0.4", lambda: fm.AttentionFusionNet(dims, hid=384, drop=0.4), {"class_weight": cw}),
        ("A+cw", lambda: fm.EarlyFusionNet(dims), {"class_weight": cw}),
    ]

    results = {}
    for name, factory, kwargs in experiments:
        torch.manual_seed(fm.SEED)
        np.random.seed(fm.SEED)
        model = factory()
        _, f1, _ = fm.train_torch_model(model, data, tag=name, **kwargs)
        results[name] = round(float(f1), 4)

    print("\n=== stage2 汇总（按分数排序）===")
    for k, v in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {k:22s}: {v:.4f}")

    with open(os.path.join(ROOT, "code", "fusion", "results_stage2.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
