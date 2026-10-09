# -*- coding: utf-8 -*-
"""t-SNE 可视化：原始特征拼接 vs GCAF 融合嵌入（展示融合的可分性增益）

协议一致：两者都先 PCA 到 50 维，再 t-SNE（perplexity=30）。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures")
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import (DialogData, build_scalers, train_gcaf,  # noqa: E402
                               extract_embeddings, MODALITIES)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
LABELS = ["happy", "sad", "neutral", "angry", "excited", "frustrated"]

device = "cuda"
raw = load_raw()
tr_d, va_d = load_split()
scalers = build_scalers(raw, tr_d)
train_ds = DialogData(tr_d, raw, scalers, device)
val_ds = DialogData(va_d, raw, scalers, device)
y_tr = np.concatenate([raw["label"][d] for d in tr_d])
y_va = np.concatenate([raw["label"][d] for d in va_d])

# 训练一个模型并提取融合嵌入
model, f1, _ = train_gcaf(train_ds, val_ds, y_tr, y_va, seed=42, device=device, tag="tsne")
emb, y_emb = extract_embeddings(model, val_ds, device=device)
print("融合嵌入:", emb.shape, "| val F1:", f1)
assert (y_emb == y_va).all()

# 原始拼接特征（同 val 样本）
raw_concat = np.hstack([
    scalers[m].transform(np.vstack([np.asarray(raw[m][d], dtype=np.float32).reshape(len(raw["ids"][d]), -1)
                                    for d in va_d])) for m in MODALITIES
])
print("原始拼接:", raw_concat.shape)


def tsne2d(X, seed=42):
    X50 = PCA(n_components=50, random_state=seed).fit_transform(X)
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=seed,
                max_iter=1000).fit_transform(X50)


emb2d = tsne2d(emb)
raw2d = tsne2d(raw_concat)

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
colors = plt.cm.tab10(np.linspace(0, 1, 10))[:6]
for ax, coords, title in [(axes[0], raw2d, "原始三模态特征拼接（2948 维）"),
                          (axes[1], emb2d, "GCAF 融合嵌入（256 维）")]:
    for c in range(6):
        m = y_va == c
        ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.65, color=colors[c], label=LABELS[c])
    ax.set_title(title, fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
axes[0].legend(markerscale=3, fontsize=9, loc="upper right")
fig.suptitle(f"t-SNE 可视化对比（验证集 1228 句，GCAF seed=42，val Weight-F1={f1:.4f}）", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fusion_tsne.png"), dpi=150)
print("已生成 figures/fusion_tsne.png")
