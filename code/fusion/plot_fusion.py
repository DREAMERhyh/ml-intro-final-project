# -*- coding: utf-8 -*-
"""GCAF-Net 结果可视化 → figures/
1. 训练曲线（loss + val Weight-F1）
2. 混淆矩阵（5-seed 平均）
3. 消融柱状图（组件 + 模态）
4. 注意力权重分析（按类别）
"""
import os
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, "figures")
FUS = os.path.join(ROOT, "code", "fusion")
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

LABELS = ["happy", "sad", "neutral", "angry", "excited", "frustrated"]
MODS = ["文本", "音频", "视觉"]

# ---------- 1. 训练曲线 ----------
hist = json.load(open(os.path.join(FUS, "run_gcaf_seed42.json"), encoding="utf-8"))["history"]
epochs = [h["epoch"] for h in hist]
fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(epochs, [h["loss"] for h in hist], "C0-", label="训练损失")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("训练损失", color="C0")
ax2 = ax1.twinx()
ax2.plot(epochs, [h["val_f1"] for h in hist], "C1-o", markersize=3, label="验证集 Weight-F1")
ax2.set_ylabel("验证集 Weight-F1", color="C1")
best_ep = epochs[int(np.argmax([h["val_f1"] for h in hist]))]
ax2.axvline(best_ep, ls="--", c="gray", alpha=0.6)
ax2.annotate(f"best={max(h['val_f1'] for h in hist):.4f} @ep{best_ep}",
             xy=(best_ep, max(h["val_f1"] for h in hist)), xytext=(best_ep + 2, max(h["val_f1"] for h in hist) - 0.03),
             fontsize=10)
plt.title("GCAF-Net 训练曲线（seed=42）")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fusion_training_curve.png"), dpi=150)
plt.close(fig)

# ---------- 2. 混淆矩阵 ----------
res = json.load(open(os.path.join(FUS, "final_result.json"), encoding="utf-8"))
cm = np.array(res["confusion_matrix"], dtype=float)
cm_norm = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(6), LABELS, rotation=30, ha="right")
ax.set_yticks(range(6), LABELS)
ax.set_xlabel("预测类别")
ax.set_ylabel("真实类别")
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cm_norm[i, j]*100:.0f}", ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=10)
plt.title(f"GCAF-Net 混淆矩阵（5-seed 平均，行归一化%，val Weight-F1={res['ensembled_val_f1']:.4f}）")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fusion_confusion_matrix.png"), dpi=150)
plt.close(fig)

# ---------- 3. 消融柱状图 ----------
mat = json.load(open(os.path.join(FUS, "results_gcaf_matrix.json"), encoding="utf-8"))
full = mat["full"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
comp = [("full", "完整模型"), ("no_attn", "-跨模态注意力"), ("no_gate", "-门控融合"),
        ("no_aux", "-辅助头"), ("no_context", "-对话上下文")]
names = [c[1] for c in comp]
vals = [mat[c[0]] for c in comp]
colors = ["C0"] + ["C1"] * (len(comp) - 1)
axes[0].bar(names, vals, color=colors)
axes[0].set_ylim(0.6, 0.75)
axes[0].set_ylabel("验证集 Weight-F1")
axes[0].set_title("组件消融（每次移除一个组件，seed=42）")
for i, v in enumerate(vals):
    axes[0].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")

mods = [("full", "三模态"), ("mod_t+a", "文本+音频"), ("mod_t+v", "文本+视觉"),
        ("mod_a+v", "音频+视觉"), ("mod_text_only", "仅文本"), ("mod_audio_only", "仅音频"),
        ("mod_visual_only", "仅视觉")]
names = [m[1] for m in mods]
vals = [mat[m[0]] for m in mods]
colors = ["C0"] + ["C2"] * 3 + ["C3"] * 3
axes[1].bar(names, vals, color=colors)
axes[1].set_ylim(0.6, 0.75)
axes[1].set_title("模态消融（[MISS] 嵌入替换，seed=42）")
for i, v in enumerate(vals):
    axes[1].text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")

fig.suptitle("GCAF-Net 消融实验", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fusion_ablation.png"), dpi=150)
plt.close(fig)

# ---------- 4. 注意力权重 ----------
d = np.load(os.path.join(FUS, "fusion_alpha.npz"))
alpha, y_va = d["alpha"], d["y_va"]
by_class = np.stack([alpha[y_va == c].mean(0) for c in range(6)])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
x = np.arange(6)
bottom = np.zeros(6)
for k in range(3):
    axes[0].bar(x, by_class[:, k], bottom=bottom, label=MODS[k])
    bottom += by_class[:, k]
axes[0].set_xticks(x, LABELS, rotation=20)
axes[0].set_ylabel("平均模态权重 α")
axes[0].set_title("各情绪类别的平均模态注意力权重")
axes[0].legend()
axes[0].set_ylim(0, 1)

im = axes[1].imshow(by_class, cmap="viridis")
axes[1].set_xticks(range(3), MODS)
axes[1].set_yticks(range(6), LABELS)
for i in range(6):
    for j in range(3):
        axes[1].text(j, i, f"{by_class[i, j]:.2f}", ha="center", va="center",
                     color="white" if by_class[i, j] < 0.45 else "black", fontsize=10)
axes[1].set_title("模态权重热图（行：情绪类别）")
fig.colorbar(im, ax=axes[1], fraction=0.046)

fig.suptitle("GCAF-Net 模态注意力分析（seed=42）", fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fusion_alpha.png"), dpi=150)
plt.close(fig)

print("已生成 4 张图 →", FIG)
