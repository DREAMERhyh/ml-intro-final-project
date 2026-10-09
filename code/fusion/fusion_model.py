# -*- coding: utf-8 -*-
"""M1: 多模态深度融合网络 —— 三方案对比（early / attention / late fusion）

方案A Early Fusion   : 三模态拼接(2948维) → MLP
方案B Attention Fusion: 每模态独立编码器 → 注意力加权融合 → 分类头
方案C Late Fusion     : 三模态各自独立模型 → out-of-fold 概率 → 元分类器

约定：标准化仅用训练集 fit；早停监控验证集 Weight-F1；随机种子 42。
"""
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression

# ---- 路径 ----
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_final, IDX2LABEL  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
BATCH = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCH = 100
PATIENCE = 15
MODALITIES = ["text", "audio", "visual"]

torch.manual_seed(SEED)
np.random.seed(SEED)


# ================= 数据准备 =================
def prepare_data():
    """返回标准化后的数据字典（仅 train fit scaler）"""
    train, val, test = load_final()
    scalers = {}
    out = {}
    for m in MODALITIES:
        sc = StandardScaler().fit(train[m])
        scalers[m] = sc
        out[f"tr_{m}"] = sc.transform(train[m]).astype(np.float32)
        out[f"va_{m}"] = sc.transform(val[m]).astype(np.float32)
        out[f"te_{m}"] = sc.transform(test[m]).astype(np.float32)
    out["y_tr"], out["y_va"] = train["y"], val["y"]
    out["ids_va"], out["ids_te"] = val["ids"], test["ids"]
    out["dialog_tr"] = np.array(train["dialog"])  # 每句所属对话名（late fusion 分组用）
    return out


def make_loader(Xs, y=None, shuffle=True, batch=BATCH):
    tensors = [torch.from_numpy(x) for x in Xs]
    if y is not None:
        tensors.append(torch.from_numpy(y))
    ds = TensorDataset(*tensors)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


# ================= 模型 =================
class EarlyFusionNet(nn.Module):
    """方案A：拼接 + MLP"""

    def __init__(self, dims, hid=512, n_cls=6, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sum(dims), hid), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hid, 256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, n_cls),
        )

    def forward(self, xs):
        return self.net(torch.cat(xs, dim=1)), None


class AttentionFusionNet(nn.Module):
    """方案B：模态编码器 + 注意力加权融合"""

    def __init__(self, dims, hid=256, n_cls=6, drop=0.3):
        super().__init__()
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(d, hid), nn.ReLU(), nn.Dropout(drop)) for d in dims
        ])
        self.attn = nn.Sequential(nn.Linear(hid, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(
            nn.Linear(hid, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, n_cls)
        )

    def forward(self, xs):
        hs = torch.stack([enc(x) for enc, x in zip(self.encoders, xs)], dim=1)  # (B,3,hid)
        w = torch.softmax(self.attn(hs).squeeze(-1), dim=1)                     # (B,3)
        fused = (hs * w.unsqueeze(-1)).sum(dim=1)                               # (B,hid)
        return self.head(fused), w


# ================= 训练工具 =================
@torch.no_grad()
def predict_probs(model, loader):
    model.eval()
    probs, weights = [], []
    for batch in loader:
        xs = [b.to(DEVICE) for b in batch[:len(MODALITIES)]]
        logits, w = model(xs)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        if w is not None:
            weights.append(w.cpu().numpy())
    return np.vstack(probs), (np.vstack(weights) if weights else None)


def train_torch_model(model, data, class_weight=None, tag="model", verbose=True,
                      lr=LR, max_epoch=MAX_EPOCH, patience=PATIENCE, batch=BATCH):
    """通用训练循环：早停监控验证 Weight-F1，返回 best 模型与历史"""
    Xs_tr = [data[f"tr_{m}"] for m in MODALITIES]
    Xs_va = [data[f"va_{m}"] for m in MODALITIES]
    y_tr, y_va = data["y_tr"], data["y_va"]
    loader_tr = make_loader(Xs_tr, y_tr, shuffle=True, batch=batch)
    loader_va = make_loader(Xs_va, y_va, shuffle=False, batch=batch)

    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5)
    crit = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weight, dtype=torch.float32).to(DEVICE) if class_weight is not None else None
    )

    best_f1, best_state, best_epoch, wait = -1.0, None, -1, 0
    history = []
    t0 = time.time()
    for epoch in range(1, max_epoch + 1):
        model.train()
        total_loss = 0.0
        for batch in loader_tr:
            xs = [b.to(DEVICE) for b in batch[:-1]]
            y = batch[-1].to(DEVICE)
            opt.zero_grad()
            logits, _ = model(xs)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(y)

        probs_va, _ = predict_probs(model, loader_va)
        f1 = f1_score(y_va, probs_va.argmax(1), average="weighted")
        sched.step(f1)
        history.append({"epoch": epoch, "loss": total_loss / len(y_tr), "val_f1": float(f1)})

        if f1 > best_f1:
            best_f1, best_epoch, wait = f1, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    if verbose:
        print(f"[{tag}] best val Weight-F1 = {best_f1:.4f} @ epoch {best_epoch} "
              f"({time.time() - t0:.1f}s, {len(history)} epochs)")
    return model, best_f1, history


# ================= 方案C：late fusion =================
def train_late_fusion(data, n_folds=5):
    """三模态各自 5-fold OOF 训练 → 概率拼接 → 逻辑回归元分类器"""
    Xs_tr = [data[f"tr_{m}"] for m in MODALITIES]
    Xs_va = [data[f"va_{m}"] for m in MODALITIES]
    y_tr, y_va = data["y_tr"], data["y_va"]
    n = len(y_tr)

    # 按对话分组分折（GroupKFold 思路）——防「同对话句子跨折」造成 OOF 虚高（评审 P2 修复）
    dlg_tr = data["dialog_tr"]
    uniq = np.unique(dlg_tr)
    rng = np.random.RandomState(SEED)
    fold_of = {d: f % n_folds for f, d in enumerate(uniq[rng.permutation(len(uniq))])}
    fold_id = np.array([fold_of[d] for d in dlg_tr])

    oof = np.zeros((n, 6 * len(MODALITIES)), dtype=np.float32)
    va_probs = np.zeros((len(y_va), 6 * len(MODALITIES)), dtype=np.float32)

    for mi, m in enumerate(MODALITIES):
        X = Xs_tr[mi]
        for k in range(n_folds):
            tr_idx, va_idx = fold_id != k, fold_id == k
            sc = StandardScaler().fit(X[tr_idx])
            # 单模态模型：简单 MLP
            model = nn.Sequential(
                nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 6),
            ).to(DEVICE)
            opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            crit = nn.CrossEntropyLoss()
            Xtr_t = torch.from_numpy(sc.transform(X[tr_idx]).astype(np.float32))
            ytr_t = torch.from_numpy(y_tr[tr_idx])
            loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=BATCH, shuffle=True)
            for _ in range(30):  # 每折固定 30 epoch（快）
                model.train()
                for xb, yb in loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad()
                    loss = crit(model(xb), yb)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                xv = torch.from_numpy(sc.transform(X[va_idx]).astype(np.float32)).to(DEVICE)
                oof[va_idx, mi * 6:(mi + 1) * 6] = torch.softmax(model(xv), 1).cpu().numpy()
        # 全训练集训练最终单模态模型，用于 val 预测
        sc_full = StandardScaler().fit(X)
        model = nn.Sequential(
            nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 6),
        ).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        crit = nn.CrossEntropyLoss()
        Xf_t = torch.from_numpy(sc_full.transform(X).astype(np.float32))
        loader = DataLoader(TensorDataset(Xf_t, torch.from_numpy(y_tr)), batch_size=BATCH, shuffle=True)
        for _ in range(30):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(sc_full.transform(Xs_va[mi]).astype(np.float32)).to(DEVICE)
            va_probs[:, mi * 6:(mi + 1) * 6] = torch.softmax(model(xv), 1).cpu().numpy()

    meta = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(oof, y_tr)
    va_pred = meta.predict_proba(va_probs)
    f1 = f1_score(y_va, va_pred.argmax(1), average="weighted")
    print(f"[late fusion] meta LR 验证 Weight-F1 = {f1:.4f}")
    return meta, va_probs, va_pred, f1


# ================= 主流程 =================
if __name__ == "__main__":
    print("device:", DEVICE)
    data = prepare_data()
    dims = tuple(data[f"tr_{m}"].shape[1] for m in MODALITIES)
    print("dims:", dims, "| 训练", data["y_tr"].shape[0], "验证", data["y_va"].shape[0])

    results = {}

    # 方案A
    mA = EarlyFusionNet(dims)
    mA, f1a, histA = train_torch_model(mA, data, tag="A-early")
    results["early"] = f1a

    # 方案B
    mB = AttentionFusionNet(dims)
    mB, f1b, histB = train_torch_model(mB, data, tag="B-attention")
    results["attention"] = f1b

    # 方案C
    meta, va_probs_c, va_pred_c, f1c = train_late_fusion(data)
    results["late"] = f1c

    print("\n=== 三方案验证集 Weight-F1 ===")
    for k, v in results.items():
        print(f"  {k:10s}: {v:.4f}")

    # 保存中间结果（供后续画图与产出）
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    torch.save(mB.state_dict(), os.path.join(ROOT, "code", "fusion", "attention_model.pt"))
    with open(os.path.join(ROOT, "code", "fusion", "results_stage1.json"), "w", encoding="utf-8") as f:
        json.dump({"results": results, "histA": histA, "histB": histB}, f, ensure_ascii=False, indent=2)
    print("stage1 完成，结果已存 code/fusion/results_stage1.json")
