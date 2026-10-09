# -*- coding: utf-8 -*-
"""M1 主模型：GCAF-Net —— 门控跨模态注意力融合网络（含对话上下文编码）

结构：
  ① 模态投影（Linear+LN+GELU+Dropout）→ ② 跨模态注意力（3-token self-attention）
  → ③ 门控融合（模态级 α 注意力 + 逐维 sigmoid 门以文本为锚）
  → ④ FFN 精修 → ⑤ BiGRU 对话上下文（位置嵌入 + 说话人嵌入）→ ⑥ 双分类头（主+辅助深监督）

设计要点（可开关 → 消融零代码改动）：
- use_attn / use_gate / use_context / use_aux 控制各组件
- use_modalities 控制使用哪些模态（[MISS] 嵌入替换，训练/推理一致）
- 类权重 sqrt-inverse + label smoothing；z-score + clip[-5,5]
"""
import os
import sys
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402

MODALITIES = ["text", "audio", "visual"]
DIMS = {"text": 1024, "audio": 1582, "visual": 342}
D = 128          # 融合维度
N_CLS = 6
CLIP = 5.0       # 标准化后裁剪
MAX_LEN = 250


# ================= 数据（对话级） =================
class DialogData:
    """按对话组织的数据，一次性搬到 GPU"""

    def __init__(self, dialogs, raw, scalers, device, with_label=True):
        # 数据红线护栏：test 对话禁止提取标签（train_label.pkl 含全部 151 对话的标签）
        if with_label:
            forbidden = set(dialogs) & set(raw["test_ids"])
            if forbidden:
                raise ValueError(f"红线保护：不能对测试集对话取标签 {sorted(forbidden)[:3]}…")
        self.device = device
        self.items = []
        for dlg in dialogs:
            t = np.asarray(raw["text"][dlg], dtype=np.float32)
            a = np.asarray(raw["audio"][dlg], dtype=np.float32).reshape(len(t), -1)
            v = np.asarray(raw["visual"][dlg], dtype=np.float32)
            feats = {}
            for m, arr in [("text", t), ("audio", a), ("visual", v)]:
                z = scalers[m].transform(arr).clip(-CLIP, CLIP).astype(np.float32)
                feats[m] = torch.from_numpy(z).to(device)
            spk = torch.tensor([0 if s == "M" else 1 for s in raw["speakers"][dlg]], dtype=torch.long, device=device)
            y = None
            if with_label and dlg in raw["label"]:
                y = torch.tensor(raw["label"][dlg], dtype=torch.long, device=device)
            self.items.append({
                "dialog": dlg, "x": feats, "spk": spk, "y": y,
                "ids": list(raw["ids"][dlg]),
            })

    def __len__(self):
        return len(self.items)

    def batches(self, batch_size, rng=None):
        idx = np.arange(len(self.items))
        if rng is not None:
            rng.shuffle(idx)
        for i in range(0, len(idx), batch_size):
            yield [self.items[j] for j in idx[i:i + batch_size]]


def pad_batch(items, device):
    """把一组对话 pad 成张量：x {m: (B,L,D)}, mask (B,L), spk (B,L), y (B,L), lengths"""
    B = len(items)
    L = max(len(it["ids"]) for it in items)
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    spk = torch.zeros(B, L, dtype=torch.long, device=device)
    y = torch.full((B, L), -100, dtype=torch.long, device=device)
    x = {m: torch.zeros(B, L, DIMS[m], device=device) for m in MODALITIES}
    lengths = []
    for b, it in enumerate(items):
        n = len(it["ids"])
        lengths.append(n)
        mask[b, :n] = True
        spk[b, :n] = it["spk"]
        for m in MODALITIES:
            x[m][b, :n] = it["x"][m]
        if it["y"] is not None:
            y[b, :n] = it["y"]
    return x, mask, spk, y, lengths


def build_scalers(raw, train_dialogs):
    from sklearn.preprocessing import StandardScaler
    sc = {}
    for m in MODALITIES:
        stack = np.vstack([np.asarray(raw[m][d], dtype=np.float32).reshape(len(raw["ids"][d]), -1)
                           for d in train_dialogs])
        sc[m] = StandardScaler().fit(stack)
    return sc


# ================= 模型 =================
class GCAFNet(nn.Module):
    def __init__(self, d=D, n_heads=4, n_cls=N_CLS, drop=0.3,
                 use_attn=True, use_gate=True, use_context=True, use_aux=True,
                 use_modalities=tuple(MODALITIES)):
        super().__init__()
        self.use_attn = use_attn
        self.use_gate = use_gate
        self.use_context = use_context
        self.use_aux = use_aux
        self.use_modalities = set(use_modalities)

        self.proj = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(DIMS[m], d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
            for m in MODALITIES
        })
        self.modal_emb = nn.Parameter(torch.zeros(3, d))
        self.miss_emb = nn.Parameter(torch.zeros(3, d))
        nn.init.normal_(self.modal_emb, std=0.02)
        nn.init.normal_(self.miss_emb, std=0.02)

        if use_attn:
            self.mha = nn.MultiheadAttention(d, n_heads, dropout=0.1, batch_first=True)
            self.ln_attn = nn.LayerNorm(d)

        # 门控融合
        self.gate_score = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
        self.gate_dim = nn.Linear(3 * d, d)

        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.ln_ffn = nn.LayerNorm(d)

        # 上下文
        if use_context:
            self.pos_emb = nn.Embedding(MAX_LEN, d)
            self.spk_emb = nn.Embedding(2, d)
            self.gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
            ctx_dim = 2 * d
        else:
            ctx_dim = d

        self.head_main = nn.Sequential(nn.Dropout(0.4), nn.Linear(ctx_dim, n_cls))
        if use_aux:
            self.head_aux = nn.Sequential(nn.Dropout(0.4), nn.Linear(d, n_cls))

    def forward(self, x, mask, spk, miss=None, return_ctx=False):
        B, L = mask.shape
        # ① 投影 + 模态替换
        hs = []
        for i, m in enumerate(MODALITIES):
            if m in self.use_modalities:
                h = self.proj[m](x[m]) + self.modal_emb[i]
                if miss is not None and miss[:, i].any():
                    h = torch.where(miss[:, i].view(B, 1, 1), self.miss_emb[i].view(1, 1, -1).expand_as(h), h)
            else:
                h = self.miss_emb[i].view(1, 1, -1).expand(B, L, -1)
            hs.append(h)
        seq = torch.stack(hs, dim=2)                    # (B,L,3,d)
        seq = seq.reshape(B * L, 3, -1)

        # ② 跨模态注意力（3-token self-attention）
        if self.use_attn:
            a_out, attn_w = self.mha(seq, seq, seq)
            seq = self.ln_attn(seq + F.dropout(a_out, 0.2, self.training))
        else:
            attn_w = None

        # ③ 门控融合
        alpha = torch.softmax(self.gate_score(seq).squeeze(-1), dim=1)   # (B*L, 3)
        if self.use_gate:
            h_att = (seq * alpha.unsqueeze(-1)).sum(dim=1)
            g = torch.sigmoid(self.gate_dim(seq.reshape(-1, 3 * seq.shape[-1])))
            h_fuse = g * h_att + (1 - g) * seq[:, 0]                     # 文本为锚
        else:
            h_fuse = seq.mean(dim=1)
        h_fuse = self.ln_ffn(h_fuse + F.dropout(self.ffn(h_fuse), 0.2, self.training))
        h_u = h_fuse.view(B, L, -1)

        # ④ 对话上下文
        if self.use_context:
            pos = torch.arange(L, device=mask.device).clamp(max=MAX_LEN - 1).unsqueeze(0).expand(B, L)
            z = h_u + self.pos_emb(pos) + self.spk_emb(spk)
            lengths = mask.sum(1).clamp(min=1).cpu()
            packed = pack_padded_sequence(z, lengths, batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            c, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
        else:
            c = h_u

        logits_main = self.head_main(c)
        logits_aux = self.head_aux(h_u) if self.use_aux else None
        if return_ctx:
            return logits_main, logits_aux, alpha.view(B, L, 3), c
        return logits_main, logits_aux, alpha.view(B, L, 3)


# ================= 训练 / 评估 =================
def class_weight(y_np, mode="sqrt", n_cls=N_CLS):
    """类权重：sqrt=温和反频（默认，归一化均值1）；full=完整反频；none=不加权"""
    if mode == "none":
        return None
    freq = np.bincount(y_np, minlength=n_cls).astype(np.float64)
    w = (1.0 / np.maximum(freq, 1)) ** (0.5 if mode == "sqrt" else 1.0)
    return w / w.mean()


@torch.no_grad()
def extract_embeddings(model, dataset, batch_size=12, device="cuda"):
    """提取数据集样本的融合嵌入（上下文向量 c），供 t-SNE 可视化"""
    model.eval()
    embs, ys = [], []
    for items in dataset.batches(batch_size, rng=None):
        x, mask, spk, y, lengths = pad_batch(items, device)
        _, _, _, c = model(x, mask, spk, return_ctx=True)
        for b, it in enumerate(items):
            n = lengths[b]
            embs.append(c[b, :n].cpu().numpy())
            if it["y"] is not None:
                ys.append(it["y"][:n].cpu().numpy())
    return np.vstack(embs), (np.concatenate(ys) if ys else None)


@torch.no_grad()
def predict(model, dataset, batch_size=12, device="cuda"):
    model.eval()
    preds, probs_all, ids_all, alpha_all = [], [], [], []
    for items in dataset.batches(batch_size, rng=None):
        x, mask, spk, y, lengths = pad_batch(items, device)
        logits, _, alpha = model(x, mask, spk)
        probs = torch.softmax(logits, dim=2)
        for b, it in enumerate(items):
            n = lengths[b]
            probs_all.append(probs[b, :n].cpu().numpy())
            ids_all.extend(it["ids"])
            alpha_all.append(alpha[b, :n].cpu().numpy())
        preds.extend(probs.argmax(-1)[mask].cpu().numpy().tolist())
    return np.vstack(probs_all), ids_all, np.vstack(alpha_all)


def train_gcaf(train_ds, val_ds, y_tr_np, y_va_np,
               lr=1e-3, wd=0.01, max_epoch=60, patience=10, batch_size=12,
               label_smooth=0.05, cw_mode="sqrt", modality_dropout=0.1,
               seed=42, model_kwargs=None, device="cuda", verbose=True, tag="GCAF"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GCAFNet(**(model_kwargs or {})).to(device)
    cw_np = class_weight(y_tr_np, mode=cw_mode)
    cw = torch.tensor(cw_np, dtype=torch.float32, device=device) if cw_np is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    steps_per_epoch = math.ceil(len(train_ds) / batch_size)
    total_steps = max_epoch * steps_per_epoch
    warmup = 2 * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup
        else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))))

    rng = np.random.RandomState(seed)
    best_f1, best_state, wait, best_ep = -1.0, None, 0, -1
    history = []
    t0 = time.time()
    for ep in range(1, max_epoch + 1):
        model.train()
        ep_loss, nb = 0.0, 0
        for items in train_ds.batches(batch_size, rng):
            x, mask, spk, y, lengths = pad_batch(items, device)
            # 模态 dropout（整体替换为 [MISS]，至少留一个模态）
            miss = None
            if modality_dropout > 0:
                miss = torch.zeros(len(items), 3, dtype=torch.bool, device=device)
                for b in range(len(items)):
                    if rng.rand() < modality_dropout:
                        miss[b, rng.randint(3)] = True
                        if miss[b].all():
                            miss[b, rng.randint(3)] = False
            logits_m, logits_a, _ = model(x, mask, spk, miss=miss)
            valid = mask
            loss = F.cross_entropy(logits_m[valid], y[valid], weight=cw, label_smoothing=label_smooth)
            if logits_a is not None:
                loss = loss + 0.3 * F.cross_entropy(logits_a[valid], y[valid], weight=cw, label_smoothing=label_smooth)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += loss.item()
            nb += 1

        probs_va, _, _ = predict(model, val_ds, batch_size, device)
        f1 = f1_score(y_va_np, probs_va.argmax(1), average="weighted")
        history.append({"epoch": ep, "loss": ep_loss / max(nb, 1), "val_f1": float(f1)})
        if f1 > best_f1:
            best_f1, best_ep, wait = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    if verbose:
        n_par = sum(p.numel() for p in model.parameters())
        print(f"[{tag} seed={seed}] val Weight-F1 = {best_f1:.4f} @ ep{best_ep} "
              f"({time.time() - t0:.0f}s, {n_par/1e6:.2f}M params)")
    return model, float(best_f1), history
