# -*- coding: utf-8 -*-
"""公共数据工具：加载 981 赛题 pkl 特征，按 split 展开为句子级矩阵

数据结构（已探明）：
- text_features.pkl   : {dialog名: [ndarray(1024,), ...]}
- audio_features.pkl  : {dialog名: ndarray(句数, 1582)}
- visual_features.pkl : {dialog名: [ndarray(342,), ...]}
- train_label.pkl     : {dialog名: [int 0-5, ...]}（仅可使用官方 120 个训练对话的标签）
- IDs.pkl             : {dialog名: [句子ID, ...]}
"""
import os
import pickle

import numpy as np
import pandas as pd

# 项目根目录（本文件位于 code/common/ 下）
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT, "data")

IDX2LABEL = {0: "happy", 1: "sad", 2: "neutral", 3: "angry", 4: "excited", 5: "frustrated"}


def load_raw():
    """加载全部原始数据（pkl + csv）"""
    def _p(name):
        with open(os.path.join(DATA_DIR, name), "rb") as f:
            return pickle.load(f)

    return {
        "text": _p("text_features.pkl"),
        "audio": _p("audio_features.pkl"),
        "visual": _p("visual_features.pkl"),
        "label": _p("train_label.pkl"),
        "ids": _p("IDs.pkl"),
        "speakers": _p("Speakers.pkl"),
        "train_ids": pd.read_csv(os.path.join(DATA_DIR, "train_ids.csv"))["ids"].tolist(),
        "test_ids": pd.read_csv(os.path.join(DATA_DIR, "test_ids.csv"))["ids"].tolist(),
    }


def load_split():
    """加载统一划分（按对话）: 返回 (train_dialogs, val_dialogs)"""
    d = np.load(os.path.join(ROOT, "split.npz"), allow_pickle=True)
    return list(d["train"]), list(d["val"])


def flatten_dialogs(raw, dialogs, with_label=True):
    """把若干对话展开成句子级数组

    ⚠️ 数据红线（2026-10-09 由独立评审发现并核实）：
    train_label.pkl **包含全部 151 个对话（含 31 个测试对话）的标签**。
    test 对话的标签【禁止】用于训练 / 调参 / 模型选择（平台以提交分为准）。
    护栏：with_label=True 时若传入 test 对话会直接 raise。

    返回 dict：
      - text/audio/visual: (N, dim) float32
      - ids: N 个句子 ID（str）
      - dialog: N 个句子所属的对话名（str）
      - y:  (N,) int64（仅 with_label 时，且仅限非 test 对话）
    """
    if with_label:
        forbidden = set(dialogs) & set(raw["test_ids"])
        if forbidden:
            raise ValueError(
                f"红线保护：试图对测试集对话提取标签 {sorted(forbidden)[:5]}…。"
                "请改用 with_label=False；测试标签禁止用于训练/调参/模型选择。")
    parts = {"text": [], "audio": [], "visual": []}
    y_list, sid, dlg_of = [], [], []
    for d in dialogs:
        n = len(raw["ids"][d])
        dlg_of.extend([d] * n)
        parts["text"].append(np.asarray(raw["text"][d], dtype=np.float32).reshape(n, -1))
        parts["audio"].append(np.asarray(raw["audio"][d], dtype=np.float32).reshape(n, -1))
        parts["visual"].append(np.asarray(raw["visual"][d], dtype=np.float32).reshape(n, -1))
        if with_label and d in raw["label"]:
            y_list.append(np.asarray(raw["label"][d], dtype=np.int64))
        sid.extend(list(raw["ids"][d]))

    out = {k: np.vstack(v) for k, v in parts.items()}
    out["ids"] = sid
    out["dialog"] = dlg_of
    if with_label and y_list:
        out["y"] = np.concatenate(y_list)
        assert len(out["y"]) == out["text"].shape[0], "标签与特征行数不一致（对齐错误）"
    return out


def load_final():
    """一键加载：训练集 / 验证集 / 测试集（句子级）"""
    raw = load_raw()
    tr_d, va_d = load_split()
    train = flatten_dialogs(raw, tr_d)
    val = flatten_dialogs(raw, va_d)
    test = flatten_dialogs(raw, raw["test_ids"], with_label=False)
    return train, val, test


if __name__ == "__main__":
    train, val, test = load_final()
    print("训练集：")
    for k in ["text", "audio", "visual"]:
        print("  ", k, train[k].shape, train[k].dtype)
    print("   y", train["y"].shape, "| 类别分布:", np.bincount(train["y"], minlength=6).tolist())
    print("验证集：")
    for k in ["text", "audio", "visual"]:
        print("  ", k, val[k].shape)
    print("   y", val["y"].shape)
    print("测试集：")
    for k in ["text", "audio", "visual"]:
        print("  ", k, test[k].shape)
    print("   ids 数:", len(test["ids"]))
