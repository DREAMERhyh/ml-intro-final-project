# -*- coding: utf-8 -*-
"""深入探索 981 数据结构（第二层：句子级元素）"""
import os
import pickle
import numpy as np
import pandas as pd

data = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\data"

def load(name):
    with open(os.path.join(data, name), "rb") as f:
        return pickle.load(f)

t = load("text_features.pkl")
v = load("visual_features.pkl")
l = load("train_label.pkl")
ids = load("IDs.pkl")
sp = load("Speakers.pkl")

for name, obj in [("text_features", t), ("visual_features", v), ("train_label", l), ("IDs", ids), ("Speakers", sp)]:
    first = obj["dialog_1"]
    print("=" * 60)
    print(name, "| dialog_1 -> list len:", len(first))
    e0 = first[0]
    print("  elem0:", type(e0).__name__, "shape:", getattr(e0, "shape", None), "->", str(e0)[:90])
    if len(first) > 1:
        print("  elem1:", str(first[1])[:90])

# 句子总数统计
tr = pd.read_csv(os.path.join(data, "train_ids.csv"))["ids"].tolist()
te = pd.read_csv(os.path.join(data, "test_ids.csv"))["ids"].tolist()
print("=" * 60)
tr_utt = sum(len(ids[d]) for d in tr)
te_utt = sum(len(ids[d]) for d in te)
all_utt = sum(len(ids[d]) for d in ids)
print("train dialogs:", len(tr), "| train utterances:", tr_utt)
print("test dialogs:", len(te), "| test utterances:", te_utt)
print("all dialogs:", len(ids), "| all utterances:", all_utt)

# 标签分布（训练集句子级）
from collections import Counter
lab_counter = Counter()
for d in tr:
    for x in l[d]:
        lab_counter[x] += 1
print("=" * 60)
print("训练集标签分布:", dict(sorted(lab_counter.items())))
print("标签类型示例:", [type(x).__name__ for x in l["dialog_1"][:5]], "值:", l["dialog_1"][:5])

# 各模态每句特征维度
ta = t["dialog_1"][0]
va = v["dialog_1"][0]
au = load("audio_features.pkl")["dialog_1"]
print("=" * 60)
print("text 单句特征:", getattr(ta, "shape", None), type(ta).__name__)
print("visual 单句特征:", getattr(va, "shape", None), type(va).__name__)
print("audio 单句特征: (1582,)", "| dialog_1 audio shape:", au.shape if hasattr(au, "shape") else None)
print("Speakers dialog_1:", str(sp["dialog_1"])[:80])
print("IDs dialog_1 前5:", str(ids["dialog_1"][:5])[:120])
