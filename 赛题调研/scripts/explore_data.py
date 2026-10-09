# -*- coding: utf-8 -*-
"""探索 981 赛题数据结构"""
import os
import pickle
import numpy as np
import pandas as pd

data = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\data"

def show(path, name):
    print("=" * 70)
    print(name)
    with open(path, "rb") as f:
        obj = pickle.load(f)
    print("type:", type(obj))
    if isinstance(obj, dict):
        print("len:", len(obj))
        keys = list(obj.keys())[:3]
        for k in keys:
            v = obj[k]
            print("  key:", repr(k), "-> ", type(v).__name__, "shape:", getattr(v, "shape", None))
    elif isinstance(obj, np.ndarray):
        print("shape:", obj.shape, "dtype:", obj.dtype)
        print("first 2:", obj[:2])
    elif isinstance(obj, (list, tuple)):
        print("len:", len(obj))
        print("first 2:", obj[:2])
    else:
        print("value:", str(obj)[:300])

for name in ["IDs.pkl", "Speakers.pkl", "train_label.pkl", "text_features.pkl", "audio_features.pkl", "visual_features.pkl"]:
    show(os.path.join(data, name), name)

print("=" * 70)
tr = pd.read_csv(os.path.join(data, "train_ids.csv"))
te = pd.read_csv(os.path.join(data, "test_ids.csv"))
print("train_ids.csv shape:", tr.shape, "columns:", list(tr.columns))
print(tr.head(3))
print("test_ids.csv shape:", te.shape, "columns:", list(te.columns))
print(te.head(3))
