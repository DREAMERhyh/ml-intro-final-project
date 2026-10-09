# -*- coding: utf-8 -*-
"""校验 981 赛题数据文件 MD5（对照官方页面公布的 MD5）"""
import hashlib
import os

data_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\data"

expect = {
    "audio_features.pkl": "AEC1B6ED6C7B572C1178F16D12AAD6EF",
    "IDs.pkl": "CC7B7E4F8BAB7684D58774D9100FD952",
    "Speakers.pkl": "61CE379A06F0BBBA00E9877B9FD5CD7D",
    "test_ids.csv": "5B0E438CD487C63D3E4CD2CA90072A66",
    "text_features.pkl": "B92D4F44592767403E58979A40A9EAC0",
    "train_ids.csv": "A179564B9A9BC7B7F73FFCBFC3A9033B",
    "train_label.pkl": "F23E5A7D99EDCE2420F413BE3E011883",
    "visual_features.pkl": "3F7331AD382EFD25777839C4797DCB20",
    "最终数据.zip": "A7E390F05A1003256A21B7BA487F1461",
}

all_ok = True
for name, md5 in expect.items():
    path = os.path.join(data_dir, name)
    if not os.path.exists(path):
        print("MISSING:", name)
        all_ok = False
        continue
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().upper()
    ok = actual == md5.upper()
    all_ok = all_ok and ok
    print(("OK  " if ok else "FAIL"), name, "|", actual)

print()
print("=> ALL PASSED" if all_ok else "=> SOME FAILED")
