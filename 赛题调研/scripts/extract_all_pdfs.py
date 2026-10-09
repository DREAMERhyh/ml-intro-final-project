# -*- coding: utf-8 -*-
"""批量提取课程文件夹内所有 PDF 的文本"""
import os
import glob
import sys

src_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\机器学习导论"
out_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\赛题调研\课程PPT文本"
os.makedirs(out_dir, exist_ok=True)

try:
    import pymupdf as fitz
except ImportError:
    import fitz

for pdf in sorted(glob.glob(os.path.join(src_dir, "*.pdf"))):
    name = os.path.splitext(os.path.basename(pdf))[0]
    out = os.path.join(out_dir, name + ".txt")
    if os.path.exists(out):
        print("skip (exists):", name)
        continue
    try:
        doc = fitz.open(pdf)
        chunks = []
        for i, page in enumerate(doc):
            chunks.append("===== PAGE %d =====\n%s" % (i + 1, page.get_text()))
        doc.close()
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(chunks))
        print("OK:", name, "-", sum(len(c) for c in chunks), "chars, pages:", len(chunks))
    except Exception as e:
        print("FAIL:", name, "-", type(e).__name__, e)

print("done ->", out_dir)
