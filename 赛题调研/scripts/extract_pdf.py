# -*- coding: utf-8 -*-
"""提取课程介绍 PDF 的文本（处理权限保护的情况）"""
import os

pdf_path = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\机器学习导论\1_课程介绍_2026.pdf"
out_path = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\赛题调研\课程要求_原始文本.txt"

text_chunks = []
ok = False
method = ""

# 方案1: PyMuPDF
try:
    import fitz
    doc = fitz.open(pdf_path)
    print("fitz: pages =", len(doc), "needs_pass =", doc.needs_pass)
    if doc.needs_pass:
        authed = doc.authenticate("")
        print("fitz: authenticate('') ->", authed)
    else:
        authed = True
    if authed:
        for i, page in enumerate(doc):
            text_chunks.append("===== PAGE %d =====\n%s" % (i + 1, page.get_text()))
        ok = True
        method = "PyMuPDF"
    doc.close()
except Exception as e:
    print("fitz failed:", type(e).__name__, e)

# 方案2: pypdf
if not ok:
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        print("pypdf: pages =", len(reader.pages), "encrypted =", reader.is_encrypted)
        if reader.is_encrypted:
            res = reader.decrypt("")
            print("pypdf: decrypt('') ->", res)
        for i, page in enumerate(reader.pages):
            text_chunks.append("===== PAGE %d =====\n%s" % (i + 1, page.extract_text() or ""))
        ok = True
        method = "pypdf"
    except Exception as e:
        print("pypdf failed:", type(e).__name__, e)

# 方案3: pdfplumber
if not ok:
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            print("pdfplumber: pages =", len(pdf.pages))
            for i, page in enumerate(pdf.pages):
                text_chunks.append("===== PAGE %d =====\n%s" % (i + 1, page.extract_text() or ""))
        ok = True
        method = "pdfplumber"
    except Exception as e:
        print("pdfplumber failed:", type(e).__name__, e)

if ok:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(text_chunks))
    total = sum(len(c) for c in text_chunks)
    print("OK via %s, total chars = %d" % (method, total))
    print("saved to:", out_path)
else:
    print("ALL METHODS FAILED - PDF needs a real password")
