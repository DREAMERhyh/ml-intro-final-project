# -*- coding: utf-8 -*-
"""合并 workflow 结果：38 个赛题提取 + 3 评委评分 → 汇总 JSON + Markdown 报告"""
import json
import statistics
import os

src = r"C:\Users\15861\AppData\Local\Temp\claude\c--Users-15861-Desktop----------------\321152bd-0c26-4c16-ba9c-0f8036cb749a\tasks\w967h0neq.output"
out_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\赛题调研"

data = json.load(open(src, encoding="utf-8"))
inner = data.get("result", data)
extracted = inner["extracted"]
judges = inner["judges"]

print("extracted:", len(extracted), " judges:", len(judges))

# 评委评分表 id -> [scores], id -> [notes]
judge_scores = {}
judge_notes = {}
for j in judges:
    for r in j.get("ratings", []):
        judge_scores.setdefault(r["id"], []).append(r["score"])
        if r.get("note"):
            judge_notes.setdefault(r["id"], []).append(r["note"])

def level_of(score):
    if score >= 4:
        return "简单"
    if score == 3:
        return "中等"
    return "困难"

def unescape(s):
    return (s or "").replace("&amp;", "&")

rows = []
missing_judges = []
for e in extracted:
    cid = e["id"]
    js = sorted(judge_scores.get(cid, []))
    if len(js) < 3:
        missing_judges.append((cid, js))
    final = statistics.median(js) if js else e.get("aiAutonomy", 3)
    final = int(round(final))
    rows.append({
        "id": cid,
        "name": unescape(e.get("name", "")),
        "organizer": unescape(e.get("organizer", "")),
        "year": e.get("year", ""),
        "category": e.get("category", ""),
        "domain": unescape(e.get("domain", "")),
        "taskType": unescape(e.get("taskType", "")),
        "dataModality": unescape(e.get("dataModality", "")),
        "goal": unescape(e.get("goal", "")),
        "needs": unescape(e.get("needs", "")),
        "evalMetric": unescape(e.get("evalMetric", "")),
        "extractScore": e.get("aiAutonomy"),
        "judgeScores": js,
        "judgeMedian": final,
        "judgeSpread": (max(js) - min(js)) if js else 0,
        "finalScore": final,
        "difficulty": level_of(final),
        "difficultyReason": unescape(e.get("difficultyReason", "")),
        "dataObtainable": unescape(e.get("dataObtainable", "")),
        "suitable": bool(e.get("suitableForCourse")),
        "suitabilityReason": unescape(e.get("suitabilityReason", "")),
        "summary": unescape(e.get("summary", "")),
        "judgeNotes": judge_notes.get(cid, []),
    })

# 排序：难度从简到难；同分内：适合大作业优先，其次数据可得关键词
def obtainable_rank(r):
    t = r["dataObtainable"]
    if "可下载" in t or "公开" in t or "直链" in t or "可获得" in t or "免费" in t:
        return 0
    if "报名" in t:
        return 1
    return 2

rows.sort(key=lambda r: (-r["finalScore"], 0 if r["suitable"] else 1, obtainable_rank(r), -r["id"].__len__() if False else -int(r["id"])))

json.dump({"generated_from": src, "rows": rows}, open(os.path.join(out_dir, "汇总数据.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("missing judge ratings for:", missing_judges)
print("score distribution:", {s: sum(1 for r in rows if r['finalScore'] == s) for s in [5,4,3,2,1]})
print("suitable count:", sum(1 for r in rows if r['suitable']))

# ---------- 生成 Markdown ----------
def trunc(s, n):
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rstrip() + "…"

lines = []
W = lines.append

W("# CCF BDCI 赛题调研报告（38 个赛题）")
W("")
W("> **调研目的**：为《机器学习导论》课程大作业选题。课程要求（PPT 原文）：从 CCF BDCI 大赛的**竞技赛 / 专题赛 / 练习题**中选取（对应本站 大奖赛 / 经典赛 / 训练赛），可选择往年赛题；每组 ≤5 人，至少实现 3 种方法（2 模型+集成算 3 种）；**组队报名截止 2026.10.11**。")
W("> ")
W("> **难度口径**（按用户定义）：AI / 纯代码能自主完成的程度越高 → 越简单；需要现实硬件、场地、具身设备 → 越难。")
W("> ")
W("> **来源**：DataFountain 搜索「CCF BDCI」全部 38 个赛题（2 页）。评分 = 3 名独立评委中位数（1-5 分：5 最简单）。")
W("")

# 分布统计
dist = {s: [r for r in rows if r["finalScore"] == s] for s in range(5, 0, -1)}
star = [r for r in rows if r["suitable"] and r["finalScore"] >= 4]

W("## 〇、结论速览")
W("")
W(f"- 38 个赛题：**简单（4-5 分）{len(dist[5]) + len(dist[4])} 个**，**中等（3 分）{len(dist[3])} 个**，**困难（1-2 分）{len(dist[2]) + len(dist[1])} 个**。")
W(f"- 其中**判定适合做课程大作业**（有可获取数据 + 明确评测 + 能上 3 种 ML 方法）的：**{sum(1 for r in rows if r['suitable'])} 个**。")
top5 = [r for r in star if r["finalScore"] == 5]
top4 = [r for r in star if r["finalScore"] == 4]
names5 = "、".join(r["name"] + "（" + r["id"] + "）" for r in top5)
names4 = "、".join(r["name"] + "（" + r["id"] + "）" for r in top4[:9])
W("- ⭐ **5 分档（最容易：普通电脑即可，AI 可近乎全自主完成）**：" + names5)
W("- ⭐ **4 分档（容易：需 GPU 深度学习/特定框架/依赖社区数据镜像）**：" + names4 + ("　等 " + str(len(top4)) + " 个" if len(top4) > 9 else ""))
W("")
W("> ⚠️ 关键提醒：**「不可报名」的往年赛题数据大概率无法下载**（评论区/页面标注报名后才可下载）。选往年题前先注册 DataFountain 账号确认数据还在。")
W("")

W("## 一、总览表（按难度：简单 → 困难）")
W("")
W("| # | ID | 赛题 | 类别·年份 | 方向 | AI自主分 | 难度 | 适合作业 | 数据/备注 |")
W("|---|----|------|-----------|------|----------|------|----------|------------|")
for i, r in enumerate(rows, 1):
    data_flag = "可下载" if obtainable_rank(r) == 0 else ("需报名" if obtainable_rank(r) == 1 else "难获取")
    suit = "✅" if r["suitable"] else "❌"
    cat_year = r["category"] + "·" + trunc(r["year"], 10)
    W(f"| {i} | {r['id']} | {r['name']} | {cat_year} | {trunc(r['domain'], 24)} | {r['finalScore']} | {r['difficulty']} | {suit} | {data_flag} |")
W("")

def card(r, idx):
    W(f"### {idx}. [{r['id']}] {r['name']}　{'⭐' if r['suitable'] and r['finalScore'] >= 4 else ''}")
    W("")
    W(f"- **方向**：{r['domain']}（{r['category']} · {r['year']} · {r['organizer']}）")
    W(f"- **任务**：{trunc(r['taskType'], 160)}")
    W(f"- **目的**：{trunc(r['goal'], 220)}")
    W(f"- **需要什么**：{trunc(r['needs'], 280)}")
    W(f"- **评测**：{trunc(r['evalMetric'], 160)}")
    W(f"- **难度**：{r['difficulty']}（{r['finalScore']}/5，评委分 {r['judgeScores']}，分析分 {r['extractScore']}）"
      + ("（评委分歧较大）" if r["judgeSpread"] >= 2 else ""))
    W(f"- **数据可获得性**：{trunc(r['dataObtainable'], 220)}")
    W(f"- **适合大作业**：{'✅ ' + trunc(r['suitabilityReason'], 200) if r['suitable'] else '❌ ' + trunc(r['suitabilityReason'], 200)}")
    W(f"- **摘要**：{r['summary']}")
    if r["judgeNotes"]:
        notes = " ｜ ".join(trunc(n, 100) for n in r["judgeNotes"][:2])
        W(f"- **评委备注**：{notes}")
    W("")

W("## 二、逐题详情（简单 → 困难）")
W("")
W("### 🟢 简单组（AI 可高度自主完成）")
W("")
n = 0
for r in rows:
    if r["finalScore"] >= 4:
        n += 1
        card(r, n)
W("### 🟡 中等组")
W("")
for r in rows:
    if r["finalScore"] == 3:
        n += 1
        card(r, n)
W("### 🔴 困难组")
W("")
for r in rows:
    if r["finalScore"] <= 2:
        n += 1
        card(r, n)

W("## 三、选题建议（从适合 ✅ 池子里按偏好挑）")
W("")
W("- **最稳路线（低风险首选）**：**993 城市人口分析与预测** —— 表格回归、数据量小、CPU 即可、MSE 指标明确，3 种模型（线性回归/树模型/LightGBM + 集成）轻松凑齐。")
W("- **表格 / 推荐系统**：970 游戏充值预测（多表特征工程，很练手）、311 电信套餐匹配（经典赛复现，数据需社区镜像）。")
W("- **NLP / 大模型相关**：310 汽车观点情感识别（经典 ABSA）、510 中文 NER 鲁棒性、511 人机交互 NLU、596 或 595（安全领域文本分类）。")
W("- **多模态 / CV（需要一点 GPU 更舒服）**：981 多模态情感分析（官方已提取特征）、506 违规使用手机识别（图像分类）、324/314 视频/点云分割（偏难但含金量高）。")
W("- **有算力再考虑**：980 机器翻译、979 栅格时序图预测、983 多模态发言人识别（Transformer/图网络训练）。")
W("")
W("**建议避开**：562 / 977 / 978（方案·Prompt·插件类，无模型训练，凑不齐 3 种方法）；974 / 975 / 321 / 322（图数据库、系统性能优化类，无 ML 方法）；973 / 972（Apollo 仿真 / TPU 部署，依赖已关闭或需繁琐申请的竞赛平台）。")
W("")
W("## 四、选题注意事项")
W("")
W("1. **报名截止 2026.10.11**（国庆后第一周），在课程群腾讯文档中组队报名；正式在 DataFountain 注册报名赛题可解锁数据下载。")
W("2. **数据获取是硬性前置**：标记「需报名/不可报名」的赛题，务必先确认能否下载数据再决定；「不可报名」的题数据可能已下架。")
W("3. **大作业交付**：代码（含注释 + readme）+ 报告 + 展示 PPT，打包 `2026大作业-组号-组长姓名.zip`；需标明 AI 工具使用范围；不打包数据集和 >100M 模型参数。")
W("4. **加分项**：现场 Demo、近 3 年论文新模型、自创模型、手写实现模型、≥4 种模型、额外数据集实验。")
W("5. 部分经典赛题在官方社区有**公开解法/基线**可参考（PPT 推荐入口：https://www.datafountain.cn/special/DataFountainClassicMatch ）。")

report = "\n".join(lines)
out_md = os.path.join(out_dir, "CCF_BDCI_赛题调研报告.md")
with open(out_md, "w", encoding="utf-8") as f:
    f.write(report)
print("report ->", out_md)
