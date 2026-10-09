# -*- coding: utf-8 -*-
"""将 playwright snapshot YAML 清洗为紧凑纯文本"""
import os
import re
import glob

src_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\赛题调研\赛题详情"
out_dir = r"C:\Users\15861\Desktop\大三上作业\机器学习导论大作业\赛题调研\赛题详情_文本"
os.makedirs(out_dir, exist_ok=True)

NOISE_EXACT = {
    "首页", "竞赛", "实训", "社区", "数据集", "活动", "我要办赛", "中文", "工作台",
    "登录", "注册", "关注我们", "联系我们", "意见反馈", "产品与服务", "关于我们",
    "商务合作", "合作伙伴", "案例学习", "参与竞赛", "海量数据集", "社区交流",
    "关于DF", "隐私协议", "服务协议", "常见问题", "办赛咨询微信", "官方公众号",
    "选手交流群", "揭榜挂帅", "全部比赛", "大奖赛", "经典赛", "训练赛",
    "请输入赛题名称搜索...", "状态：", "全部", "可报名", "已报名", "不可报名",
    "类别：", "智能算法", "方案应用", "技术：", "数据挖掘",
    "自然语言处理", "计算机视觉", "AI其他", "更多筛选",
    "推荐学习", "热门文章", "开赛", "结束",
    "组委会", "赞助单位", "合作媒体", "支持单位",
}

NEISE_RE = re.compile(
    r'^(京ICP备|京公网安备|Copyright|商务经理|邮箱 ?：|咨询电话|'
    r'大赛介绍|赛题任务|数据说明|提交要求|评测标准|常见问题说明|公平竞技|'
    r'赛题介绍|赛题合作|赛程规划|奖项设置|交流社群|参赛规则|组织结构)$'
)

# 页面内锚点导航（这些是每个页面都有的目录项，跳过）
ANCHOR_SET = {
    "大赛介绍", "赛题任务", "数据说明", "提交要求", "评测标准", "常见问题说明",
    "公平竞技", "赛题介绍", "赛题合作", "赛程规划", "奖项设置", "交流社群",
    "参赛规则", "组织结构",
}

def clean_file(path):
    raw = open(path, encoding="utf-8").read()
    lines = raw.splitlines()
    out = []
    prev = None
    for line in lines:
        s = line.rstrip()
        if not s.strip():
            continue
        content = None
        m = re.match(r'^[\s\-]*(?:[^:]*?):\s*(.+)$', s)
        if m:
            content = m.group(1).strip()
        else:
            m2 = re.search(r'"([^"]+)"', s)
            if m2:
                content = m2.group(1).strip()
        if not content:
            continue
        content = re.sub(r'\s*\[(?:ref|level|cursor|active|disabled|checked|pressed|expanded|box)=.*?\]\s*', ' ', content)
        content = re.sub(r'\s+', ' ', content).strip()
        if not content or content in NOISE_EXACT or content in ANCHOR_SET:
            continue
        if content.startswith("http") or content.startswith("/url") or content.startswith("/"):
            continue
        if content == "可报名经典赛" or content.startswith("报名经典赛"):
            continue
        if len(content) < 3:
            continue
        if content == prev:
            continue
        out.append(content)
        prev = content
    return out

count = 0
for path in sorted(glob.glob(os.path.join(src_dir, "*.yml"))):
    fname = os.path.splitext(os.path.basename(path))[0]
    texts = clean_file(path)
    out_path = os.path.join(out_dir, fname + ".txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(texts))
    count += 1

print("cleaned", count, "files ->", out_dir)
