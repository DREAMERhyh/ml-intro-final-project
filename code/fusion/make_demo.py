# -*- coding: utf-8 -*-
"""生成自包含 HTML 演示页：GCAF-Net「情绪对话浏览器」

打开 demo/情绪对话浏览器.html 即可（无需服务器/环境）：
- 左侧切换对话（验证集 24 个对话）
- 每句展示：预测情绪 + 六类概率条 + 三模态注意力 + 真实标签对比（不符标红）
"""
import os
import sys
import json

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from common.data_utils import load_raw, load_split  # noqa: E402
from fusion.gcaf_model import DialogData, build_scalers, predict, GCAFNet  # noqa: E402

LABELS = ["happy", "sad", "neutral", "angry", "excited", "frustrated"]
EMOJI = ["😄", "😢", "😐", "😠", "🤩", "😤"]
COLORS = ["#4C9FEF", "#F5A623", "#7ED321", "#E24A4A", "#9B59B6", "#8B6E4E"]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_raw()
    tr_d, va_d = load_split()
    scalers = build_scalers(raw, tr_d)
    val_ds = DialogData(va_d, raw, scalers, device)

    model = GCAFNet().to(device)
    model.load_state_dict(torch.load(os.path.join(ROOT, "code", "fusion", "gcaf_seed42.pt"),
                                     map_location=device))
    probs, ids, alpha = predict(model, val_ds, device=device)

    # 按对话组织
    pos = 0
    dialogs = []
    for d in va_d:
        n = len(raw["ids"][d])
        utts = []
        for i in range(pos, pos + n):
            t = int(raw["label"][d][i - pos])
            p = int(probs[i].argmax())
            utts.append({
                "sid": ids[i],
                "probs": [round(float(x), 3) for x in probs[i]],
                "alpha": [round(float(x), 3) for x in alpha[i]],
                "true": t, "pred": p,
            })
        acc = sum(1 for u in utts if u["true"] == u["pred"]) / n
        dialogs.append({"id": d, "n": n, "acc": round(acc, 3), "utts": utts})
        pos += n
    print(f"导出 {len(dialogs)} 个对话，{pos} 句")

    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(
        {"labels": LABELS, "emoji": EMOJI, "colors": COLORS, "dialogs": dialogs},
        ensure_ascii=False))
    out_dir = os.path.join(ROOT, "demo")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "情绪对话浏览器.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("已生成:", out, f"({os.path.getsize(out)//1024} KB)")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<link rel="icon" href="data:,">
<title>GCAF-Net 情绪对话浏览器 · 机器学习导论大作业</title>
<style>
  :root { --bg:#f7f8fa; --card:#fff; --line:#e6e8ee; --text:#2b2f36; --muted:#8a92a4; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family: "Microsoft YaHei", system-ui, sans-serif; background:var(--bg); color:var(--text); }
  header { padding:16px 24px; background:var(--card); border-bottom:1px solid var(--line); position:sticky; top:0; z-index:10; }
  header h1 { font-size:17px; } header p { color:var(--muted); font-size:13px; margin-top:4px; }
  .wrap { display:flex; gap:16px; padding:16px 24px; max-width:1280px; margin:0 auto; }
  .side { width:220px; flex:none; }
  .side button { display:block; width:100%; text-align:left; margin-bottom:6px; padding:8px 10px;
    border:1px solid var(--line); border-radius:8px; background:var(--card); cursor:pointer; font-size:13px; }
  .side button.on { border-color:#4C9FEF; background:#eef6ff; font-weight:600; }
  .side button small { color:var(--muted); }
  .main { flex:1; min-width:0; }
  .stat { display:flex; gap:18px; margin-bottom:10px; font-size:13.5px; color:var(--muted);}
  .stat b { color:var(--text); }
  .utt { display:flex; align-items:center; gap:10px; padding:7px 12px; background:var(--card);
    border:1px solid var(--line); border-radius:9px; margin-bottom:6px; }
  .utt.wrong { border-color:#E24A4A; background:#fff6f6; }
  .sid { width:210px; flex:none; font-family:Consolas,monospace; font-size:11.5px; color:var(--muted);
    overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .badge { flex:none; width:96px; text-align:center; font-size:12.5px; padding:3px 0; border-radius:6px; color:#fff; }
  .bar { flex:1; height:16px; border-radius:8px; overflow:hidden; display:flex; min-width:120px; }
  .bar div { height:100%; }
  .alpha { flex:none; display:flex; gap:2px; align-items:flex-end; height:22px; width:56px; }
  .alpha div { width:16px; background:#c9d4e8; border-radius:3px 3px 0 0; position:relative; }
  .alpha span { position:absolute; top:-1px; left:0; right:0; text-align:center; font-size:9px; color:#5a6b8c; }
  .truth { flex:none; font-size:11.5px; color:var(--muted); width:70px; text-align:right; }
  .legend { font-size:12px; color:var(--muted); margin-top:10px; display:flex; gap:14px; flex-wrap:wrap; }
  .legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:4px; vertical-align:middle;}
</style>
</head>
<body>
<header>
  <h1>🎭 GCAF-Net 情绪对话浏览器</h1>
  <p>多模态会话情感分析（CCF BDCI · IEMOCAP）· 机器学习导论大作业 · 左栏切换对话，<span style="color:#E24A4A">红框</span>=预测与真实不符<br>
  <span style="font-size:12px">当前展示：<b>seed 42 单模型</b>（val Weight-F1 71.1%；5-seed 集成版为 72.4%）· 模态注意力均值：文本 0.15 / 音频 0.52 / 视觉 0.33</span></p>
</header>
<div class="wrap">
  <div class="side" id="side"></div>
  <div class="main">
    <div class="stat" id="stat"></div>
    <div id="utts"></div>
    <div class="legend">
      <span>预测情绪：</span><span id="legendBadges"></span>
      <span style="margin-left:12px">模态注意力：</span>
      <span>柱高 = 文本/音频/视觉 权重（悬停看数值）</span>
    </div>
  </div>
</div>
<script>
const D = __DATA__;
const side = document.getElementById('side');
const utts = document.getElementById('utts');
const stat = document.getElementById('stat');
let cur = 0;
D.dialogs.forEach((d, i) => {
  const b = document.createElement('button');
  b.innerHTML = d.id + ' <small>(' + d.n + '句 · 准确率 ' + (d.acc*100).toFixed(0) + '%)</small>';
  b.onclick = () => { cur = i; render(); };
  b.id = 'btn' + i;
  side.appendChild(b);
});
const lbadges = document.getElementById('legendBadges');
D.labels.forEach((l, i) => {
  lbadges.innerHTML += '<span class="badge" style="background:' + D.colors[i] + ';margin-right:4px">' +
    D.emoji[i] + ' ' + l + '</span>';
});
function render() {
  document.querySelectorAll('.side button').forEach(b => b.classList.remove('on'));
  document.getElementById('btn' + cur).classList.add('on');
  const d = D.dialogs[cur];
  stat.innerHTML = '<span>对话 <b>' + d.id + '</b></span><span>句数 <b>' + d.n +
    '</b></span><span>准确率 <b>' + (d.acc*100).toFixed(1) + '%</b></span><span>（验证集，真实标签可见）</span>';
  utts.innerHTML = '';
  d.utts.forEach(u => {
    const row = document.createElement('div');
    row.className = 'utt' + (u.pred === u.true ? '' : ' wrong');
    let bar = '<div class="bar">';
    u.probs.forEach((p, k) => { bar += '<div style="width:' + (p*100) + '%;background:' + D.colors[k] +
      '" title="' + D.labels[k] + ' ' + (p*100).toFixed(1) + '%"></div>'; });
    bar += '</div>';
    let al = '<div class="alpha" title="文本/音频/视觉">';
    u.alpha.forEach((a, k) => { al += '<div style="height:' + Math.round(a*22) + 'px" title="' +
      ['文本','音频','视觉'][k] + ' ' + a + '"><span>' + Math.round(a*100) + '</span></div>'; });
    al += '</div>';
    row.innerHTML = '<span class="sid" title="' + u.sid + '">' + u.sid + '</span>' +
      '<span class="badge" style="background:' + D.colors[u.pred] + '">' + D.emoji[u.pred] + ' ' + D.labels[u.pred] + '</span>' +
      bar + al +
      '<span class="truth">真实 ' + D.emoji[u.true] + ' ' + (u.pred === u.true ? '✓' : D.labels[u.true]) + '</span>';
    utts.appendChild(row);
  });
}
render();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
