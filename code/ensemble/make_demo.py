"""从已验收的验证概率生成可离线打开的三例对照演示。"""

import json

import numpy as np

from finalize import ROOT, project_data, read_probs
from common.data_utils import flatten_dialogs


LABELS = ["高兴", "悲伤", "中性", "愤怒", "兴奋", "沮丧"]


def main():
    raw, _, val_dialogs, _ = project_data()
    val = flatten_dialogs(raw, val_dialogs)
    labels = val["y"]
    fusion = read_probs("fusion_val_probs", val["ids"])
    text = read_probs("text_reproduced_val_probs", val["ids"])
    vote = read_probs("ensemble_val_probs", val["ids"])
    row = np.arange(len(labels))
    before, after = fusion.argmax(1), vote.argmax(1)
    # 优先演示置信度变化明显的真实例子，再展示一致和共同漏判各一例。
    cases = []
    for title, mask, order_by in (
        ("投票纠正", (before != labels) & (after == labels), vote[row, labels] - fusion[row, labels]),
        ("两路一致", (before == labels) & (after == labels) & (text.argmax(1) == labels), vote[row, labels]),
        ("仍然混淆", (before == after) & (after != labels) & (labels == 3) & (after == 5), vote[row, after]),
    ):
        eligible = np.flatnonzero(mask)
        if not len(eligible):
            continue
        i = int(eligible[order_by[eligible].argmax()])
        dialogue = val["dialog"][i]
        turn = val["dialog"][:i + 1].count(dialogue)
        cases.append({"title": title, "dialogue": dialogue, "turn": turn,
                      "label": int(labels[i]), "fusion": fusion[i].tolist(), "vote": vote[i].tolist(),
                      "textClass": int(text[i].argmax())})

    out = ROOT / "demo" / "最终结果演示.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(HTML.replace("__CASES__", json.dumps(cases, ensure_ascii=False)), encoding="utf-8")
    for case in cases:
        winner = int(np.argmax(case["fusion"]))
        chosen = int(np.argmax(case["vote"]))
        print(case["title"], case["dialogue"], case["turn"], f"真实={LABELS[case['label']]}",
              f"GCAF={LABELS[winner]} {case['fusion'][winner]:.1%}",
              f"投票={LABELS[chosen]} {case['vote'][chosen]:.1%}")


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>验证样例对照 · 多模态会话情感分析</title>
<style>
:root { color-scheme: light; --ink: #102840; --muted: #4e687a; --line: #cbdbdf; --base: #527791; --vote: #006c64; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Microsoft YaHei', 'Noto Sans SC', sans-serif; background: #f4f8f7; color: var(--ink); }
header { background: #102840; color: #fff; padding: 36px max(24px, calc((100vw - 1100px)/2)); }
header p { margin: 0 0 12px; color: #c2dddf; line-height: 1.7; }
h1 { margin: 0; font-size: clamp(28px, 4vw, 44px); }
h2 { margin: 0 0 6px; font-size: 25px; }
main { max-width: 1148px; padding: 26px 24px 32px; margin: auto; }
nav { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 26px; }
button { font: inherit; font-weight: 650; cursor: pointer; border: 1px solid var(--line); padding: 9px 15px; background: white; color: var(--ink); border-radius: 4px; }
button[aria-pressed=true] { background: var(--ink); color: white; border-color: var(--ink); }
button:focus-visible { outline: 3px solid #dc861c; outline-offset: 2px; }
.case-meta { margin: 0 0 24px; color: var(--muted); }
.columns { display: grid; grid-template-columns: 1fr 1fr; gap: 28px; }
section { border-top: 3px solid var(--line); padding-top: 18px; }
.model-detail { color: var(--muted); margin: 0 0 14px; }
.row { display: grid; grid-template-columns: 56px 1fr 62px; align-items: center; gap: 10px; margin: 10px 0; }
.track { height: 16px; background: #e0e9e9; }
.track span { display: block; height: 100%; background: var(--base); }
#vote .track span { background: var(--vote); }
.top { font-weight: 750; }
.score { text-align: right; font-variant-numeric: tabular-nums; }
footer { font-size: 14px; color: var(--muted); padding-top: 24px; }
@media (max-width: 680px) { .columns { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header><p>CCF BDCI 981　会话情感六分类</p><h1>同一句话，两种预测</h1></header>
<main>
<nav aria-label="选择验证样例" id="examples"></nav>
<p class="case-meta" id="case" aria-live="polite"></p>
<div class="columns">
  <section id="fusion" aria-label="GCAF-Net 的概率"></section>
  <section id="vote" aria-label="融合投票的概率"></section>
</div>
<footer>样例来自 24 个验证对话。内容为标签与模型输出，条长按 0% 至 100% 绘制。</footer>
</main>
<script>
const labels = ['高兴', '悲伤', '中性', '愤怒', '兴奋', '沮丧'];
const data = __CASES__;
const best = (probs) => probs.indexOf(Math.max(...probs));
const percent = (p) => `${(p * 100).toFixed(1)}%`;
const nav = document.getElementById('examples');
function draw(id, title, probs) {
  const winner = best(probs);
  const rows = probs.map((p, i) => `<div class="row${i === winner ? ' top' : ''}">
    <span>${labels[i]}</span><span class="track" aria-hidden="true"><span style="width:${p * 100}%"></span></span>
    <span class="score">${percent(p)}</span></div>`).join('');
  document.getElementById(id).innerHTML = `<h2>${title}</h2><p class="model-detail">预测为 ${labels[winner]}</p>${rows}`;
}
function select(i) {
  const example = data[i];
  document.getElementById('case').textContent = `${example.dialogue} 第 ${example.turn} 句　真实标签 ${labels[example.label]}　文本模型预测 ${labels[example.textClass]}`;
  draw('fusion', 'GCAF-Net', example.fusion);
  draw('vote', 'GCAF-Net 80% + 文本 20%', example.vote);
  Array.from(nav.children).forEach((button, index) => button.setAttribute('aria-pressed', String(index === i)));
}
data.forEach((example, i) => {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = example.title;
  button.addEventListener('click', () => select(i));
  nav.appendChild(button);
});
select(0);
</script>
</body>
</html>'''


if __name__ == "__main__":
    main()
