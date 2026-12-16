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
                      "text": text[i].tolist(), "textClass": int(text[i].argmax())})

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
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>一句话的六种可能 · 第 6 组</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#f2f7fc;--muted:#b6c7d8;--teal:#62e1c2;--gold:#ffbd6e;--line:#30475d}
body{margin:0;color:var(--ink);background:#0e2236;font:clamp(16px,1.36vw,24px)/1.45 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1700px;width:90%;margin:auto;min-height:100svh;display:flex;flex-direction:column;justify-content:center;gap:clamp(14px,3vh,42px);padding:3vh 0}
header,nav,.controls,.mix,footer,.context{display:flex;align-items:center;justify-content:space-between;gap:1em}
header{border-bottom:1px solid var(--line);padding-bottom:1em}
header strong{letter-spacing:.05em}header strong span{color:var(--teal)}
button,input{font:inherit;cursor:pointer}
button{background:none;border:none;color:var(--muted);padding:.38em .2em;border-bottom:2px solid transparent}
button:hover,button[aria-pressed=true]{color:var(--ink);border-color:var(--teal)}
button:focus-visible,input:focus-visible{outline:3px solid var(--gold)}
h1{font-size:clamp(30px,3.4vw,67px);letter-spacing:.015em;margin:0;line-height:1.25}
.context{align-items:end}
.sub{color:var(--muted);margin:.55em 0 0}
#truth{color:var(--teal)}
#prediction{font-size:2.25em;line-height:1.2;font-weight:bold;margin-left:.3em}
#prediction[data-correct=true]{color:var(--teal)}
#prediction[data-correct=false]{color:var(--gold)}
.chart{display:grid;gap:clamp(9px,1.9vh,30px);margin:.5em 0}
.row{display:grid;align-items:center;grid-template-columns:3.2em 1fr 5em;gap:1em;font-size:1.24em;color:var(--muted)}
.track{background:#22394f;height:clamp(14px,2.5vh,34px);position:relative}
.bar{height:100%;background:currentColor;min-width:1px}
.mark{position:absolute;top:-18%;height:136%;width:2px;background:#fff;opacity:.75}
.score{text-align:right;font:600 1.1em/1.1 Consolas,monospace}
.row.actual{color:var(--teal);font-weight:bold}
.row.rival{color:var(--gold);font-weight:bold}
.controls{border-top:1px solid var(--line);padding-top:1.1em;gap:2em}
.mix{flex:1}
.mix span{min-width:6.5em;white-space:nowrap}
.mix span:last-child{text-align:right}
input{min-width:80px;width:100%;accent-color:var(--teal);height:28px}
#play{color:#0a2830;background:var(--teal);border-radius:5px;padding:.65em 1.25em;font-weight:bold;min-width:10em}
footer{font-size:.88em;color:var(--muted)}
footer span:first-child:before{content:"";display:inline-block;height:1em;width:2px;background:white;margin-right:.5em;vertical-align:middle}
@media(max-height:680px){main{gap:12px;padding:12px 0}header{padding-bottom:8px}.controls{padding-top:12px}.chart{gap:8px}.row{font-size:1.1em}h1{font-size:32px}}
@media(max-width:800px){header,.controls,.context,footer{flex-direction:column;align-items:stretch;gap:.5em}nav{gap:0}.mix{gap:.25em;font-size:14px}.row{gap:.3em;font-size:1em}#prediction{font-size:1.5em}.mix span{min-width:auto}footer{font-size:13px}}
</style>
<main>
<header><strong><span>第 6 组</span>　多模态会话情感分析</strong><nav aria-label="验证样例" id="examples"></nav></header>
<div class="context"><div><h1>加上文本，判断会变吗？</h1>
<p class="sub"><span id="sample"></span>　真实标签 <b id="truth"></b>　文本模型首选 <b id="text"></b></p></div>
<div>当前预测 <span id="prediction"></span></div></div>
<div class="chart" id="chart"></div>
<div class="controls">
<label class="mix"><span>融合网络 <b id="network"></b></span><input type="range" min="0" max="100" step="1" value="0" id="weight" aria-label="文本模型权重，百分比"><span>文本 <b id="ratio"></b></span></label>
<button id="play">演示 0% → 20%</button>
</div>
<footer><span>白线标出融合网络原始概率，条长表示加权概率（0–100%）</span><span>空格重播　R 复位　数字键 1–3 切换样例</span></footer>
</main>
<script>
const data = __CASES__;
const labels = ['高兴','悲伤','中性','愤怒','兴奋','沮丧'];
const $ = id => document.getElementById(id);
const best = p => p.indexOf(Math.max(...p));
let sample, frame;
const rows = labels.map(name => {
  const row = document.createElement('div');
  row.innerHTML = '<span>'+name+'</span><div class="track"><div class="bar"></div><i class="mark"></i></div><span class="score"></span>';
  $('chart').append(row);
  return row;
});
function update(percent) {
  const w = percent / 100;
  const p = sample.fusion.map((v,i) => v*(1-w)+sample.text[i]*w);
  const winner = best(p);
  $('network').textContent = (100-percent)+'%';
  $('ratio').textContent = percent+'%';
  $('weight').value = percent;
  $('prediction').textContent = labels[winner];
  $('prediction').dataset.correct = winner === sample.label;
  rows.forEach((row,i) => {
    row.className = 'row'+(i===sample.label?' actual':i===winner || i===best(sample.fusion)?' rival':'');
    row.querySelector('.bar').style.width = p[i]*100+'%';
    row.querySelector('.score').textContent = (p[i]*100).toFixed(1)+'%';
  });
}
function select(index) {
  cancelAnimationFrame(frame);
  sample = data[index];
  $('sample').textContent = sample.dialogue+' 第 '+sample.turn+' 句';
  $('truth').textContent = labels[sample.label];
  $('text').textContent = labels[sample.textClass];
  rows.forEach((row,i) => row.querySelector('.mark').style.left = sample.fusion[i]*100+'%');
  Array.from($('examples').children).forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
  update(0);
}
function replay(){
  cancelAnimationFrame(frame);
  update(0);
  if(matchMedia('(prefers-reduced-motion: reduce)').matches){update(20);return;}
  const start = performance.now();
  function tick(now){
    const progress = Math.max(0,Math.min(1,(now-start-500)/2400));
    update(Math.round(progress*20));
    if(progress<1) frame = requestAnimationFrame(tick);
  }
  frame = requestAnimationFrame(tick);
}
data.forEach((item,i)=>{
  const button=document.createElement('button');
  button.textContent=(i+1)+'　'+item.title;
  button.onclick=()=>select(i);
  $('examples').append(button);
});
$('weight').oninput = e => {cancelAnimationFrame(frame);update(Number(e.target.value));};
$('play').onclick = replay;
document.addEventListener('keydown',e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.repeat)return;
  if(e.code==='Space'){e.preventDefault();replay();}
  if(e.key.toLowerCase()==='r')select(0);
  if(/^[123]$/.test(e.key))select(Number(e.key)-1);
});
select(0);
</script>
</html>'''


if __name__ == "__main__":
    main()
