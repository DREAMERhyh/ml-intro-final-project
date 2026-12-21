"""重建全部数据图。依赖仓库记录、官方训练数据和 replication.json。"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/ensemble"))
from finalize import project_data

INK, GRAY, LINE = "#192F43", "#516475", "#DCE3E9"
BLUE, ORANGE, PURPLE, GREEN = "#006BA5", "#BF510C", "#8B5696", "#007666"
mpl.rcParams.update({"font.family": ["DejaVu Sans", "Microsoft YaHei"], "font.size": 8.4,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": LINE, "xtick.color": GRAY, "ytick.color": INK, "axes.linewidth": .7,
    "ytick.major.size": 0, "xtick.major.size": 2, "legend.frameon": False})
NAMES = ["高兴", "悲伤", "中性", "愤怒", "兴奋", "沮丧"]


def load(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"))


def save(fig, name):
    fig.savefig(HERE/(name+".pdf"), bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


def panel(ax, title, rows, bounds, ticks):
    ax.set_title(title, loc="left", pad=8, fontsize=9.2)
    ax.set(xlim=bounds, xticks=ticks, yticks=np.arange(len(rows)), yticklabels=rows,
           ylim=(len(rows)-.5, -.5))
    ax.grid(axis="x", color=LINE, lw=.55)
    ax.set_axisbelow(True)


def data_plot():
    raw, tr, va, _ = project_data()
    stats = []
    for ds in (tr, va):
        counts = np.stack([np.bincount(raw["label"][d], minlength=6) for d in ds])
        n = counts.sum(1)
        pairs = (n-1).sum()
        match = sum((np.diff(raw["label"][d]) == 0).sum() for d in ds)
        null = ((counts*(counts-1)).sum(1)/n).sum()
        stats.append((counts.sum(0)/n.sum(), [null/pairs, match/pairs]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.25, 1.65), gridspec_kw={"wspace": .38})
    panel(a, "(a)  各类句子占比", NAMES, (0, .305), [0, .1, .2, .3])
    panel(b, "(b)  段内相邻两句的标签一致率", ["训练", "验证"], (.36,.71), [.4,.5,.6,.7])
    for ax in (a,b):
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    for i, (l, r) in enumerate(zip(stats[0][0], stats[1][0])):
        a.plot([l,r],[i-.15,i+.15], color="#94A8B6", lw=1)
        a.plot(l,i-.15,"o",mfc="white",mec=INK,ms=4,label="训练" if i==0 else None)
        a.plot(r,i+.15,"D",color=GREEN,ms=3.7,label="验证" if i==0 else None)
    for i, (_, (l,r)) in enumerate(stats):
        b.plot([l,r],[i,i], color="#94A8B6", lw=1.6)
        for x, marker, color, label in [(l,"o",INK,"随机排列期望"),(r,"D",GREEN,"实际顺序")]:
            b.plot(x,i,marker,mec=color,mfc="white" if marker=="o" else color,ms=5,label=label if i==0 else None)
            b.text(x,i-.18,f"{x:.1%}",ha="center",va="bottom",fontsize=8)
    for ax in (a,b):
        ax.legend(ncol=2, loc="upper center",bbox_to_anchor=(.5,-.19),handlelength=1, columnspacing=1)
    save(fig,"data")


def context():
    def entry(file, prefix, col):
        rows = (ROOT/"experiments"/file).read_text(encoding="utf8").splitlines()
        row, = [line for line in rows if line.startswith("| "+prefix+" |")]
        return float(row.split("|")[col])
    audio = [entry("audio_扩展实验.md", "逻辑回归（"+s+", C=0.001）",4)
             for s in ["单句","单句 + 邻句均值","单句 + 邻句均值 + 说话人中心化"]]
    text = [entry("text_优化记录.md", "当前句+邻句均值 | 逻辑回归 | C=0.001",4),
            entry("text_二轮优化记录.md", "当前句+邻句均值+对话中心化 | 0.001 | 0.0",4)]
    tree = load("experiments/context_tree_comparison.json")
    fig, ax = plt.subplots(figsize=(6.18,1.38))
    rows = [("音频 LR　加入邻句",audio[0],audio[1],ORANGE),
            ("音频 LR　再加说话人偏差",audio[1],audio[2],ORANGE),
            ("文本 LR　加入对话偏差",*text,BLUE),
            ("三模态树　加入邻句",tree["concat"],tree["concat_with_adjacent_mean"],INK)]
    panel(ax,"固定验证集加权 F1", [x[0] for x in rows],(.388,.757),np.arange(.4,.751,.05))
    for i,(_,l,r,col) in enumerate(rows):
        ax.plot([l,r],[i,i],lw=1.6,color=col)
        for x,side,fmt in [(l,-1,"o"),(r,1,"D")]:
            ax.plot(x,i,fmt,ms=5,mfc="white" if side==-1 else col,mec=col,mew=1.15)
            ax.text(x+side*.008,i,f"{x:.4f}",ha="right" if side==-1 else "left",
                    va="center",fontsize=9,bbox=dict(facecolor="white",edgecolor="none",pad=.3))
    save(fig,"context")


def ablate(rep):
    m = load("code/fusion/results_gcaf_matrix.json")
    v = rep["visual"]
    fig = plt.figure(figsize=(6.3,3.98))
    a,b,c = [fig.add_axes(bbox) for bbox in [(.14,.595,.325,.36),(.627,.595,.36,.36),(.14,.059,.455,.334)]]
    panel(a,"(a)  组件改动　ΔF1",["无对话分支","无自注意力","改为均值","无辅助头"],(-.054,.003),[-.05,-.025,0])
    a.axvline(0,color=GRAY,lw=.8)
    for j,k in enumerate(["no_context","no_attn","no_gate","no_aux"]):
        x=m[k]-m["full"]
        a.plot([x,0],[j,j],color=GRAY,lw=1.25)
        a.plot(x,j,"o",ms=4,color=INK)
        a.text(x+(.003 if j==0 else -.003),j-.20,f"{x:+.4f}",ha="left" if j==0 else "right",
               va="center",bbox=dict(facecolor="white",edgecolor="none",pad=.25),fontsize=8.6)
    panel(b,"(b)  模态组合　加权 F1",["T+A+V","T+A","T+V","T","A+V","A","V"],(.42,.84),[.45,.55,.65,.75])
    for j,k in enumerate(["full","mod_t+a","mod_t+v","mod_text_only","mod_a+v","mod_audio_only","mod_visual_only"]):
        x=m[k]
        b.plot(x,j,"o",ms=3.9,color=INK)
        b.text(.835,j,f"{x:.4f}",va="center",ha="right",fontsize=8.6)
    names=[f"种子 {s}" for s in rep["seeds"]]+["概率平均"]
    panel(c,"(c)  加入视觉的配对差值　ΔF1",names,(-.010,.010),[-.01,-.005,0,.005,.01])
    c.axvline(0,color=GRAY,lw=.85)
    c.axhline(4.5,color=LINE,lw=.8)
    ticks=[1.245,1.615,1.995]
    for x,name in zip(ticks,["T+A","T+A+V","ΔF1"]):
        c.text(x,1.085,name,transform=c.transAxes,ha="right",fontsize=9.2)
    for i,(ta,tav) in enumerate(zip(v["TA"]["scores"]+[v["TA"]["ensemble"]],
                                    v["TAV"]["scores"]+[v["TAV"]["ensemble"]])):
        delta=tav-ta
        color=INK if i==5 else PURPLE
        c.plot([0,delta],[i,i],lw=1.4,color=color)
        c.plot(delta,i,"D" if i==5 else "o",ms=4.4,color=color)
        for x,label in zip(ticks,[f"{ta:.4f}",f"{tav:.4f}",f"{delta:+.4f}"]):
            c.text(x,i,label,ha="right",va="center",transform=c.get_yaxis_transform(),
                   fontsize=8.9,weight="bold" if i==5 else "normal",color=color if x==ticks[-1] else INK)
    save(fig,"ablation")


def grouped(rep):
    fig,(a,b)=plt.subplots(1,2,figsize=(6.15,1.95),gridspec_kw={"wspace":.43})
    panel(a,"(a)  训练集内三折 · 96 段",["第 1 折","第 2 折","第 3 折","合并"],(-.012,.038),[-.01,0,.01,.02,.03])
    panel(b,"(b)  全量五折 · 120 段",[f"第 {i} 折" for i in range(1,6)]+["合并"],(-.012,.038),[-.01,0,.01,.02,.03])
    old=load("experiments/ensemble_grouped.json")
    for ax,rows,delta,ci in [(a,old["folds"],old["pooled_delta"],old["paired_dialogue_bootstrap_95"]),
                            (b,rep["folds"],rep["pooled"]["delta"],rep["pooled"]["interval"])]:
        ax.axvline(0,lw=.9,color=GRAY)
        n=len(rows)
        ax.axhline(n-.5,color=LINE,lw=.8)
        for i,row in enumerate(rows):
            x=row["delta"]
            ax.plot(x,i,"o",ms=4.5,mfc="white",mec=GREEN,mew=1.25)
            ax.text(x+.002,i,f"{x:+.4f}",va="center",fontsize=8)
        ax.plot(ci,[n,n],color=GREEN,lw=1.55)
        ax.plot(delta,n,"D",ms=5,color=GREEN)
        ax.text(ci[1]+.002,n,f"{delta:+.4f}",va="center",fontsize=8)
    save(fig,"folds")


def errors():
    j=load("experiments/final_results.json")["validation"]
    m=np.array(j["ensemble"]["confusion"])
    r=m/m.sum(1,keepdims=True)
    fig,(a,b)=plt.subplots(1,2,figsize=(6.2,2.27),gridspec_kw={"wspace":.27,"width_ratios":[1.45,1]})
    a.pcolormesh(np.arange(7)-.5,np.arange(7)-.5,r,vmin=0,vmax=1,
                 cmap=mpl.colors.LinearSegmentedColormap.from_list("cm",["#F3F6F9","#80B7CD","#123F62"]))
    a.invert_yaxis()
    a.set(xticks=range(6),xticklabels=NAMES,yticks=range(6),yticklabels=[f"{s}  {n}" for s,n in zip(NAMES,m.sum(1))])
    a.set_title("(a)  真值及句数 ↓     预测类别 →",fontsize=9,loc="left",pad=8)
    for y,x in np.ndindex(m.shape):
        a.text(x,y,f"{100*r[y,x]:.1f}" if m[y,x] else "·",va="center",ha="center",
               fontsize=8.3,color="white" if r[y,x]>.56 else INK)
    panel(b,"(b)  各类 F1 的变化",[""]*6,(-.011,.053),[0,.02,.04])
    b.axvline(0,color=GRAY,lw=.8)
    for i,x in enumerate(np.subtract(j["ensemble"]["per_class_f1"],j["fusion"]["per_class_f1"])):
        b.plot([0,x],[i,i],color=GREEN,lw=1.25)
        b.plot(x,i,"D",ms=4,color=GREEN)
        b.text(max(0,x)+.003,i,f"{x:+.4f}",va="center",fontsize=8.1)
    save(fig,"errors")


if __name__=="__main__":
    rep=load("report/review/replication.json")
    data_plot()
    context()
    ablate(rep)
    grouped(rep)
    errors()

