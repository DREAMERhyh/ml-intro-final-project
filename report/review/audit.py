"""从本地预测重新计算报告的补充统计，不训练、不写文件。"""
from collections import defaultdict
import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix as cm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/ensemble"))
from finalize import project_data
from common.data_utils import flatten_dialogs

raw, train, valid, _ = project_data()
cache = ROOT/"data/report_review_cache"
rep = json.loads((HERE/"replication.json").read_text())
official = raw["train_ids"]
gold = raw["label"]


def score(c):
    n = c.sum(1)
    return np.sum(n * 2 * np.diag(c) / (n+c.sum(0))) / n.sum()


def matrix(y, prob):
    assert np.isfinite(prob).all() and np.allclose(prob.sum(1), 1)
    return cm(y, prob.argmax(1), labels=np.arange(6))


by_dialog = {}
for row in rep["folds"]:
    z = np.load(cache / f"fold{row['fold']}.npz")
    fit, stop, hold = [list(z[k]) for k in ("fit", "stop", "hold")]
    assert len(fit+stop+hold) == len(set(fit+stop+hold)) == 120
    assert set(fit+stop+hold) == set(official) and not set(hold).intersection(by_dialog)
    y = np.concatenate([gold[d] for d in hold])
    net = z["network"].mean(0).astype(float)
    text = z["text"]
    probs = [text, net, .8*net+.2*text]
    for name,p in zip(["text","net","vote"],probs):
        assert abs(score(matrix(y,p))-row[name]) < 1e-12
    start = 0
    for d in hold:
        sl = slice(start,start+len(gold[d]))
        by_dialog[d] = np.stack([matrix(y[sl],p[sl]) for p in probs])
        start = sl.stop
    assert start == row["rows"]
mats = np.stack([by_dialog[d] for d in official])
scores = [score(c) for c in mats.sum(0)]
assert np.allclose(scores,[rep["pooled"][k] for k in ["text","net","vote"]],rtol=0,atol=1e-12)
rng = np.random.default_rng(42)
deltas = []
for i in range(1000):
    _,a,b = mats[rng.integers(120,size=120)].sum(0)
    deltas.append(score(b)-score(a))
ci = np.quantile(deltas,[.025,.975])
assert np.allclose(ci,rep["pooled"]["interval"],rtol=0,atol=1e-12)
print("五折",scores,ci)

t,v = [flatten_dialogs(raw,g) for g in (train,valid)]
y = v["y"]
for k in ("TA","TAV"):
    p = np.load(cache/f"{k}.npy")
    assert np.allclose([score(matrix(y,q)) for q in p],rep["visual"][k]["scores"])
    assert np.isclose(score(matrix(y,p.mean(0))),rep["visual"][k]["ensemble"])
d = np.subtract(rep["visual"]["TAV"]["scores"],rep["visual"]["TA"]["scores"])
print("视觉配对",d,d.mean(),rep["visual"]["TAV"]["ensemble"]-rep["visual"]["TA"]["ensemble"])
for b in [t,v]:
    g = defaultdict(list)
    for row,label in zip(b["text"],b["y"]):
        g[row.tobytes()].append(label)
    mixed = [a for a in g.values() if len(set(a))>1]
    print("同向量多标签",len(mixed),sum(map(len,mixed)),sum(len(a)-max(np.bincount(a)) for a in mixed))
def read(k):
    frame = pd.read_csv(ROOT/f"predictions/{k}_val_probs.csv")
    assert frame.id.tolist()==v["ids"]
    return frame.iloc[:,1:].to_numpy()
f,tprob,e = [read(k) for k in ["fusion","text_reproduced","ensemble"]]
assert np.allclose(.8*f+.2*tprob,e)
before,tx,after = (p.argmax(1) for p in [f,tprob,e])
gap = np.sort(f)[:,-1]-np.sort(f)[:,-2]
print("改判与可改变数",sum(before!=after),sum(gap<=.25))
for a in (True,False):
    for b in (True,False):
        m = ((before==y)==a)&((tx==y)==b)
        print(a,b,m.sum(),sum(m&(after==y)),sum(m&(after!=before)))
for w in (0,.1,.2,.25,.3,.5):
    print("文本权重",w,score(matrix(y,(1-w)*f+w*tprob)))
seen=set(map(bytes,t["text"]))
matched=np.array([bytes(z) in seen for z in v["text"]])
for m in (matched,~matched):
    print("子组",m.sum(),sum(m&(y==after)&(y!=before)),sum(m&(y!=after)&(y==before)))
for dlg,n in (("dialog_70",21),("dialog_45",23)):
    i=v["dialog"].index(dlg)+n-1
    print(dlg,n,y[i],np.round([f[i],tprob[i],e[i]],5))
print("最终矩阵",matrix(y,e))
