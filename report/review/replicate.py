"""按 paper/discussion-notes.md 的方案复核。只写独立的本地缓存和汇总。"""
import json
from pathlib import Path
import sys
import time

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code/ensemble"))
from finalize import fit_text, project_data, text_features, vote
from common.data_utils import flatten_dialogs
from eval_weight_f1 import weight_f1
from fusion.finalize_gcaf import SEEDS
from fusion.gcaf_model import DialogData, build_scalers, predict, train_gcaf
from validate_grouped import paired_interval


def network(raw, fit, stop, hold, device, modalities, name):
    scaler = build_scalers(raw, fit)
    train, valid = [DialogData(ds, raw, scaler, device) for ds in (fit, stop)]
    target = DialogData(hold, raw, scaler, device, with_label=False)
    labels = [np.concatenate([raw["label"][d] for d in ds]) for ds in (fit, stop)]
    ids = [s for d in hold for s in raw["ids"][d]]
    probs, epochs = [], []
    for seed in SEEDS:
        model, _, history = train_gcaf(train, valid, *labels, device=device, seed=seed,
                                       model_kwargs={"use_modalities": modalities}, tag=name)
        p, order, _ = predict(model, target, device=device)
        assert ids == order and np.allclose(p.sum(1), 1)
        probs.append(p)
        epochs.append(max(history, key=lambda h: h["val_f1"])["epoch"])
    return np.stack(probs), epochs


def main():
    start = time.monotonic()
    raw, train, valid, _ = project_data()
    cache = ROOT / "data/report_review_cache"
    cache.mkdir(exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = dict(seeds=SEEDS, sklearn=sklearn.__version__, torch=torch.__version__,
                  device=device, folds=[], visual={})
    data = flatten_dialogs(raw, raw["train_ids"])
    x, y, groups = text_features(data), data["y"], np.asarray(data["dialog"])
    split = StratifiedGroupKFold(n_splits=5, shuffle=False)
    net = np.full((len(y), 6), np.nan)
    text = np.full_like(net, np.nan)
    fold = np.zeros(len(y), dtype=int)
    tav = ("text", "audio", "visual")
    for i, (outer, hold) in enumerate(split.split(x, y, groups), 1):
        a, b = next(split.split(x[outer], y[outer], groups[outer]))
        fit, stop = outer[a], outer[b]
        ds = [list(dict.fromkeys(groups[idx])) for idx in (fit, stop, hold)]
        assert sum(map(len, ds)) == len(set.union(*map(set, ds))) == 120
        assert all(len(np.unique(y[idx])) == 6 for idx in (fit, stop, hold))
        assert not fold[hold].any()
        assert [s for d in ds[2] for s in raw["ids"][d]] == [data["ids"][j] for j in hold]
        fold[hold] = i
        with threadpool_limits(limits=4):
            text[hold] = fit_text(x[fit], y[fit]).predict_proba(x[hold])
        probs, epochs = network(raw, *ds, device, tav, f"fold-{i}")
        net[hold] = probs.mean(0)
        np.savez_compressed(cache / f"fold{i}.npz", fit=ds[0], stop=ds[1], hold=ds[2],
                            network=probs, text=text[hold])
        row = dict(fold=i, counts=list(map(len, ds)), rows=len(hold), epochs=epochs)
        for key, pred in zip(("text", "net", "vote"), (text[hold], net[hold], vote(net[hold], text[hold]))):
            row[key] = float(weight_f1(y[hold], pred.argmax(1)))
        row["delta"] = row["vote"] - row["net"]
        result["folds"].append(row)
        print(row, flush=True)
    assert fold.min() == 1 and np.isfinite(net).all() and np.isfinite(text).all()
    f, e = net.argmax(1), vote(net, text).argmax(1)
    result["pooled"] = dict(text=float(weight_f1(y, text.argmax(1))), net=float(weight_f1(y, f)),
                            vote=float(weight_f1(y, e)), delta=float(weight_f1(y, e)-weight_f1(y, f)),
                            interval=paired_interval(y, groups, f, e))
    print(result["pooled"], flush=True)
    truth = np.concatenate([raw["label"][d] for d in valid])
    for key, mods in (("TAV", tav), ("TA", tav[:2])):
        probs, epochs = network(raw, train, valid, valid, device, mods, key)
        np.save(cache / f"{key}.npy", probs)
        result["visual"][key] = dict(epochs=epochs,
            scores=[float(weight_f1(truth, p.argmax(1))) for p in probs],
            ensemble=float(weight_f1(truth, probs.mean(0).argmax(1))))
    result["seconds"] = round(time.monotonic()-start, 1)
    print(result["visual"], result["seconds"], flush=True)
    (HERE / "replication.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
