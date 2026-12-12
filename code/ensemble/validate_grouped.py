"""仅用 96 个训练对话的标签核验固定的 M1/M2 软投票。"""

import json
import platform
from importlib.metadata import version

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from finalize import EXPERIMENTS, TEXT_WEIGHT, fit_text, project_data, text_features, vote
from common.data_utils import flatten_dialogs
from eval_weight_f1 import weight_f1
from fusion.finalize_gcaf import SEEDS
from fusion.gcaf_model import DialogData, build_scalers, predict, train_gcaf


def paired_interval(labels, groups, fusion, ensemble):
    """相同对话成对重采样，保留对话内句子依赖，不用区间重新选择权重。"""
    rng = np.random.default_rng(42)
    dialogue_rows = [np.flatnonzero(groups == dialog) for dialog in dict.fromkeys(groups)]
    count = len(dialogue_rows)
    delta = []
    for _ in range(1000):
        sample = np.concatenate([dialogue_rows[i] for i in rng.integers(count, size=count)])
        delta.append(weight_f1(labels[sample], ensemble[sample]) - weight_f1(labels[sample], fusion[sample]))
    return np.quantile(delta, [0.025, 0.975]).tolist()


def main():
    raw, train_dialogs, _, _ = project_data()
    data = flatten_dialogs(raw, train_dialogs)
    labels = data["y"]
    groups = np.asarray(data["dialog"])
    text_x = text_features(data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    fusion_oof = np.full((len(labels), 6), np.nan)
    text_oof = np.full_like(fusion_oof, np.nan)
    records = []
    for fold, (outer_train, holdout) in enumerate(outer.split(text_x, labels, groups), 1):
        inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42 + fold)
        fit_rel, stop_rel = next(inner.split(text_x[outer_train], labels[outer_train], groups[outer_train]))
        fit, stop = outer_train[fit_rel], outer_train[stop_rel]
        fit_dialogs, stop_dialogs, hold_dialogs = [list(dict.fromkeys(groups[idx])) for idx in (fit, stop, holdout)]
        assert not set(fit_dialogs) & set(stop_dialogs)
        assert not (set(fit_dialogs) | set(stop_dialogs)) & set(hold_dialogs)
        assert all(len(np.unique(labels[idx])) == 6 for idx in (fit, stop, holdout))
        with threadpool_limits(limits=4):
            scaler = build_scalers(raw, fit_dialogs)
            text = fit_text(text_x[fit], labels[fit])
            text_oof[holdout] = text.predict_proba(text_x[holdout])
        fit_ds = DialogData(fit_dialogs, raw, scaler, device)
        stop_ds = DialogData(stop_dialogs, raw, scaler, device)
        hold_ds = DialogData(hold_dialogs, raw, scaler, device, with_label=False)
        preds = []
        epochs = []
        for seed in SEEDS:
            model, _, history = train_gcaf(
                fit_ds, stop_ds, labels[fit], labels[stop], device=device, seed=seed, tag=f"outer-{fold}",
            )
            probabilities, ids, _ = predict(model, hold_ds, device=device)
            assert ids == [data["ids"][i] for i in holdout]
            preds.append(probabilities)
            epochs.append(max(history, key=lambda row: row["val_f1"])["epoch"])
        fusion_oof[holdout] = np.mean(preds, axis=0)
        fusion_f1 = float(weight_f1(labels[holdout], fusion_oof[holdout].argmax(1)))
        vote_f1 = float(weight_f1(labels[holdout], vote(fusion_oof[holdout], text_oof[holdout]).argmax(1)))
        records.append({
            "fold": fold, "fit_dialogs": fit_dialogs, "early_stop_dialogs": stop_dialogs,
            "holdout_dialogs": hold_dialogs, "holdout_rows": len(holdout), "best_epochs": epochs,
            "fusion": fusion_f1, "ensemble": vote_f1, "delta": vote_f1 - fusion_f1,
        })
        print(f"fold {fold}: M1={fusion_f1:.5f}, M1+M2={vote_f1:.5f}", flush=True)

    assert np.isfinite(fusion_oof).all() and np.isfinite(text_oof).all()
    f_pred = fusion_oof.argmax(1)
    e_pred = vote(fusion_oof, text_oof).argmax(1)
    fusion = float(weight_f1(labels, f_pred))
    ensemble = float(weight_f1(labels, e_pred))
    positive_folds = int(sum(row["delta"] > 0 for row in records))
    result = {
        "text_weight": TEXT_WEIGHT, "seeds": SEEDS, "folds": records,
        "pooled_fusion": fusion, "pooled_ensemble": ensemble, "pooled_delta": ensemble - fusion,
        "positive_folds": positive_folds, "paired_dialogue_bootstrap_95": paired_interval(labels, groups, f_pred, e_pred),
        "decision_rule": "pooled_delta > 0 and positive_folds >= 2",
        "use_vote": ensemble > fusion and positive_folds >= 2,
        "environment": {"python": platform.python_version(), "device": device,
                        "torch": torch.__version__, "scikit-learn": version("scikit-learn")},
    }
    (EXPERIMENTS / "ensemble_grouped.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print({key: val for key, val in result.items() if key != "folds"}, flush=True)


if __name__ == "__main__":
    main()
