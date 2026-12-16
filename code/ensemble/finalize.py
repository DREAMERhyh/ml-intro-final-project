"""复核五个模块，导出测试概率、投票对照和最终提交。"""

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code" / "audio")]

from common.data_utils import flatten_dialogs, load_raw, load_split
from eval_weight_f1 import macro_f1, weight_f1

PREDICTIONS = ROOT / "predictions"
EXPERIMENTS = ROOT / "experiments"
CLASSES = np.arange(6)
COLUMNS = [f"p{i}" for i in CLASSES]
MODULES = ("fusion", "text", "audio", "visual", "concat")
TEXT_FEATURE = "当前句+邻句均值+对话中心化"
TEXT_WEIGHT = 0.2


def project_data():
    raw = load_raw()
    train, validation = load_split()
    test = raw["test_ids"]
    if set(train) & set(validation) or (set(train) | set(validation)) & set(test):
        raise ValueError("训练、验证、测试对话发生重叠")
    if set(train) | set(validation) != set(raw["train_ids"]):
        raise ValueError("本地划分须覆盖官方训练对话")
    # 赛题原始 pickle 也含测试标签。后续程序只能访问官方训练对话的标签。
    raw["label"] = {dialog: raw["label"][dialog] for dialog in raw["train_ids"]}
    return raw, train, validation, test


def text_features(batch):
    from text.optimize_text_v2 import feature_sets

    return feature_sets(batch)[TEXT_FEATURE]


def fit_text(features, labels):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=2000))
    model.fit(features, labels)
    return model


def vote(fusion, text):
    return (1 - TEXT_WEIGHT) * fusion + TEXT_WEIGHT * text


def read_probs(name, ids):
    frame = pd.read_csv(PREDICTIONS / f"{name}.csv")
    if frame.columns.tolist() != ["id", *COLUMNS] or frame["id"].tolist() != ids:
        raise ValueError(f"{name} 列名或句子 ID 顺序不符")
    return check_probs(name, frame[COLUMNS].to_numpy(), len(ids))


def check_probs(name, probabilities, rows):
    if probabilities.shape != (rows, 6) or not np.isfinite(probabilities).all():
        raise ValueError(f"{name} 概率形状或数值异常")
    if ((probabilities < 0) | (probabilities > 1)).any() or not np.allclose(
        probabilities.sum(axis=1), 1, atol=1e-5, rtol=0,
    ):
        raise ValueError(f"{name} 有概率越界或行和不为 1")
    return probabilities


def predict_probs(estimator, data):
    if not np.array_equal(estimator.classes_, CLASSES):
        raise ValueError("类别顺序须为 0 至 5")
    return estimator.predict_proba(data)


def export_component_probs(raw, train_dialogs, val_dialogs, train, val, test, saved):
    from audio.explore_audio import SPEAKER_CONTEXT, THREADS, contextual_features, make_logistic_regression
    from concat.concat_model import make_model, probabilities, prepare
    from visual.visual_model import preprocessing_model

    with np.load(ROOT / "code" / "fusion" / "fusion_seeds_val_probs.npz") as archive:
        if archive["ids_te"].tolist() != test["ids"] or archive["ids_va"].tolist() != val["ids"]:
            raise ValueError("M1 归档中的句子 ID 顺序不符")
        test_probs = {"fusion": archive["te"].mean(axis=0)}
        reproduced = {"fusion": archive["va"].mean(axis=0)}

    with threadpool_limits(limits=4):
        text = fit_text(text_features(train), train["y"])
        reproduced["text"] = predict_probs(text, text_features(val))
        test_probs["text"] = predict_probs(text, text_features(test))

    # 沿用原 M3 的并行设置，以复现接近决策边界的样本。
    with threadpool_limits(limits=THREADS):
        train_audio, val_audio, test_audio = (
            contextual_features(batch, raw["speakers"])[SPEAKER_CONTEXT] for batch in (train, val, test)
        )
        audio = make_logistic_regression(0.001).fit(train_audio, train["y"])
        reproduced["audio"] = predict_probs(audio, val_audio)
        test_probs["audio"] = predict_probs(audio, test_audio)

    with threadpool_limits(limits=4):
        visual = preprocessing_model(
            LogisticRegression(C=0.001, class_weight="balanced", max_iter=3000, random_state=42)
        ).fit(train["visual"], train["y"])
        reproduced["visual"] = predict_probs(visual, val["visual"])
        test_probs["visual"] = predict_probs(visual, test["visual"])

    winner = json.loads((EXPERIMENTS / "concat_results.json").read_text(encoding="utf-8"))["winner"]
    m5_train, _ = prepare(raw, train_dialogs, True)
    m5_val, _ = prepare(raw, val_dialogs, True)
    m5_test, _ = prepare(raw, raw["test_ids"], False)
    args = (winner["model"], winner["params"], winner["best_rounds"], 4)
    val_model = make_model(*args).fit(m5_train, train["y"])
    reproduced["concat"] = probabilities(val_model, m5_val)
    # M5 的既定测试协议是在 120 个官方训练对话上按冻结轮数重训。
    test_model = make_model(*args).fit(np.vstack([m5_train, m5_val]), np.r_[train["y"], val["y"]])
    test_probs["concat"] = probabilities(test_model, m5_test)

    reproduction = {}
    for module in MODULES:
        val_match = int(np.count_nonzero(reproduced[module].argmax(1) != saved[module].argmax(1)))
        test_match = test_differences(module, test_probs[module], len(test["ids"]))
        reproduction[module] = {
            "val_argmax_differences": val_match,
            "test_argmax_differences": test_match,
            "val_probability_max_abs_diff": float(np.max(np.abs(reproduced[module] - saved[module]))),
        }
        print(f"{module}: {reproduction[module]}", flush=True)
    return test_probs, reproduced, reproduction


def test_differences(module, probabilities, rows):
    frame = pd.read_csv(PREDICTIONS / f"{module}_test_pred.csv")
    if (frame.columns.tolist() != ["test_pred"] or len(frame) != rows
            or not pd.api.types.is_integer_dtype(frame["test_pred"])
            or not frame["test_pred"].between(0, 5).all()):
        raise ValueError(f"{module} 原提交文件格式异常")
    return int(np.count_nonzero(frame["test_pred"].to_numpy() != probabilities.argmax(1)))


def write_probs(name, ids, probabilities):
    frame = pd.DataFrame(probabilities, columns=COLUMNS)
    frame.insert(0, "id", ids)
    frame.to_csv(PREDICTIONS / f"{name}.csv", index=False)


def scores(labels, probabilities):
    predicted = probabilities.argmax(1)
    return {
        "weight_f1": float(weight_f1(labels, predicted)),
        "macro_f1": float(macro_f1(labels, predicted)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "per_class_f1": f1_score(labels, predicted, labels=CLASSES, average=None).tolist(),
        "confusion": confusion_matrix(labels, predicted, labels=CLASSES).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="只验证已有交付文件，不训练或写入")
    args = parser.parse_args()
    raw, train_dialogs, val_dialogs, test_dialogs = project_data()
    train = flatten_dialogs(raw, train_dialogs)
    val = flatten_dialogs(raw, val_dialogs)
    test = flatten_dialogs(raw, test_dialogs, with_label=False)
    assert (len(train_dialogs), len(val_dialogs), len(test_dialogs)) == (96, 24, 31)
    assert (len(train["ids"]), len(val["ids"]), len(test["ids"])) == (4582, 1228, 1623)
    validation = {module: read_probs(f"{module}_val_probs", val["ids"]) for module in MODULES}
    grouped = json.loads((EXPERIMENTS / "ensemble_grouped.json").read_text(encoding="utf-8"))
    if grouped["text_weight"] != TEXT_WEIGHT:
        raise ValueError("分组验证的文本权重与交付方案不一致")
    selected = "ensemble" if grouped["use_vote"] else "fusion"
    summary_file = EXPERIMENTS / "final_results.json"

    if args.verify:
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
    else:
        component_test, reproduced, reproduction = export_component_probs(
            raw, train_dialogs, val_dialogs, train, val, test, validation,
        )
        component_val = reproduced["text"]
        # 归档概率的类别应与各模块既有交付逐行一致。
        for module in MODULES:
            if any(reproduction[module][part] for part in ("val_argmax_differences", "test_argmax_differences")):
                raise ValueError(f"{module} 的复现类别与历史版本不一致，请检查运行环境")
        for module, probabilities in component_test.items():
            check_probs(module, probabilities, len(test["ids"]))
        write_probs("text_reproduced_val_probs", val["ids"], component_val)
        for module, probabilities in component_test.items():
            write_probs(f"{module}_test_probs", test["ids"], probabilities)

    # 始终按已经交付的 CSV 数值投票，避免 float32 写出再读取产生末位差异。
    component_val = read_probs("text_reproduced_val_probs", val["ids"])
    component_test = {module: read_probs(f"{module}_test_probs", test["ids"]) for module in MODULES}
    for module, probabilities in component_test.items():
        if test_differences(module, probabilities, len(test["ids"])):
            raise ValueError(f"{module} 概率与既有测试类别不一致")

    vote_val = vote(validation["fusion"], component_val)
    vote_test = vote(component_test["fusion"], component_test["text"])
    final = vote_test if selected == "ensemble" else component_test["fusion"]
    submission = PREDICTIONS / "submission.csv"
    result_scores = {module: scores(val["y"], probabilities) for module, probabilities in validation.items()}
    result_scores["ensemble"] = scores(val["y"], vote_val)
    result_scores["equal_five"] = scores(val["y"], np.mean(list(validation.values()), axis=0))

    if args.verify:
        # 对比逐句判决，区分纠正、改错和错误类别之间的变化。
        before, after = validation["fusion"].argmax(1), vote_val.argmax(1)
        print("投票改变", (before != after).sum(), "纠正", ((before != val["y"]) & (after == val["y"])).sum(),
              "改错", ((before == val["y"]) & (after != val["y"])).sum(),
              "仍错且改类", ((before != after) & (before != val["y"]) & (after != val["y"])).sum())
        assert summary["selected"] == selected
        for key, expected in result_scores.items():
            assert summary["validation"][key] == expected
        assert np.allclose(read_probs("ensemble_val_probs", val["ids"]), vote_val, rtol=0, atol=1e-9)
        assert np.allclose(read_probs("ensemble_test_probs", test["ids"]), vote_test, rtol=0, atol=1e-9)
        assert np.allclose(read_probs("final_test_probs", test["ids"]), final, rtol=0, atol=1e-9)
        submission_frame = pd.read_csv(submission)
        assert submission_frame.columns.tolist() == ["test_pred"]
        assert pd.api.types.is_integer_dtype(submission_frame["test_pred"])
        assert np.array_equal(submission_frame["test_pred"].to_numpy(), final.argmax(1))
        assert hashlib.sha256(submission.read_bytes()).hexdigest() == summary["submission_sha256"]
    else:
        write_probs("ensemble_val_probs", val["ids"], vote_val)
        write_probs("ensemble_test_probs", test["ids"], vote_test)
        write_probs("final_test_probs", test["ids"], final)
        pd.DataFrame({"test_pred": final.argmax(1)}).to_csv(submission, index=False, lineterminator="\n")
        summary = {
            "selected": selected,
            "text_weight": TEXT_WEIGHT,
            "validation": result_scores,
            "validation_support": np.bincount(val["y"], minlength=6).tolist(),
            "train_support": np.bincount(train["y"], minlength=6).tolist(),
            "reproduction": reproduction,
            "test_rows": len(test["ids"]),
            "test_label_counts": np.bincount(final.argmax(1), minlength=6).tolist(),
            "submission_sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
            "environment": {"python": platform.python_version(), **{
                name: version(name) for name in ("numpy", "pandas", "scikit-learn", "torch", "lightgbm")
            }},
        }
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for module, result in result_scores.items():
        print(f"{module}: val Weight-F1={result['weight_f1']:.6f}")
    print(f"最终方案={selected}，测试行数={len(final)}，SHA256={summary['submission_sha256']}")


if __name__ == "__main__":
    main()
