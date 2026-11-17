"""Compare audio-only sentence models and offline dialogue context."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from audio_model import make_xgboost_baseline

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]
from common.data_utils import flatten_dialogs, load_raw, load_split
from eval_weight_f1 import macro_f1, weight_f1

SEED = 42
THREADS = 8
SPEAKER_CONTEXT = "单句 + 邻句均值 + 说话人中心化"


def make_logistic_regression(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def contextual_features(data, speakers):
    """Build features from audio in the current dialogue only."""
    audio = data["audio"]
    dialogs = np.asarray(data["dialog"])
    neighbors = np.empty_like(audio)
    speaker_centered = np.empty_like(audio)
    for dialog in dict.fromkeys(dialogs):
        rows = np.flatnonzero(dialogs == dialog)
        features = audio[rows]
        if len(rows) == 1:
            neighbors[rows] = features
        else:
            neighbors[rows[0]] = features[1]
            neighbors[rows[-1]] = features[-2]
            neighbors[rows[1:-1]] = (features[:-2] + features[2:]) / 2
        speaker_ids = np.asarray(speakers[dialog])
        for speaker in dict.fromkeys(speaker_ids):
            same_speaker = speaker_ids == speaker
            speaker_centered[rows[same_speaker]] = (
                features[same_speaker] - features[same_speaker].mean(axis=0)
            )

    return {
        "单句": audio,
        "单句 + 邻句均值": np.hstack((audio, neighbors)),
        SPEAKER_CONTEXT: np.hstack((audio, neighbors, speaker_centered)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    raw = load_raw()
    tr_dialogs, va_dialogs = load_split()
    train = flatten_dialogs(raw, tr_dialogs)
    val = flatten_dialogs(raw, va_dialogs)
    y_tr, y_va = train["y"], val["y"]
    x_tr = contextual_features(train, raw["speakers"])
    x_va = contextual_features(val, raw["speakers"])
    sentence, neighbors, speaker = x_tr
    rows = []
    prob_by_name = {}

    def score(name, probs):
        pred = probs.argmax(axis=1)
        acc = accuracy_score(y_va, pred)
        weighted = weight_f1(y_va, pred)
        rows.append((name, acc, weighted, macro_f1(y_va, pred), int((pred == y_va).sum())))
        prob_by_name[name] = probs
        print(f"{name}: accuracy={acc:.4f}, Weight-F1={weighted:.4f}", flush=True)

    def run(name, model, features, **fit_args):
        print(f"训练 {name} …", flush=True)
        start = perf_counter()
        model.fit(x_tr[features], y_tr, **fit_args)
        assert np.array_equal(model.classes_, np.arange(6))
        score(name, model.predict_proba(x_va[features]))
        print(f"  {perf_counter() - start:.1f} s", flush=True)

    weights = compute_sample_weight("balanced", y_tr)

    with threadpool_limits(limits=THREADS):
        run("XGBoost 基线（单句）", make_xgboost_baseline(4, args.device, THREADS),
            sentence, xgbclassifier__sample_weight=weights)
        for features in x_tr:
            for c in (0.0003, 0.001, 0.003):
                run(f"逻辑回归（{features}, C={c}）", make_logistic_regression(c), features)

        for features in (sentence, neighbors):
            run(f"Extra Trees（{features}）", ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                random_state=SEED, n_jobs=THREADS,
            ), features)

        for features in (sentence, speaker):
            run(f"PCA + MLP（{features}）", make_pipeline(
                StandardScaler(), PCA(n_components=128, random_state=SEED),
                StandardScaler(), MLPClassifier(
                    hidden_layer_sizes=(128,), alpha=0.1, batch_size=128,
                    max_iter=120, random_state=SEED,
                ),
            ), features)

        for features, balanced in ((sentence, False), (neighbors, True),
                                   (neighbors, False), (speaker, False)):
            run(f"XGBoost（{features}, {'逆频权重' if balanced else '等权'}）",
                XGBClassifier(
                    n_estimators=400, learning_rate=0.06, max_depth=4,
                    subsample=0.8, colsample_bytree=0.6, objective="multi:softprob",
                    tree_method="hist", device=args.device, random_state=SEED, n_jobs=THREADS,
                ), features, **({"sample_weight": weights} if balanced else {}))

    for name, members in (
        ("单句三模型概率平均", (
            "XGBoost 基线（单句）", "逻辑回归（单句, C=0.001）", "Extra Trees（单句）",
        )),
        ("邻句三模型概率平均", (
            "XGBoost（单句 + 邻句均值, 等权）", "逻辑回归（单句 + 邻句均值, C=0.001）",
            "Extra Trees（单句 + 邻句均值）",
        )),
        ("单句和邻句六模型概率平均", (
            "单句三模型概率平均", "邻句三模型概率平均",
        )),
    ):
        score(name, np.mean([prob_by_name[member] for member in members], axis=0))

    best_accuracy = max(rows, key=lambda row: (row[1], row[2]))
    best_weighted = max(rows, key=lambda row: (row[2], row[1]))
    lines = [
        "# M3 扩展实验",
        "",
        "所有配置使用 `split.npz` 的 96 个训练对话和 24 个验证对话。"
        "准确率是 1228 句验证样本中预测正确的比例，Weight-F1 是项目主指标。",
        "邻句特征是同一对话内前一句与后一句的音频均值，端点使用唯一的邻句。"
        "说话人中心化特征为当前句特征减去该说话人在当前对话中的均值。"
        "这些特征假设推理时整段对话可用。",
        "",
        f"- 最高准确率：**{best_accuracy[0]}**，**{best_accuracy[1]:.2%}**。",
        f"- 最高 Weight-F1：**{best_weighted[0]}**，**{best_weighted[2]:.4f}**。",
        "",
        "| 方法 | 准确率 | 正确句数 | Weight-F1 | Macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        f"| {name} | {acc:.2%} | {correct} | {weighted:.4f} | {macro:.4f} |"
        for name, acc, weighted, macro, correct in sorted(rows, key=lambda row: (-row[1], -row[2]))
    )
    lines.extend([
        "",
        "分数来自反复比较所用的同一个验证集。新增模型的结果尚未在独立划分上验证。",
        "等权表示每条训练样本权重相同，模型概率平均时每个成员权重相同。",
        "",
        "运行命令",
        "",
        "```powershell",
        f".\\.venv\\Scripts\\python.exe code/audio/explore_audio.py --device {args.device}",
        "```",
        "",
    ])
    (ROOT / "experiments/audio_扩展实验.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
