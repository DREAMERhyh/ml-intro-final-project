"""在 96 个训练对话内部做分组交叉验证，比较 M2 两版固定方案。"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "code"), str(ROOT / "code" / "text")]

from common.data_utils import flatten_dialogs, load_raw, load_split
from eval_weight_f1 import weight_f1
from optimize_text_v2 import feature_sets

SEED = 42
MODELS = {
    "上一版：当前句+前句+后句": "当前句+前句+后句",
    "当前版：当前句+邻句均值+对话中心化": "当前句+邻句均值+对话中心化",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.threads < 1 or not 2 <= args.folds <= 10:
        parser.error("线程数须为正数，折数须在 2 到 10 之间")

    raw = load_raw()
    train_dialogs, _ = load_split()
    train = flatten_dialogs(raw, train_dialogs)
    if len(set(train["dialog"])) != 96 or len(train["y"]) != 4582:
        raise ValueError("训练划分与项目约定不符")
    features = feature_sets(train)
    y = train["y"]
    groups = np.asarray(train["dialog"])
    folds = list(StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=SEED
    ).split(train["text"], y, groups))

    scores = {name: [] for name in MODELS}
    oof = {name: np.full(len(y), -1, dtype=int) for name in MODELS}
    with threadpool_limits(limits=args.threads):
        for fold_number, (fit_idx, hold_idx) in enumerate(folds, start=1):
            if set(groups[fit_idx]) & set(groups[hold_idx]):
                raise ValueError("训练折和验证折有相同对话")
            print(f"第 {fold_number}/{args.folds} 折：训练 {len(fit_idx)} 句，留出 {len(hold_idx)} 句", flush=True)
            for name, key in MODELS.items():
                # 标准化只在这一折的训练对话上拟合。
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.001, max_iter=2000)
                )
                model.fit(features[key][fit_idx], y[fit_idx])
                pred = model.predict(features[key][hold_idx])
                oof[name][hold_idx] = pred
                score = weight_f1(y[hold_idx], pred)
                scores[name].append(score)
                print(f"  {name}：Weight-F1={score:.4f}", flush=True)

    if any(np.any(pred < 0) for pred in oof.values()):
        raise ValueError("有样本未获得折外预测")
    old_name, new_name = MODELS
    pooled = {name: weight_f1(y, pred) for name, pred in oof.items()}
    delta = pooled[new_name] - pooled[old_name]

    # 按对话成对重采样 OOF 预测，估计两个固定方案的分数差异区间。
    rng = np.random.default_rng(SEED)
    dialog_rows = [np.flatnonzero(groups == dialog) for dialog in train_dialogs]
    samples = []
    for _ in range(1000):
        picked = rng.integers(0, len(dialog_rows), size=len(dialog_rows))
        rows = np.concatenate([dialog_rows[i] for i in picked])
        samples.append(
            weight_f1(y[rows], oof[new_name][rows])
            - weight_f1(y[rows], oof[old_name][rows])
        )
    low, high = np.quantile(samples, [0.025, 0.975])

    lines = [
        f"# M2 文本模型：训练对话内 {args.folds} 折交叉验证", "",
        "只使用 `split.npz` 的 96 个训练对话（4582 句），按对话分组，任何同一对话的句子不会分到训练与留出两侧。",
        "对话上下文仅由本对话文本向量构造；标准化在每折训练部分拟合。",
        "比较两套事先固定的配置：逻辑回归 C=0.001，上一版与当前版各一套。", "",
        "| 折 | 留出句数 | 上一版 Weight-F1 | 当前版 Weight-F1 | 当前版-上一版 |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (_, hold_idx) in enumerate(folds):
        a, b = scores[old_name][i], scores[new_name][i]
        lines.append(f"| {i + 1} | {len(hold_idx)} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
    lines += [
        "", "## 汇总", "",
        f"拼接全部折外预测后的 Weight-F1：上一版 **{pooled[old_name]:.4f}**；当前版 **{pooled[new_name]:.4f}**；差 **{delta:+.4f}**。",
        f"当前版在 **{sum(b > a for a, b in zip(scores[old_name], scores[new_name]))}/{args.folds}** 个折上更好。",
        f"按对话成对 bootstrap 1000 次的差值 95% 区间：**[{low:+.4f}, {high:+.4f}]**。", "",
        "该区间只反映此固定样本与折外预测的不确定性，不会消除此前在 24 个验证对话上选择配置带来的偏差。",
        "本次没有使用 24 个固定验证对话的标签，也没有更改正式预测文件。", "",
        f"复现：`python code/text/cv_text.py --threads {args.threads} --folds {args.folds}`", "",
    ]
    (ROOT / "experiments/text_分组交叉验证.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"折外汇总：上一版={pooled[old_name]:.4f}，当前版={pooled[new_name]:.4f}，差={delta:+.4f}", flush=True)
    print(f"差值 95% bootstrap 区间：[{low:+.4f}, {high:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
