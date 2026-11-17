"""Train the selected M3 model and export official project predictions."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from threadpoolctl import threadpool_limits

from audio_model import CLASSES, NAMES, ROOT
from explore_audio import SPEAKER_CONTEXT, THREADS, contextual_features, make_logistic_regression
from common.data_utils import flatten_dialogs, load_raw, load_split
from eval_weight_f1 import weight_f1


def main():
    raw = load_raw()
    train_dialogs, val_dialogs = load_split()
    train = flatten_dialogs(raw, train_dialogs)
    val = flatten_dialogs(raw, val_dialogs)
    test = flatten_dialogs(raw, raw["test_ids"], with_label=False)

    x_train = contextual_features(train, raw["speakers"])[SPEAKER_CONTEXT]
    x_val = contextual_features(val, raw["speakers"])[SPEAKER_CONTEXT]
    x_test = contextual_features(test, raw["speakers"])[SPEAKER_CONTEXT]
    model = make_logistic_regression(0.001)
    with threadpool_limits(limits=THREADS):
        model.fit(x_train, train["y"])
        val_probs = model.predict_proba(x_val)
        test_pred = model.predict(x_test)

    if model.classes_.tolist() != CLASSES:
        raise ValueError(f"预期分类顺序 {CLASSES}，实际 {model.classes_}")
    if len(val_probs) != 1228 or len(test_pred) != 1623:
        raise ValueError("验证集或测试集预测行数与项目约定不符")

    val_pred = model.classes_[val_probs.argmax(axis=1)]
    weighted = weight_f1(val["y"], val_pred)
    accuracy = accuracy_score(val["y"], val_pred)
    output = pd.DataFrame(val_probs, columns=[f"p{i}" for i in CLASSES])
    output.insert(0, "id", val["ids"])
    output.to_csv(ROOT / "predictions/audio_val_probs.csv", index=False)
    pd.DataFrame({"test_pred": test_pred}).to_csv(
        ROOT / "predictions/audio_test_pred.csv", index=False,
    )

    display = ConfusionMatrixDisplay.from_predictions(
        val["y"], val_pred, labels=CLASSES, display_labels=NAMES, cmap="Blues",
        colorbar=False, xticks_rotation=25,
    )
    display.ax_.set_title(f"M3 context logistic regression • Weighted F1 {weighted:.4f}")
    display.figure_.tight_layout()
    display.figure_.savefig(ROOT / "figures/audio_confusion_matrix.png", dpi=180)
    plt.close(display.figure_)
    print(f"Accuracy={accuracy:.2%} | Weight-F1={weighted:.4f}")


if __name__ == "__main__":
    main()
