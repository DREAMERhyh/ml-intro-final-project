# -*- coding: utf-8 -*-
"""检查容易导致泄漏或错误提交的数据边界，不依赖正式数据和训练分数。"""

import unittest

import numpy as np

from visual_model import (
    calibration_folds,
    flatten_visual_dialogs,
    ordered_probabilities,
)


class VisualDataTests(unittest.TestCase):
    def setUp(self):
        self.features = {"dialog_a": np.zeros((2, 342)), "dialog_b": np.ones((1, 342))}
        self.ids = {"dialog_a": ["a0", "a1"], "dialog_b": ["b0"]}
        self.labels = {"dialog_a": [0, 1], "dialog_b": [2]}

    def test_prediction_preserves_dialog_and_sentence_order_without_labels(self):
        result = flatten_visual_dialogs(["dialog_b", "dialog_a"], self.features, self.ids)
        self.assertEqual(result["ids"], ["b0", "a0", "a1"])
        self.assertEqual(result["dialog"].tolist(), ["dialog_b", "dialog_a", "dialog_a"])
        self.assertNotIn("y", result)
        np.testing.assert_array_equal(result["visual"][:, 0], [1, 0, 0])

    def test_test_label_request_rejected_before_label_access(self):
        class PoisonLabels(dict):
            def __getitem__(self, key):
                raise AssertionError("不允许访问测试标签")

        with self.assertRaisesRegex(ValueError, "禁止读取"):
            flatten_visual_dialogs(["dialog_b"], self.features, self.ids,
                                   labels=PoisonLabels(), allowed_labels=["dialog_a"])

    def test_training_labels_preserve_order(self):
        result = flatten_visual_dialogs(["dialog_b", "dialog_a"], self.features, self.ids,
                                        labels=self.labels, allowed_labels=self.labels)
        np.testing.assert_array_equal(result["y"], [2, 0, 1])

    def test_wrong_feature_shape_not_silently_reshaped(self):
        # 元素总数虽然相同，但句子与特征轴被交换，必须拒绝。
        self.features["dialog_a"] = np.zeros((342, 2))
        with self.assertRaisesRegex(ValueError, "特征形状"):
            flatten_visual_dialogs(["dialog_a"], self.features, self.ids)

    def test_nonfinite_features_rejected(self):
        self.features["dialog_a"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            flatten_visual_dialogs(["dialog_a"], self.features, self.ids)

    def test_bad_labels_rejected(self):
        for invalid in ([0], [0, 6], [0.0, 1.5]):
            with self.subTest(labels=invalid), self.assertRaisesRegex(ValueError, "标签"):
                flatten_visual_dialogs(["dialog_a"], self.features, self.ids,
                                       labels={"dialog_a": invalid}, allowed_labels=["dialog_a"])

    def test_duplicate_sentence_ids_rejected(self):
        self.ids["dialog_b"] = ["a0"]
        with self.assertRaisesRegex(ValueError, "句子 ID"):
            flatten_visual_dialogs(["dialog_a", "dialog_b"], self.features, self.ids)

    def test_duplicate_dialogs_rejected(self):
        with self.assertRaisesRegex(ValueError, "对话列表"):
            flatten_visual_dialogs(["dialog_a", "dialog_a"], self.features, self.ids)


class ProbabilityTests(unittest.TestCase):
    def test_columns_follow_class_ids_not_estimator_order(self):
        raw = np.asarray([[0.1, 0.2, 0.3, 0.1, 0.2, 0.1]])
        result = ordered_probabilities(raw, [5, 4, 3, 2, 1, 0], 1)
        np.testing.assert_array_equal(result, raw[:, ::-1])

    def test_invalid_probability_outputs_rejected(self):
        cases = [
            (np.full((1, 6), np.nan), np.arange(6), 1),
            (np.full((1, 6), 0.5), np.arange(6), 1),
            (np.asarray([[-0.1, 0.3, 0.2, 0.2, 0.2, 0.2]]), np.arange(6), 1),
            (np.full((1, 6), 1 / 6), np.arange(1, 7), 1),
            (np.full((2, 6), 1 / 6), np.arange(6), 1),
        ]
        for probs, classes, count in cases:
            with self.subTest(classes=classes, shape=probs.shape), self.assertRaises(ValueError):
                ordered_probabilities(probs, classes, count)


class CalibrationTests(unittest.TestCase):
    def test_calibration_keeps_whole_dialogs_together(self):
        # 每个合成对话覆盖全部类别，确保每折校准及训练均可做六分类。
        train = {"visual": np.zeros((72, 342)), "y": np.tile(np.arange(6), 12),
                 "dialog": np.repeat(np.arange(12), 6)}
        folds = calibration_folds(train, 42)
        held_out = []
        for fit_idx, calibration_idx in folds:
            self.assertFalse(set(train["dialog"][fit_idx]) & set(train["dialog"][calibration_idx]))
            held_out.extend(calibration_idx)
        self.assertEqual(sorted(held_out), list(range(72)))


if __name__ == "__main__":
    unittest.main()
