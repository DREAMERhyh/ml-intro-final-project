"""独立检查M5交付格式、ID顺序、重算验证分数及测试标签护栏。"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code/common'))
from data_utils import load_raw, load_split, flatten_dialogs
from eval_weight_f1 import weight_f1

raw = load_raw()
_, va = load_split()
try:
    flatten_dialogs(raw, [raw['test_ids'][0]], with_label=True)
except ValueError:
    print('PASS: 测试标签护栏阻止标签提取')
else:
    raise AssertionError('测试标签护栏失效')
val = flatten_dialogs(raw, va)
frame = pd.read_csv(ROOT / 'predictions/concat_val_probs.csv', dtype={'id': str})
assert frame.columns.tolist() == ['id', 'p0', 'p1', 'p2', 'p3', 'p4', 'p5']
assert frame['id'].tolist() == [str(i) for i in val['ids']]
assert frame['id'].is_unique and len(frame) == 1228
p = frame.iloc[:, 1:].to_numpy()
assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
score = float(weight_f1(val['y'], p.argmax(axis=1)))
report = json.loads((ROOT / 'experiments/concat_results.json').read_text(encoding='utf-8'))
assert abs(score - report['winner']['weight_f1']) < 1e-12
test = pd.read_csv(ROOT / 'predictions/concat_test_pred.csv')
assert test.columns.tolist() == ['test_pred'] and len(test) == 1623
assert test['test_pred'].isin(range(6)).all()
assert np.equal(test['test_pred'], test['test_pred'].astype(int)).all()
for name in ['concat_feature_importance.png', 'concat_confusion_matrix.png']:
    assert (ROOT / 'figures' / name).stat().st_size > 1000
print(f'PASS: 验证1228行、ID顺序、六类概率；重算Weight-F1={score:.6f}')
print('PASS: 测试1623行、唯一列test_pred、类别0—5；两张图均已生成')
