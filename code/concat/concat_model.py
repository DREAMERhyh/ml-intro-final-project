"""M5：三模态拼接，比较 LightGBM / XGBoost，固定对话划分。"""
from pathlib import Path
import argparse
import json
import sys
import time
import importlib.metadata as metadata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'code' / 'common'))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from xgboost import XGBClassifier
from data_utils import load_raw, load_split, flatten_dialogs
from eval_weight_f1 import weight_f1

MODALITIES = [('text', 1024), ('audio', 1582), ('visual', 342)]
LABELS = ['happy', 'sad', 'neutral', 'angry', 'excited', 'frustrated']


def prepare(raw, dialogs, labeled):
    # 先逐对话检查原始维度，避免 reshape 掩盖错位；公共工具另有测试标签护栏。
    for d in dialogs:
        n = len(raw['ids'][d])
        for name, dim in MODALITIES:
            a = np.asarray(raw[name][d])
            if a.shape != (n, dim) or not np.isfinite(a).all():
                raise ValueError(f'{d}/{name}: 特征形状或数值异常 {a.shape}')
        if labeled:
            y = np.asarray(raw['label'][d])
            if y.shape != (n,) or not np.isin(y, np.arange(6)).all():
                raise ValueError(f'{d}: 标签异常')
    batch = flatten_dialogs(raw, dialogs, with_label=labeled)
    x = np.hstack([batch[name] for name, _ in MODALITIES])
    if len(set(batch['ids'])) != len(batch['ids']):
        raise ValueError('句子ID不唯一')
    return x, batch


def probabilities(model, x):
    if not np.array_equal(model.classes_, np.arange(6)):
        raise ValueError('模型类别顺序不符合0—5约定')
    p = model.predict_proba(x)
    if p.shape != (len(x), 6) or not np.isfinite(p).all():
        raise ValueError('概率维度或数值异常')
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError('概率未归一化')
    return p


def make_model(family, params, rounds, jobs, stop=False):
    common = dict(n_estimators=rounds, random_state=42, n_jobs=jobs, **params)
    if family == 'lightgbm':
        return LGBMClassifier(objective='multiclass', num_class=6, verbosity=-1,
                              importance_type='gain', **common)
    return XGBClassifier(objective='multi:softprob', num_class=6, tree_method='hist',
                         eval_metric='mlogloss',
                         **({'early_stopping_rounds': 35} if stop else {}), **common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=500)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.rounds < 1 or args.jobs < 1:
        parser.error('rounds和jobs必须为正整数')
    raw = load_raw()
    tr, va = load_split()
    te = raw['test_ids']
    if (len(tr), len(va), len(te)) != (96, 24, 31):
        raise ValueError('对话数不符合统一划分')
    if set(tr) & set(va) or (set(tr) | set(va)) & set(te):
        raise ValueError('训练、验证、测试划分重叠')
    if set(tr) | set(va) != set(raw['train_ids']):
        raise ValueError('统一划分与train_ids.csv不一致')
    xtr, train = prepare(raw, tr, True)
    xva, val = prepare(raw, va, True)
    xte, test = prepare(raw, te, False)
    if (len(xtr), len(xva), len(xte)) != (4582, 1228, 1623):
        raise ValueError('句子数不符合预期')
    if set(train['ids']) & set(val['ids']) or (set(train['ids']) | set(val['ids'])) & set(test['ids']):
        raise ValueError('句子ID跨集合重叠')
    print(f'Train {xtr.shape}; val {xva.shape}; test {xte.shape}', flush=True)
    # 小规模预设参数比较，不使用测试集分数选模型。
    configs = [
        ('lightgbm', dict(learning_rate=.05, num_leaves=15, max_depth=-1,
                          min_child_samples=30, colsample_bytree=.8, reg_lambda=5)),
        ('lightgbm', dict(learning_rate=.05, num_leaves=31, max_depth=-1,
                          min_child_samples=20, colsample_bytree=.8, reg_lambda=5)),
        ('xgboost', dict(learning_rate=.05, max_depth=3, min_child_weight=5,
                         subsample=.8, colsample_bytree=.8, reg_lambda=5)),
        ('xgboost', dict(learning_rate=.05, max_depth=5, min_child_weight=5,
                         subsample=.8, colsample_bytree=.8, reg_lambda=5)),
    ]
    results, best, best_score = [], None, -1
    for family, params in configs:
        start = time.perf_counter()
        model = make_model(family, params, args.rounds, args.jobs, stop=True)
        if family == 'lightgbm':
            model.fit(xtr, train['y'], eval_set=[(xva, val['y'])],
                      eval_metric='multi_logloss',
                      callbacks=[early_stopping(35, verbose=False), log_evaluation(0)])
            rounds = int(model.best_iteration_ or args.rounds)
        else:
            model.fit(xtr, train['y'], eval_set=[(xva, val['y'])], verbose=False)
            rounds = int(model.best_iteration + 1)
        score = float(weight_f1(val['y'], probabilities(model, xva).argmax(axis=1)))
        row = dict(model=family, params=params, best_rounds=rounds,
                   weight_f1=score, seconds=round(time.perf_counter() - start, 2))
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if score > best_score:
            best_score, best, winner = score, model, row
    for directory in ['predictions', 'figures', 'experiments']:
        (ROOT / directory).mkdir(exist_ok=True)
    pval = probabilities(best, xva)
    out = pd.DataFrame(pval, columns=[f'p{i}' for i in range(6)])
    out.insert(0, 'id', val['ids'])
    out.to_csv(ROOT / 'predictions/concat_val_probs.csv', index=False)
    # 验证概率保持来自96对话模型；测试预测用已选参数在全部120个训练对话上重训。
    final = make_model(winner['model'], winner['params'], winner['best_rounds'], args.jobs)
    final.fit(np.vstack([xtr, xva]), np.concatenate([train['y'], val['y']]))
    pred = probabilities(final, xte).argmax(axis=1)
    pd.DataFrame({'test_pred': pred}).to_csv(ROOT / 'predictions/concat_test_pred.csv', index=False)
    # 重要性只解释训练子集模型；gain为关联贡献，不能解释为因果关系。
    gains = (best.booster_.feature_importance(importance_type='gain')
             if winner['model'] == 'lightgbm' else best.feature_importances_)
    names = [f'{m}_{i}' for m, dim in MODALITIES for i in range(dim)]
    order = np.argsort(gains)[-30:]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(np.asarray(names)[order], np.asarray(gains)[order])
    ax.set(xlabel='Gain importance', title=f'Top 30 features ({winner["model"]})')
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/concat_feature_importance.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = confusion_matrix(val['y'], pval.argmax(axis=1), labels=np.arange(6))
    ax.imshow(cm, cmap='Blues')
    ax.set(xticks=range(6), yticks=range(6), xticklabels=LABELS, yticklabels=LABELS,
           xlabel='Predicted', ylabel='True', title='Validation confusion matrix')
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    for i in range(6):
        for j in range(6):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center')
    fig.tight_layout()
    fig.savefig(ROOT / 'figures/concat_confusion_matrix.png', dpi=150)
    plt.close(fig)
    totals, start = {}, 0
    for name, dim in MODALITIES:
        totals[name] = float(np.sum(gains[start:start+dim]) / max(np.sum(gains), 1e-12))
        start += dim
    report = dict(results=results, winner=winner, modality_gain_share=totals,
                  seed=42, python=sys.version, versions={p: metadata.version(p) for p in
                  ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'xgboost', 'matplotlib']})
    (ROOT / 'experiments/concat_results.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# M5 三模态拼接实验记录', '',
             '固定 split.npz：96个训练对话/4582句，24个验证对话/1228句；测试31对话/1623句。',
             '文本1024维+音频1582维+视觉342维，共2948维。随机种子42，CPU训练。',
             '早停监控验证集多分类logloss，耐心35轮；用验证集Weight-F1选择4组候选中的最优模型。',
             '这是同一验证集上的初步调参结果，不是独立测试分数。测试标签从未用于训练、调参或选择。', '',
             '| 模型 | Weight-F1 | 最佳轮数 | 耗时（秒） | 参数 |', '|---|---:|---:|---:|---|']
    for r in results:
        lines.append(f'| {r["model"]} | {r["weight_f1"]:.6f} | {r["best_rounds"]} | {r["seconds"]} | {json.dumps(r["params"])} |')
    lines += ['', f'最优模型：{winner["model"]}；验证Weight-F1：{best_score:.6f}。',
              f'按模态汇总gain占比：{json.dumps(totals)}。',
              '重要性受模态维数、相关性和树的分裂偏好影响，不能单凭此图断言某模态必然更重要，后续可做去模态消融。',
              '', '验证概率由仅训练96个对话的最优模型产生；测试预测由固定最佳参数及轮数、使用全部120个训练对话重训的模型产生。',
              '测试输出严格遵循test_ids.csv对话顺序和IDs.pkl句内顺序，仅含test_pred列。', '',
              '环境版本、每次实验参数见同目录concat_results.json。',
              '复现：在项目根目录运行 `.venv\\Scripts\\python.exe code/concat/concat_model.py`。']
    (ROOT / 'experiments/concat_记录.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'DONE: best validation Weight-F1={best_score:.6f}; test rows={len(pred)}', flush=True)


if __name__ == '__main__':
    main()
