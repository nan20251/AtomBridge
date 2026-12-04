"""按统一口径算成功率（SR@N）与 Top-1 DockQ。

口径：
  - 分母固定为标签文件里的全部靶标；某靶标在打分结果里缺失或行数对不上 → 该靶标记 0 分，不剔除。
  - SR@N：每靶标按分数降序取前 N，任一 DockQ ≥ 阈值记 1。
  - 同分用固定种子随机打破，避免原始排序偏袒。
  - Top-1 DockQ：每靶标排第一位的 DockQ 均值。

输入：
  --scores  打分 CSV，须含 target / score 两列（score 越大越好）
  --labels  标签 pickle，键 pdb_ids / dockq_labels，与打分清单逐行对应

用法:
  python scripts/evaluate.py --scores outputs/foldbench_scores.csv \
      --labels data/manifests/foldbench_labels.pkl
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

TOP_N = (1, 5, 10, 50, 100)


def evaluate(scores_path, labels_path, threshold=0.23, seed=0):
    labels = joblib.load(labels_path)
    lab = pd.DataFrame({'target': labels['pdb_ids'], 'dockq': labels['dockq_labels']})
    # 无标签的位姿（记 -1）不参与排名判断，但它仍占位；这里保留并让其永不达标
    lab['rk'] = lab.groupby('target', sort=False).cumcount()

    sc = pd.read_csv(scores_path, usecols=['target', 'score'])
    sc['rk'] = sc.groupby('target', sort=False).cumcount()

    rng = np.random.default_rng(seed)
    rows = []
    for target, group in lab.groupby('target', sort=False):
        s = sc.loc[sc.target == target, 'score'].to_numpy(float)
        d = group.sort_values('rk')['dockq'].to_numpy(float)
        if len(s) != len(d) or np.isnan(s).any():
            rows.append({'target': target, **{f'SR@{n}': 0 for n in TOP_N}, 'top1': 0.0})
            continue
        order = np.lexsort((rng.random(len(s)), -s))
        ranked = d[order]
        rows.append({'target': target,
                     **{f'SR@{n}': int((ranked[:n] >= threshold).any()) for n in TOP_N},
                     'top1': ranked[0]})

    result = pd.DataFrame(rows)
    summary = {'靶标数': len(result)}
    summary.update({f'SR@{n}': round(result[f'SR@{n}'].mean(), 4) for n in TOP_N})
    summary['Top-1 DockQ'] = round(result['top1'].mean(), 4)
    return summary, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--threshold', type=float, default=0.23, help='DockQ 可接受阈值')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--per-target', default=None, help='把逐靶标结果写到这个 CSV')
    a = ap.parse_args()

    summary, result = evaluate(a.scores, a.labels, a.threshold, a.seed)
    print('  '.join(f'{k} {v}' for k, v in summary.items()))
    if a.per_target:
        Path(a.per_target).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(a.per_target, index=False)
        print(f'逐靶标结果 → {a.per_target}')


if __name__ == '__main__':
    sys.exit(main())
