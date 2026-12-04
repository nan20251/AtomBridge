"""把索引 / 清单里的路径前缀改掉，用于迁移服务器或挪动数据目录。

索引（joblib pickle）与样本清单（CSV）里存的是结构文件的**绝对路径**；
换了机器或数据目录后，用这个脚本一次性改写前缀，不必重建缓存。

支持的文件：
  *.pkl   索引（键 files_a / files_b）与标签（只有 pdb_ids，原样复制）
  *.csv   须含 receptor_a / ligand_b 两列

用法:
  python scripts/relocate.py \
      --from /old/server/root --to /new/server/root \
      --files data/index/train.pkl data/index/valid.pkl data/manifests/train_samples.csv
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd


def rewrite(path: str, old: str, new: str) -> int:
    s = str(old).rstrip('/')
    t = str(new).rstrip('/')
    changed = 0

    def fix(value):
        nonlocal changed
        if isinstance(value, str) and value.startswith(s + '/'):
            changed += 1
            return t + value[len(s):]
        return value

    p = Path(path)
    if p.suffix == '.pkl':
        data = joblib.load(p)
        for key in ('files_a', 'files_b'):
            if key in data:
                data[key] = [fix(v) for v in data[key]]
        joblib.dump(data, p)
    elif p.suffix == '.csv':
        df = pd.read_csv(p)
        for col in ('receptor_a', 'ligand_b'):
            if col in df.columns:
                df[col] = df[col].map(fix)
        df.to_csv(p, index=False)
    else:
        raise ValueError(f'不支持的文件类型: {p}')
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='old', required=True, help='旧前缀')
    ap.add_argument('--to', dest='new', required=True, help='新前缀')
    ap.add_argument('--files', nargs='+', required=True)
    a = ap.parse_args()
    for f in a.files:
        n = rewrite(f, a.old, a.new)
        print(f'{f}: 改写 {n} 条')


if __name__ == '__main__':
    sys.exit(main())
