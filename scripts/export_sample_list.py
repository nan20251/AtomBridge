"""把训练集索引导出成可读的样本清单 CSV。

索引（joblib pickle，键 `pdb_ids` / `files_a` / `files_b`）是训练流程实际读取的格式；
这里导出一份同样内容的人读表格，便于核对训练用了哪些复合物、换了机器如何对照。

产出列：split, target, receptor_a, ligand_b

`--relative-to` 把绝对路径改写成相对某个数据根的路径（推荐，迁移服务器时不用改表）。

用法:
  python scripts/export_sample_list.py --index-dir data/index \
      --relative-to /path/to/dips --output data/manifests/train_samples.csv
"""
import argparse
import os
import sys
from pathlib import Path

import joblib
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index-dir', default='data/index')
    ap.add_argument('--output', default='data/manifests/train_samples.csv')
    ap.add_argument('--relative-to', default=None,
                    help='把文件路径改写成相对此目录的形式；不给则保留绝对路径')
    a = ap.parse_args()

    strip = (lambda p: os.path.relpath(p, a.relative_to)) if a.relative_to else (lambda p: p)

    rows = []
    for split in ('train', 'valid'):
        path = Path(a.index_dir) / f'{split}.pkl'
        if not path.exists():
            print(f'跳过 {split}：{path} 不存在（先跑 build_dips_manifest.py）')
            continue
        index = joblib.load(path)
        rows += [{'split': split, 'target': target,
                  'receptor_a': strip(receptor), 'ligand_b': strip(ligand)}
                 for target, receptor, ligand
                 in zip(index['pdb_ids'], index['files_a'], index['files_b'])]

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    counts = df.groupby('split').size().to_dict() if len(df) else {}
    print(f'{len(df)} 个复合物 {counts} → {out}')


if __name__ == '__main__':
    sys.exit(main())
