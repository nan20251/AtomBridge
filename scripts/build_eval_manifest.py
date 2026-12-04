"""构建评估用 manifest：对接位姿目录 + 受体目录 → 逐行对应的打分清单。

目录约定：
  <decoy-dir>/<target>/ligand.<rank>.pdb       每个靶标的各个位姿（配体 B）
  <receptor-dir>/<target>/<pdb码>_r_b.pdb      受体（A），pdb码取靶标名第一个下划线之前的部分
  <dockq-dir>/<target>_dockq.csv               含 rank、DockQ 两列；给了才会生成标签文件

输出：
  <output>                         joblib pickle，键 pdb_ids / files_a / files_b
  <output 去后缀>_labels.pkl       可选，键 pdb_ids / dockq_labels（与上面逐行对应，缺标签记 -1）

用法:
  python scripts/build_eval_manifest.py \
      --decoy-dir /path/to/foldbench_decoys \
      --receptor-dir /path/to/foldbench_prepared \
      --dockq-dir /path/to/dockq_results \
      --output data/manifests/foldbench.pkl
"""
import argparse
import glob
import sys
from pathlib import Path

import joblib
import pandas as pd


def build_manifest(decoy_dir, receptor_dir, dockq_dir=None, output=None):
    decoy_dir, receptor_dir = Path(decoy_dir), Path(receptor_dir)
    dockq_dir = Path(dockq_dir) if dockq_dir else None
    output = Path(output)

    pdb_ids, files_a, files_b, dockq = [], [], [], []
    missing_receptor, missing_labels = [], []
    for target in sorted(d.name for d in decoy_dir.iterdir() if d.is_dir()):
        receptor = receptor_dir / target / f'{target.split("_")[0]}_r_b.pdb'
        decoys = sorted(glob.glob(str(decoy_dir / target / 'ligand.*.pdb')),
                        key=lambda p: int(p.split('ligand.')[-1][:-4]))
        if not receptor.exists() or not decoys:
            missing_receptor.append(target)
            continue
        rank_to_dockq = {}
        if dockq_dir is not None:
            csv = dockq_dir / f'{target}_dockq.csv'
            if csv.exists():
                rank_to_dockq = dict(pd.read_csv(csv)[['rank', 'DockQ']].values)
            else:
                missing_labels.append(target)
        for path in decoys:
            rank = int(path.split('ligand.')[-1][:-4])
            pdb_ids.append(target)
            files_a.append(str(receptor))
            files_b.append(path)
            dockq.append(rank_to_dockq.get(rank, -1))

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'pdb_ids': pdb_ids, 'files_a': files_a, 'files_b': files_b}, output)
    print(f'靶标 {len(set(pdb_ids))}，位姿 {len(pdb_ids)} → {output}')
    if missing_receptor:
        print(f'  跳过 {len(missing_receptor)} 个靶标（缺受体或位姿）')
    if dockq_dir is not None:
        labels = output.with_name(output.stem + '_labels.pkl')
        joblib.dump({'pdb_ids': pdb_ids, 'dockq_labels': dockq}, labels)
        print(f'标签 {labels}（{len(missing_labels)} 个靶标无 DockQ）')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--decoy-dir', required=True)
    ap.add_argument('--receptor-dir', required=True)
    ap.add_argument('--dockq-dir', default=None)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    build_manifest(a.decoy_dir, a.receptor_dir, a.dockq_dir, a.output)


if __name__ == '__main__':
    sys.exit(main())
