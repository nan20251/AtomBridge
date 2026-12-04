"""构建 DIPS-Plus 索引：.dill 复合物 → 成对 PDB + train/valid 索引。

用法:
  python scripts/build_dips_manifest.py --dips-dir /path/to/dips/dills
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atombridge.manifest import build_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dips-dir', required=True)
    ap.add_argument('--out-dir', default=None, help='默认写到 <项目>/data')
    ap.add_argument('--cutoff', type=float, default=20.0, help='界面裁剪距离（Å），只用于过滤过大界面')
    ap.add_argument('--max-residues', type=int, default=200)
    ap.add_argument('--val-ratio', type=float, default=0.2)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    build_manifest(a.dips_dir, a.out_dir, a.cutoff, a.max_residues, a.val_ratio, a.jobs, a.seed)


if __name__ == '__main__':
    main()
