"""构建姿态缓存（训练用）：解析两条链并计算天然位姿的最小重原子距离矩阵。

用法:
  python scripts/build_pose_cache.py --workers 24
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atombridge.poses import build_pose_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 个样本（冒烟用）')
    a = ap.parse_args()
    build_pose_cache(a.workers, a.limit)


if __name__ == '__main__':
    main()
