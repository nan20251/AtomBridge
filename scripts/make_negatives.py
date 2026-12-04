"""生成刚体扰动负例（``perturbed`` 阶段用）。

用法:
  python scripts/make_negatives.py --workers 24 --count 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atombridge.perturb import make_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--count', type=int, default=2, help='每个复合物生成几个负例')
    ap.add_argument('--seed', type=int, default=43)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    make_all(a.workers, a.count, a.seed, a.limit)


if __name__ == '__main__':
    main()
