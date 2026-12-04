"""训练入口。

两个阶段：
  native     只用天然结构（密度拟合）
  perturbed  加刚体扰动负例（排序 + 密度拟合）；通常从 native 的权重初始化

用法:
  python scripts/train.py --phase native    --epochs 20 --output weights/native.pt
  python scripts/train.py --phase perturbed --epochs 30 --perturbations 2 \
      --initialize-from weights/native.pt --output weights/ranking.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atombridge import PROJECT_ROOT  # noqa: E402
from atombridge.training import train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='native', choices=['native', 'perturbed'])
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--accumulate', type=int, default=8)
    ap.add_argument('--encoder-lr', type=float, default=1e-4)
    ap.add_argument('--head-lr', type=float, default=3e-4)
    ap.add_argument('--sample-limit', type=int, default=0)
    ap.add_argument('--freeze-encoder', action='store_true')
    ap.add_argument('--output', default=f'{PROJECT_ROOT}/weights/ranking.pt')
    ap.add_argument('--perturbations', type=int, default=1, help='每个样本用几个负例')
    ap.add_argument('--initialize-from', default='', help='从已有权重初始化（perturbed 接 native）')
    ap.add_argument('--resume', default='', help='恢复训练：权重 + 已完成 epoch')
    ap.add_argument('--save-every', type=int, default=1, help='每 N 个 epoch 存一份 {output}.epN')
    train(ap.parse_args())


if __name__ == '__main__':
    main()
