"""生成刚体扰动负例（``perturbed`` 阶段用）。

每个天然复合物生成 K 个负例：只对配体（B 链）做刚体扰动——绕配体质心旋转 + 平移。
链内几何完全不变，所以编码器看到的只是换了一个相对摆放。

产物 ``data/perturbation_cache/{split}/{i:06d}.pt``：
  ligand_ca_j    [n_b,3]    扰动后配体 CA 坐标（编码器用）
  distances_j    [n_b,n_a]  扰动后的最小重原子距离矩阵（半精度）
  rmsd_j                    配体相对天然位置的 RMSD（Å）
  min_contact_j             最近一对残基的距离（Å，用于查碰撞率）
  attempts_j                拒绝采样尝试次数

每个负例都用自己的配体坐标重算距离矩阵，不能复用第一个位姿。
"""
import time
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import torch

from atombridge import PROJECT_ROOT
from atombridge.geometry import min_atom_distance, parse_chain

PERTURB_CACHE = f'{PROJECT_ROOT}/data/perturbation_cache'
MAX_LEN = 420
ROTATION_DEGREES = (2.0, 26.0)   # 绕配体质心的旋转角范围
TRANSLATION_ANGS = (0.5, 5.0)    # 平移量范围（Å）
MIN_SEPARATION = 2.0             # 拒绝采样：最近残基距离不得低于此值（避免穿模负例）
MAX_ATTEMPTS = 25


def apply_rigid(R, t, xyz):
    return xyz @ R.T.astype(np.float32) + t.astype(np.float32)


def sample_rotation(rng, deg_lo, deg_hi):
    """均匀随机轴 + 均匀角度。det 恒为 +1（右手旋转，不是反射）。"""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    ang = np.deg2rad(rng.uniform(deg_lo, deg_hi))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


def make_negative(job):
    split, i, target, file_a, file_b, k, seed = job
    out = f'{PERTURB_CACHE}/{split}/{i:06d}.pt'
    if Path(out).exists():
        return 'cached'
    try:
        a, b = parse_chain(file_a, MAX_LEN), parse_chain(file_b, MAX_LEN)
        if a['n'] < 3 or b['n'] < 3:
            raise ValueError('too few residues')
        centroid = b['atoms'].mean(0)
        native_ca = b['ca'].copy()
        record = {'target': target}
        for j in range(k):
            rng = np.random.default_rng([seed, i, j])
            # 拒绝采样：穿模的扰动丢掉重抽，否则负例全是「明显撞在一起」，模型只需学会查重叠。
            for attempt in range(MAX_ATTEMPTS):
                R = sample_rotation(rng, *ROTATION_DEGREES)
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                t = direction * rng.uniform(*TRANSLATION_ANGS)
                shift = t - R @ centroid + centroid
                moved = dict(b)
                moved['atoms'] = apply_rigid(R, shift, b['atoms'])
                moved['ca'] = apply_rigid(R, shift, b['ca'])
                moved['cb'] = apply_rigid(R, shift, b['cb'])
                moved.pop('tree', None)
                distances = min_atom_distance(a, moved)
                if distances.min() >= MIN_SEPARATION:
                    break
            else:
                raise ValueError(f'no plausible perturbation in {MAX_ATTEMPTS} tries')
            ref = np.linalg.norm(native_ca - native_ca[0], axis=1)
            cur = np.linalg.norm(moved['ca'] - moved['ca'][0], axis=1)
            if np.abs(ref - cur).max() > 0.01:
                raise ValueError(f'非刚体变换，内部距离差 {np.abs(ref - cur).max():.4f}')
            record[f'ligand_ca_{j}'] = torch.from_numpy(moved['ca'].copy())
            record[f'distances_{j}'] = torch.from_numpy(distances).half()
            record[f'rmsd_{j}'] = float(np.sqrt(((moved['ca'] - native_ca) ** 2).sum(1).mean()))
            record[f'min_contact_{j}'] = float(distances.min())
            record[f'attempts_{j}'] = attempt + 1
        torch.save(record, out)
        return 'ok'
    except Exception as e:
        return f'skip: {e}'


def make_all(workers=24, count=2, seed=43, limit=0):
    for split in ('train', 'valid'):
        index = joblib.load(f'{PROJECT_ROOT}/data/index/{split}.pkl')
        n = len(index['pdb_ids']) if not limit else min(limit, len(index['pdb_ids']))
        Path(f'{PERTURB_CACHE}/{split}').mkdir(parents=True, exist_ok=True)
        jobs = [(split, i, index['pdb_ids'][i], index['files_a'][i], index['files_b'][i], count, seed)
                for i in range(n)]
        ok = skip = 0
        errors = {}
        t0 = time.time()
        with Pool(workers) as pool:
            for c, r in enumerate(pool.imap_unordered(make_negative, jobs, chunksize=20), 1):
                if r.startswith('skip'):
                    skip += 1
                    key = r.split(':')[1].strip()[:40]
                    errors[key] = errors.get(key, 0) + 1
                else:
                    ok += 1
                if c % 2000 == 0:
                    print(f'  {split} {c}/{n}  ok {ok} skip {skip}  {(time.time() - t0) / 60:.1f} min', flush=True)
        print(f'{split}: ok {ok}, skip {skip}, {(time.time() - t0) / 60:.1f} min', flush=True)
        for key, value in sorted(errors.items(), key=lambda x: -x[1])[:5]:
            print(f'    {value:6d} × {key}', flush=True)
