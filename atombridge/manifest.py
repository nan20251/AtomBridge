"""把 DIPS-Plus 的 ``.dill`` 复合物转成成对的 PDB（受体 A / 配体 B），按界面大小过滤，
并划分训练/验证索引。

输出：
  ``data/dips/pdbs/<子目录>/<pair>_{A,B}.pdb``
  ``data/index/train.pkl``、``data/index/valid.pkl``
    —— 键为 ``pdb_ids`` / ``files_a`` / ``files_b``（绝对路径），与下游缓存构建共用。
"""
import glob
import os

import dill
import joblib
import MDAnalysis as mda
import numpy as np
from scipy.spatial.distance import cdist

from atombridge import PROJECT_ROOT
from atombridge.structure import residue_atoms


def atoms_to_pdb(frame, chain_id):
    """原子表 → PDB 文本，坐标保持原样（不平移不旋转）。"""
    lines = []
    for i, row in frame.iterrows():
        atom, res = row['atom_name'].strip(), row['resname'].strip()
        element = row['element'].strip() if 'element' in row else atom[0]
        lines.append('ATOM  %5d %-4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s' % (
            i + 1, atom, res, chain_id, int(row['residue']),
            float(row['x']), float(row['y']), float(row['z']), element))
    return '\n'.join(lines + ['END'])


def convert_pair(dill_path, pdb_dir, cutoff, max_residues):
    """返回 ('ok', 名称, 文件 A, 文件 B)，或 ('skip', 原因)。"""
    try:
        with open(dill_path, 'rb') as f:
            pair = dill.load(f)
        pair_name = os.path.splitext(os.path.basename(dill_path))[0]
        out = os.path.join(pdb_dir, os.path.basename(os.path.dirname(dill_path)))
        os.makedirs(out, exist_ok=True)
        paths = []
        for frame, chain in ((pair.df0, 'A'), (pair.df1, 'B')):
            path = os.path.join(out, f'{pair_name}_{chain}.pdb')
            if not os.path.exists(path):
                with open(path, 'w') as f:
                    f.write(atoms_to_pdb(frame, chain))
            paths.append(path)

        tables = [residue_atoms(mda.Merge(mda.Universe(p).select_atoms('not type H'))) for p in paths]
        if not tables[0] or not tables[1]:
            return ('skip', 'error')
        dist = cdist(np.array([r['CB'] for r in tables[0]]), np.array([r['CB'] for r in tables[1]]))
        if dist.min() > 30.0:
            return ('skip', 'far')
        n_a, n_b = (dist.min(axis=1) <= cutoff).sum(), (dist.min(axis=0) <= cutoff).sum()
        if n_a == 0 or n_b == 0:
            return ('skip', 'empty')
        if n_a > max_residues or n_b > max_residues:
            return ('skip', 'large')
        return ('ok', pair_name.split('.')[0], os.path.abspath(paths[0]), os.path.abspath(paths[1]))
    except Exception:
        return ('skip', 'error')


def build_manifest(dips_dir, out_dir=None, cutoff=20.0, max_residues=200,
                   val_ratio=0.2, n_jobs=12, seed=42):
    out_dir = out_dir or f'{PROJECT_ROOT}/data'
    np.random.seed(seed)

    pdb_dir = os.path.join(out_dir, 'dips', 'pdbs')
    os.makedirs(pdb_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(dips_dir, '**', '*.dill'), recursive=True))
    print(f'Found {len(files)} dill files')
    results = joblib.Parallel(n_jobs=n_jobs, verbose=10)(
        joblib.delayed(convert_pair)(p, pdb_dir, cutoff, max_residues) for p in files)

    ok = [r[1:] for r in results if r[0] == 'ok']
    skipped = [r[1] for r in results if r[0] == 'skip']
    print(f'Valid pairs: {len(ok)}; skipped: '
          + ', '.join(f'{k}={skipped.count(k)}' for k in sorted(set(skipped))))

    order = np.random.permutation(len(ok))
    n_val = int(len(ok) * val_ratio)
    os.makedirs(os.path.join(out_dir, 'index'), exist_ok=True)
    for name, idx in (('valid', order[:n_val]), ('train', order[n_val:])):
        joblib.dump({'pdb_ids': [ok[i][0] for i in idx],
                     'files_a': [ok[i][1] for i in idx],
                     'files_b': [ok[i][2] for i in idx]},
                    os.path.join(out_dir, 'index', f'{name}.pkl'))
        print(f'{name}: {len(idx)} pairs')
