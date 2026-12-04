"""构建姿态缓存：把每个复合物的两条链解析成张量，并计算天然位姿的最小重原子距离矩阵。

产物 ``data/pose_cache/{split}/{i:06d}.pt``，每个文件是一个复合物：
  target, receptor_len, ligand_len,
  receptor_ca / receptor_cb / receptor_seq,
  ligand_ca / ligand_cb / ligand_seq,
  distances  [ligand_len, receptor_len]（半精度）

这项构建只做一次，训练阶段直接读缓存；链长超过 ``MAX_LEN`` 的复合物会被跳过，
所以文件编号不连续，读取时必须按编号索引。
"""
import os
from multiprocessing import Pool

import joblib
import torch

from atombridge import PROJECT_ROOT
from atombridge.geometry import min_atom_distance, parse_chain
from atombridge.structure import RESIDUE_TO_INDEX

POSE_CACHE = f'{PROJECT_ROOT}/data/pose_cache'
MAX_LEN = 420


def _build_one(job):
    split, i, target, file_a, file_b = job
    out = f'{POSE_CACHE}/{split}/{i:06d}.pt'
    if os.path.exists(out):
        return 'cached'
    try:
        a, b = parse_chain(file_a, MAX_LEN), parse_chain(file_b, MAX_LEN)
        distances = min_atom_distance(a, b)
        torch.save({'target': target,
                    'receptor_len': a['n'], 'ligand_len': b['n'],
                    'receptor_ca': torch.from_numpy(a['ca']), 'receptor_cb': torch.from_numpy(a['cb']),
                    'receptor_seq': torch.tensor([RESIDUE_TO_INDEX.get(x, RESIDUE_TO_INDEX['X']) for x in a['seq']]),
                    'ligand_ca': torch.from_numpy(b['ca']), 'ligand_cb': torch.from_numpy(b['cb']),
                    'ligand_seq': torch.tensor([RESIDUE_TO_INDEX.get(x, RESIDUE_TO_INDEX['X']) for x in b['seq']]),
                    'distances': torch.from_numpy(distances).half()}, out)
        return 'ok'
    except Exception as e:
        return f'skip: {e}'


def build_pose_cache(workers=24, limit=0):
    for split in ('train', 'valid'):
        index = joblib.load(f'{PROJECT_ROOT}/data/index/{split}.pkl')
        os.makedirs(f'{POSE_CACHE}/{split}', exist_ok=True)
        jobs = [(split, i, target, file_a, file_b)
                for i, (target, file_a, file_b)
                in enumerate(zip(index['pdb_ids'], index['files_a'], index['files_b']))]
        if limit:
            jobs = jobs[:limit]
        ok = skip = 0
        with Pool(workers) as pool:
            for _, result in enumerate(pool.imap_unordered(_build_one, jobs, chunksize=20), 1):
                if result.startswith('skip'):
                    skip += 1
                else:
                    ok += 1
        print(f'{split}: ok {ok}, skip {skip}', flush=True)
