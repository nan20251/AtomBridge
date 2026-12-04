"""残基间「最小重原子距离」矩阵。

用途：把控件的距离从 Cβ–Cβ 换成 min_{i∈A, j∈B} ‖atom_i − atom_j‖。
Cβ 距离看不出侧链实际靠得多近；最小重原子距离同时包含「有没有重叠」和
「接触得够不够紧」两件事。

只算跨链：同一靶标的所有位姿共用同一个受体，所以受体侧的原子表只需解析一次，
KD 树也只建一次。
"""
import numpy as np
from scipy.spatial import cKDTree

from atombridge.structure import load_chain_mol, residue_atoms

_CHAIN_CACHE = {}


def parse_chain(path, max_len=420):
    """→ dict(ca [n,3], cb [n,3], seq [n], atoms [m,3], res [m], n)。

    按文件路径缓存：一个靶标的 200 个位姿共用同一个受体文件。
    """
    if path in _CHAIN_CACHE:
        return _CHAIN_CACHE[path]
    table = [r for r in residue_atoms(load_chain_mol(path)) if r['backbone_ok']]
    if not table:
        raise ValueError(f'{path}: no residue with complete backbone')
    if len(table) > max_len:
        raise ValueError(f'{path}: too long ({len(table)})')
    atoms, res = [], []
    for k, r in enumerate(table):
        pos = r['atoms'].positions.astype(np.float32)
        atoms.append(pos)
        res.append(np.full(len(pos), k, np.int32))
    out = dict(ca=np.array([r['CA'] for r in table], np.float32),
               cb=np.array([r['CB'] for r in table], np.float32),
               seq=[r['name'] for r in table],
               atoms=np.concatenate(atoms), res=np.concatenate(res), n=len(table))
    _CHAIN_CACHE[path] = out
    return out


def clear_chain_cache():
    """逐个靶标评估时清掉上一靶标的原子表，避免整份缓存常驻内存。"""
    _CHAIN_CACHE.clear()


def _kd_tree(chain):
    """KD 树挂在原子表上：同一靶标的受体只建一次树，所有位姿复用。"""
    tree = chain.get('tree')
    if tree is None:
        tree = cKDTree(chain['atoms'])
        chain['tree'] = tree
    return tree


def min_atom_distance(chain_a, chain_b, cutoff=12.0):
    """[ligand_len, receptor_len] 最小重原子距离（Å）。

    行 = B 链（配体）残基，列 = A 链（受体）残基。只精确计算 cutoff 以内的原子对，
    更远的残基对一律记为 cutoff：这些对在训练里不参与（只训 d ≤ 8），打分时也被 clamp 掉。
    """
    a, b = chain_a, chain_b
    n_a, n_b = a['n'], b['n']
    m = _kd_tree(a).sparse_distance_matrix(_kd_tree(b), cutoff, output_type='coo_matrix')
    key = b['res'][m.col].astype(np.int64) * n_a + a['res'][m.row]
    out = np.full(n_b * n_a, cutoff, np.float32)
    np.minimum.at(out, key, m.data.astype(np.float32))
    return out.reshape(n_b, n_a)
