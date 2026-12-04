"""结构解析：读取 PDB、按残基抽取主链原子与 Cβ 坐标。

约定：每个复合物由一对结构文件组成，A 为受体，B 为配体（天然复合物或对接位姿）。
"""
import MDAnalysis as mda
import numpy as np

# 残基类型编码：前 20 个为标准氨基酸，其后为常见修饰残基，最后一类 X 为其他。
# 编码器只认前 21 类（索引 0–20），>20 的一律并入 X。
RESIDUE_NAMES = ['GLY', 'ALA', 'VAL', 'LEU', 'ILE', 'PRO', 'PHE', 'TYR', 'TRP', 'SER', 'THR', 'CYS', 'MET', 'ASN', 'GLN',
                 'ASP', 'GLU', 'LYS', 'ARG', 'HIS', 'MSE', 'CSO', 'PTR', 'TPO', 'KCX', 'CSD', 'SEP', 'MLY', 'PCA', 'LLP', 'X']
RESIDUE_TO_INDEX = {name: i for i, name in enumerate(RESIDUE_NAMES)}


def load_chain_mol(path):
    """读结构并去氢，返回新的 Universe（残基序号重新编号）。"""
    return mda.Merge(mda.Universe(path).select_atoms('not type H'))


def residue_atoms(mol):
    """逐残基取主链原子和 Cβ 坐标（同名原子取第一个）；缺 CA 的残基（水、离子等）不收录。

    返回列表，每项 dict(ix, name, atoms, N, CA, C, O, CB)，缺失的原子为 None。
    """
    table = []
    for res in mol.residues:
        names, pos = res.atoms.names, res.atoms.positions
        first = {n: pos[np.flatnonzero(names == n)[0]] for n in ('N', 'CA', 'C', 'O', 'CB') if (names == n).any()}
        if 'CA' not in first:
            continue
        # 主链四个原子的个数必须相同：替代构象会让某个原子重复出现，个数就对不上。
        backbone_ok = len({int((names == n).sum()) for n in ('N', 'CA', 'C', 'O')}) == 1
        table.append(dict(ix=res.ix, name=res.resname.strip(), atoms=res.atoms, N=first.get('N'), CA=first['CA'],
                          C=first.get('C'), O=first.get('O'), CB=first.get('CB', first['CA']),  # 甘氨酸无 Cβ，用 Cα 代替
                          backbone_ok=backbone_ok))
    return table
