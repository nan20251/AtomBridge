"""在对接位姿集合上打分与排序。

跨链注意力让残基表示依赖两条链的相对摆放，所以**每个位姿都必须重新编码**，
不能按靶标缓存。距离矩阵同样按每个位姿自己的两条链坐标计算。

输入是一个 manifest（joblib pickle，键为 ``pdb_ids`` / ``files_a`` / ``files_b``，
A 为受体、B 为配体），输出 CSV 列：
  target, energy, energy_avg, near_pairs, score, score_avg
其中 ``score = -energy``（越大越好），``energy_avg`` 是 tau→∞ 的算术均值。

用法:
  python scripts/score_poses.py --manifest data/manifests/foldbench.pkl \
      --weights weights/ranking.pt --output outputs/scores.csv
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from atombridge import PROJECT_ROOT
from atombridge.geometry import clear_chain_cache, min_atom_distance, parse_chain
from atombridge.model import BridgeEncoder, PairMixtureHead, pair_nll, softmin_energy
from atombridge.structure import RESIDUE_TO_INDEX

NLL_CEILING = 10.0


def chain_tensors(chain, device):
    seq = torch.tensor([RESIDUE_TO_INDEX.get(x, RESIDUE_TO_INDEX['X']) for x in chain['seq']],
                       dtype=torch.long, device=device).clamp(max=20)
    return torch.from_numpy(chain['ca']).to(device), seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--weights', default=f'{PROJECT_ROOT}/weights/ranking.pt')
    ap.add_argument('--nll-ceiling', type=float, default=NLL_CEILING)
    ap.add_argument('--max-residues', type=int, default=10000)
    ap.add_argument('--target-limit', type=int, default=0, help='只跑前 N 个靶标（冒烟用）')
    a = ap.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    encoder = BridgeEncoder(out_dim=128).to(device)
    head = PairMixtureHead(dim=128).to(device)
    state = torch.load(a.weights, map_location=device)
    encoder.load_state_dict(state['encoder'])
    head.load_state_dict(state['head'])
    encoder.eval(); head.eval()
    tau = torch.tensor(float(state.get('tau', 1.0)), device=device)
    print(f'载入 {a.weights}｜tau = {tau.item():.3f}', flush=True)

    manifest = joblib.load(a.manifest)
    order, pairs = [], {}
    for target, file_a, file_b in zip(manifest['pdb_ids'], manifest['files_a'], manifest['files_b']):
        if target not in pairs:
            pairs[target] = []
            order.append(target)
        pairs[target].append((file_a, file_b))
    if a.target_limit:
        order = order[:a.target_limit]
    print(f'{len(order)} 靶标，{sum(len(pairs[p]) for p in order)} 个位姿', flush=True)

    rows, t0, skipped = [], time.time(), []
    for k, target in enumerate(order, 1):
        clear_chain_cache()
        try:
            for file_a, file_b in pairs[target]:
                chain_a = parse_chain(file_a, a.max_residues)
                chain_b = parse_chain(file_b, a.max_residues)
                receptor_ca, receptor_seq = chain_tensors(chain_a, device)
                ligand_ca, ligand_seq = chain_tensors(chain_b, device)
                ra = torch.zeros(chain_a['n'], dtype=torch.long, device=device)
                rb = torch.zeros(chain_b['n'], dtype=torch.long, device=device)
                with torch.no_grad():
                    h_a, h_b = encoder(receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq)
                    pi, sg, mu = head(h_a, h_b)
                    d = torch.from_numpy(min_atom_distance(chain_a, chain_b).reshape(-1)).to(device)
                    nl = pair_nll(pi, sg, mu, d)
                    rows.append({'target': target,
                                 'energy': float(softmin_energy(nl, tau, ceiling=a.nll_ceiling)),
                                 'energy_avg': float(nl.clamp(max=a.nll_ceiling).mean()),
                                 'near_pairs': int((d <= 8).sum())})
        except Exception as e:
            skipped.append(target)
            print(f'跳过 {target}: {e}', flush=True)
            rows += [{'target': target, 'energy': np.nan, 'energy_avg': np.nan, 'near_pairs': 0}] * len(pairs[target])
        if k % 10 == 0:
            print(f'  {k}/{len(order)} 靶标，{(time.time() - t0) / 60:.1f} min，跳过 {len(skipped)}', flush=True)

    df = pd.DataFrame(rows)
    df['score'] = -df['energy']            # 能量越低 → 分数越高
    df['score_avg'] = -df['energy_avg']
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.output, index=False)
    print(f'saved {a.output}  {len(df)} 行，NaN {int(df.energy.isna().sum())}，'
          f'跳过靶标 {len(skipped)} ({(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    main()
