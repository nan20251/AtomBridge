"""AtomBridge 自检：不依赖任何外部数据，验证重构后行为正确。

用法:
  PYTHONPATH=. python tests/self_check.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atombridge.geometry import min_atom_distance
from atombridge.model import BridgeEncoder, PairMixtureHead, masked_softmin_energy, pair_nll, softmin_energy
from atombridge.perturb import apply_rigid, sample_rotation


def check_imports():
    import atombridge.equivariant as eq
    for name in eq.__all__:
        assert hasattr(eq, name), f'equivariant 缺少 {name}'
    print('ok  imports')


def check_model_shapes():
    n_a, n_b, dim = 24, 19, 128
    encoder = BridgeEncoder(out_dim=dim).eval()
    head = PairMixtureHead(dim=dim).eval()
    pos_a = torch.randn(n_a, 3) * 10
    pos_b = torch.randn(n_b, 3) * 10
    seq_a = torch.randint(0, 21, (n_a,))
    seq_b = torch.randint(0, 21, (n_b,))
    zeros_a = torch.zeros(n_a, dtype=torch.long)
    zeros_b = torch.zeros(n_b, dtype=torch.long)
    with torch.no_grad():
        h_a, h_b = encoder(pos_a, zeros_a, seq_a, pos_b, zeros_b, seq_b)
        pi, sigma, mu = head(h_a, h_b)
    assert h_a.shape == (n_a, dim) and h_b.shape == (n_b, dim)
    assert pi.shape == (n_b * n_a, 6) and sigma.shape == pi.shape and mu.shape == pi.shape
    assert torch.allclose(pi.sum(-1), torch.ones(n_b * n_a), atol=1e-5)
    # ELU 在负输入时 ∈(−1,0]，所以 sigma = ELU+1.1 ∈ (0.1,∞)、mu = ELU+1 ∈ (0,∞)
    assert (sigma > 0).all() and (mu > 0).all()
    print('ok  model shapes')


def check_energy_identity():
    n_total, n_sel = 4000, 300
    sel = torch.randperm(n_total)[:n_sel]
    # 等价式的前提：未选中的对距离已被截断，NLL 必然 ≥ ceiling（这里直接构造成 ceiling）
    nll = torch.full((n_total,), 10.0)
    nll[sel] = torch.rand(n_sel) * 12
    tau = torch.tensor(0.84)
    full = softmin_energy(nll, tau, ceiling=10.0)
    masked = masked_softmin_energy(nll[sel], n_sel, n_total, tau, ceiling=10.0)
    assert torch.allclose(full, masked, atol=1e-4), f'{full.item()} vs {masked.item()}'
    print('ok  masked/full energy identity')


def check_tau_limits():
    nll = torch.tensor([1.0, 1.0, 1.0, 9.0])
    mean = nll.clamp(max=10.0).mean()
    lo = softmin_energy(nll, torch.tensor(0.05))
    hi = softmin_energy(nll, torch.tensor(50.0))
    # tau→0 时与 min 的差约为 tau·log(N/并列数) = 0.05·log(4/3) ≈ 0.014；
    # tau→50 时与均值的差约为 var/(2·tau) = 12/100 = 0.12
    assert nll.min() - 1e-4 <= lo <= nll.min() + 0.05, lo.item()
    assert (hi - mean).abs() < 0.3, (hi.item(), mean.item())
    assert lo <= hi
    print('ok  tau limits')


def check_distance_vs_bruteforce():
    rng = np.random.default_rng(0)
    n_a, n_b = 7, 5
    atoms_a = rng.normal(size=(n_a * 4, 3)) * 6
    atoms_b = rng.normal(size=(n_b * 4, 3)) * 6
    res_a = np.repeat(np.arange(n_a), 4).astype(np.int32)
    res_b = np.repeat(np.arange(n_b), 4).astype(np.int32)
    a = dict(n=n_a, atoms=atoms_a.astype(np.float32), res=res_a)
    b = dict(n=n_b, atoms=atoms_b.astype(np.float32), res=res_b)
    fast = min_atom_distance(a, b, cutoff=12.0)
    brute = np.full((n_b, n_a), 12.0, np.float32)
    for i in range(n_b):
        for j in range(n_a):
            d = np.linalg.norm(atoms_b[res_b == i][:, None, :] - atoms_a[res_a == j][None, :, :], axis=-1).min()
            brute[i, j] = min(float(d), 12.0)
    assert np.allclose(fast, brute, atol=1e-4), np.abs(fast - brute).max()
    print('ok  distance vs brute force')


def check_rigid_transform():
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(40, 3)) * 10
    R = sample_rotation(rng, 2.0, 26.0)
    t = np.array([0.3, -1.2, 0.7])
    moved = apply_rigid(R, t, xyz)
    assert np.abs(np.linalg.det(R) - 1.0) < 1e-6
    before = np.linalg.norm(xyz - xyz[0], axis=1)
    after = np.linalg.norm(moved - moved[0], axis=1)
    assert np.abs(before - after).max() < 1e-4
    print('ok  rigid transform')


def check_nll_shape():
    pi = torch.full((10, 6), 1 / 6)
    sigma = torch.full((10, 6), 1.5)
    mu = torch.full((10, 6), 3.0)
    d = torch.full((10,), 3.0)
    out = pair_nll(pi, sigma, mu, d)
    assert out.shape == (10,) and torch.isfinite(out).all()
    print('ok  pair nll')


if __name__ == '__main__':
    check_imports()
    check_model_shapes()
    check_energy_identity()
    check_tau_limits()
    check_distance_vs_bruteforce()
    check_rigid_transform()
    check_nll_shape()
    print('all checks passed')
