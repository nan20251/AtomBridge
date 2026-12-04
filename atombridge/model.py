"""AtomBridge：跨链等变图编码器 + 拼接式混合密度头。

结构：
  - ``BridgeEncoder``：两条链共用权重的等变图编码器，每个 ``EquivariantBlock`` 内带一次双向
    跨链注意力，使两条链的残基表示可以互相读取对方的几何。
  - ``PairMixtureHead``：把残基对的表示 ``concat[h_ligand, h_receptor]`` 送入 MLP，输出每个
    残基对距离的混合高斯参数 ``(pi, sigma, mu)``。
  - 建模变量：残基间最小重原子距离（见 ``atombridge.geometry``）。

聚合（能量越低越好，残基对集合 S 与位姿无关，因此不同位姿可比）：

    E = −tau · log( mean_S exp(−clamp(NLL, ceiling) / tau) )

``tau`` 是温度：tau→∞ 退化为算术均值，tau→0 退化为「拟合得最好的那一对」。
训练时 ``tau`` 可学习，初值 1.0。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from e3nn import o3
from torch_cluster import radius_graph
from torch.distributions import Normal

from atombridge.equivariant.attention import (
    AtomTypeEmbedding, EdgeDegreeEmbedding, EquivariantBlock,
    make_norm_layer, EquivariantLinear, EquivariantActivation, GaussianRBF)

RESIDUE_CLASSES = 21
GRAPH_AVG_DEGREE = 500


class BridgeEncoder(nn.Module):
    """双链等变编码器。两链共用权重、各自建链内半径图，每个块内做一次双向跨链注意力。

    跨链注意力没有几何偏置，所以残基表示依赖两链的相对摆放——这正是打分需要的，
    代价是每个位姿都必须重新编码，不能按靶标缓存。
    """

    def __init__(self, out_dim=128, num_layers=6, max_radius=8.0, number_of_basis=128, fc_neurons=(64, 64),
                 irreps_embedding='128x0e+64x1e+32x2e', irreps_sh='1x0e+1x1e+1x2e', irreps_feature='512x0e',
                 irreps_head='32x0e+16x1e+8x2e', num_heads=4, irreps_mlp_mid='384x0e+192x1e+96x2e',
                 alpha_drop=0.2, norm_layer='layer'):
        super().__init__()
        self.max_radius = max_radius
        self.irreps_embedding = o3.Irreps(irreps_embedding)
        self.irreps_edge_attr = o3.Irreps(irreps_sh)
        irreps_feature = o3.Irreps(irreps_feature)
        fc_neurons = [number_of_basis] + list(fc_neurons)

        self.atom_embedding = AtomTypeEmbedding(self.irreps_embedding, RESIDUE_CLASSES)
        self.radial_basis = GaussianRBF(number_of_basis, cutoff=max_radius)
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            self.irreps_embedding, self.irreps_edge_attr, fc_neurons, GRAPH_AVG_DEGREE)

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(EquivariantBlock(
                irreps_node_input=self.irreps_embedding, irreps_node_attr=o3.Irreps('1x0e'),
                irreps_edge_attr=self.irreps_edge_attr,
                irreps_node_output=self.irreps_embedding if i != num_layers - 1 else irreps_feature,
                fc_neurons=fc_neurons, irreps_head=o3.Irreps(irreps_head), num_heads=num_heads, irreps_pre_attn=None,
                rescale_degree=False, nonlinear_message=True, alpha_drop=alpha_drop, proj_drop=0.0,
                drop_path_rate=0.0, irreps_mlp_mid=o3.Irreps(irreps_mlp_mid), norm_layer=norm_layer,
                cross_attention=True))

        self.final_norm = make_norm_layer(norm_layer)(irreps_feature)
        self.projection = nn.Sequential(
            EquivariantLinear(irreps_feature, irreps_feature, rescale=True),
            EquivariantActivation(irreps_feature, acts=[nn.SiLU()]),
            EquivariantLinear(irreps_feature, o3.Irreps(f'{out_dim}x0e'), rescale=True))
        self.apply(self._reset_parameters)

    @staticmethod
    def _reset_parameters(m):
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _node_embedding(self, pos, batch, seq):
        src, dst = radius_graph(pos, r=self.max_radius, batch=batch, max_num_neighbors=1000)
        vec = pos.index_select(0, src) - pos.index_select(0, dst)
        sh = o3.spherical_harmonics(l=self.irreps_edge_attr, x=vec, normalize=True, normalization='component')
        atom_emb, _, _ = self.atom_embedding(seq)
        rbf = self.radial_basis(vec.norm(dim=1))
        feat = atom_emb + self.edge_degree_embedding(atom_emb, sh, rbf, src, dst, batch)
        return feat, src, dst, sh, rbf

    def forward(self, pos_a, batch_a, seq_a, pos_b, batch_b, seq_b):
        """返回 (h_a, h_b)，各为 [n, out_dim]。

        注意链角色固定：第 2 组参数（pos_b/...）先编码，跨链注意力把它作为第 1 条链；
        两条链的先后顺序不可交换（沿用原实现的约定）。
        """
        feat_b, src_b, dst_b, sh_b, rbf_b = self._node_embedding(pos_b, batch_b, seq_b)
        feat_a, src_a, dst_a, sh_a, rbf_a = self._node_embedding(pos_a, batch_a, seq_a)
        attr_b = torch.ones_like(feat_b.narrow(1, 0, 1))
        attr_a = torch.ones_like(feat_a.narrow(1, 0, 1))
        for blk in self.layers:
            feat_b, feat_a = blk(node_input1=feat_b, node_attr1=attr_b, edge_src1=src_b, edge_dst1=dst_b,
                                 edge_attr1=sh_b, edge_scalars1=rbf_b, batch1=batch_b,
                                 node_input2=feat_a, node_attr2=attr_a, edge_src2=src_a, edge_dst2=dst_a,
                                 edge_attr2=sh_a, edge_scalars2=rbf_a, batch2=batch_a)
        return (self.projection(self.final_norm(feat_a, batch=batch_a)),
                self.projection(self.final_norm(feat_b, batch=batch_b)))


class PairMixtureHead(nn.Module):
    """concat[h_ligand, h_receptor] → (pi, sigma, mu)。LayerNorm 而非 BatchNorm：

    输出只依赖这一对残基本身，不依赖同批的其他对，跨位姿才可比。
    """

    def __init__(self, dim=128, mixtures=6, dropout=0.15):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.ELU(), nn.Dropout(p=dropout))
        self.pi_logits = nn.Linear(dim, mixtures)
        self.scale_logits = nn.Linear(dim, mixtures)
        self.center_logits = nn.Linear(dim, mixtures)

    def forward(self, h_a, h_b, rb=None, ra=None, chunk=40000):
        """→ pi, sigma, mu [P, K]。行主序：行 = 配体（B 链）残基，列 = 受体（A 链）残基。"""
        n_b, n_a = h_b.shape[0], h_a.shape[0]
        pis, sgs, mus = [], [], []
        for s in range(0, n_b * n_a, chunk):
            idx = torch.arange(s, min(s + chunk, n_b * n_a), device=h_a.device)
            r, c = (rb[idx], ra[idx]) if rb is not None else (idx // n_a, idx % n_a)
            x = torch.cat([h_b[r], h_a[c]], dim=-1)
            z = self.trunk(x)
            pis.append(F.softmax(self.pi_logits(z), -1))
            sgs.append(F.elu(self.scale_logits(z)) + 1.1)
            mus.append(F.elu(self.center_logits(z)) + 1)
        return torch.cat(pis), torch.cat(sgs), torch.cat(mus)


def pair_nll(pi, sigma, mu, d):
    """逐对负对数似然 [P]。"""
    logp = Normal(mu, sigma).log_prob(d[:, None] + 1e-10) + torch.log(pi + 1e-10)
    return -torch.logsumexp(logp, dim=-1)


def softmin_energy(nll_values, tau, ceiling=10.0):
    """E = −tau·log( mean exp(−clamp(NLL, ceiling)/tau) )。tau→∞ 退化为均值。"""
    c = torch.clamp(nll_values, max=ceiling)
    tau = tau.clamp(min=0.05, max=50.0)
    m = c.min()
    return -(tau * torch.log(torch.exp(-(c - m) / tau).mean()) - m)


def masked_softmin_energy(nll_selected, n_selected, n_total, tau, ceiling=10.0):
    """与 ``softmin_energy`` 等价，但只对选中的对算 NLL，其余按 clamp(NLL)=ceiling 处理。

    推导：E = −tau·log[ (Σ_sel e^(−c_i/tau) + N_far·e^(−ceiling/tau)) / N_total ]
             = ceiling − tau·log[ (Σ_sel e^(−(c_i−ceiling)/tau) + N_far) / N_total ]

    训练时只取 d ≤ 10 Å 的对（约 300–600 个），n_total 为全部残基对数（约 4 万），
    pair 侧计算量降约 100 倍，且与评估口径完全一致。
    """
    tau = tau.clamp(min=0.05, max=50.0)
    c = torch.clamp(nll_selected, max=ceiling)
    far = float(max(n_total - n_selected, 0))
    z = torch.exp(-(c - ceiling) / tau).sum() + far
    return ceiling - tau * torch.log(z / float(n_total))
