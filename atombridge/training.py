"""AtomBridge 训练逻辑。

两种训练阶段：
  - ``native``    只用天然结构，loss = 接触对（最小重原子距离 ≤ 8 Å）的 mean NLL。
  - ``perturbed`` 加刚体扰动负例，loss = 排序项 + 密度拟合项。

数据读取的是预计算张量缓存（``data/pose_cache``、``data/perturbation_cache``），
不解析 PDB、不做图缓存：每个位姿都必须重新编码，因为跨链注意力让表示依赖两链的相对摆放。
"""
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from atombridge import PROJECT_ROOT
from atombridge.model import (BridgeEncoder, PairMixtureHead,
                              masked_softmin_energy, pair_nll)

POSE_CACHE = f'{PROJECT_ROOT}/data/pose_cache'
PERTURB_CACHE = f'{PROJECT_ROOT}/data/perturbation_cache'
CONTACT = 8.0          # 天然结构上算 NLL 的距离窗口（Å）
SELECT = 10.0          # 算能量时选哪些对，其余按 ceiling 补常数
NLL_CEILING = 10.0
MARGIN = 0.1
RANK_WEIGHT = 1.0
NLL_WEIGHT = 0.1


def load_pose_cache(split, limit=0):
    """→ {文件编号: tensor}。

    **必须按文件编号索引**：构建阶段会跳过链长超限的样本，编号有空洞，
    用列表下标会让负例配到别的复合物上。
    """
    out = {}
    for f in sorted(Path(f'{POSE_CACHE}/{split}').glob('*.pt')):
        i = int(f.stem)
        if limit and i >= limit:
            break
        out[i] = torch.load(f, map_location='cpu', weights_only=False)
    print(f'{split}: {len(out)} 个样本入内存', flush=True)
    return out


def load_perturbations(split, limit=0):
    """扰动负例缓存 → {样本编号: tensor}；同样按文件名编号索引。"""
    out, total = {}, 0
    for f in sorted(Path(f'{PERTURB_CACHE}/{split}').glob('*.pt')):
        total += 1
        i = int(f.stem)
        if limit and i >= limit:
            break
        out[i] = torch.load(f, map_location='cpu', weights_only=False)
    print(f'{split}: {len(out)}/{total} 个负例可用', flush=True)
    return out


def stack_poses(data, ids):
    """把若干复合物拼成一次前向的输入（仅天然位姿）。"""
    receptor_ca = torch.cat([data[i]['receptor_ca'] for i in ids])
    receptor_seq = torch.cat([data[i]['receptor_seq'].long().clamp(max=20) for i in ids])
    ligand_ca = torch.cat([data[i]['ligand_ca'] for i in ids])
    ligand_seq = torch.cat([data[i]['ligand_seq'].long().clamp(max=20) for i in ids])
    ra = torch.cat([torch.full((data[i]['receptor_len'],), k, dtype=torch.long) for k, i in enumerate(ids)])
    rb = torch.cat([torch.full((data[i]['ligand_len'],), k, dtype=torch.long) for k, i in enumerate(ids)])
    return receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq


def assemble_poses(data, perturb, ids, n_perturb, device):
    """把 B 个天然结构 + 各自的 n_perturb 个负例拼成一次前向的输入。

    只保留负例齐全的样本，保证线性下标 = b*(1+n_perturb) + g 精确成立。
    """
    use = ([i for i in ids if i in perturb and all(f'ligand_ca_{g}' in perturb[i] for g in range(n_perturb))]
           if n_perturb else list(ids))
    if not use:
        return None
    A, SA, B, SB, BA, BB, D = [], [], [], [], [], [], []
    for i in use:
        n_a, n_b = int(data[i]['receptor_len']), int(data[i]['ligand_len'])
        for g in range(1 + n_perturb):
            ligand_ca = data[i]['ligand_ca'] if g == 0 else perturb[i][f'ligand_ca_{g - 1}']
            distances = data[i]['distances'] if g == 0 else perturb[i][f'distances_{g - 1}']
            A.append(data[i]['receptor_ca'])
            SA.append(data[i]['receptor_seq'].long().clamp(max=20))
            B.append(ligand_ca)
            SB.append(data[i]['ligand_seq'].long().clamp(max=20))
            D.append(distances.float().reshape(-1))
            BA.append(torch.full((n_a,), len(BA), dtype=torch.long))
            BB.append(torch.full((n_b,), len(BB), dtype=torch.long))
    cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
    return (cat(A), cat(BA), cat(SA), cat(B), cat(BB), cat(SB),
            [d.to(device) for d in D], len(use), 1 + n_perturb)


def perturbation_ranking_loss(encoder, head, tau, data, perturb, ids, device, n_perturb=1,
                              contact=CONTACT, select=SELECT, ceiling=NLL_CEILING):
    """一次前向：算每个位姿的能量 + 天然位姿的 NLL。

        L = RANK_WEIGHT * softplus(MARGIN − (E_负例 − E_天然)) + NLL_WEIGHT * NLL(天然)
    """
    inp = assemble_poses(data, perturb, ids, n_perturb, device)
    if inp is None:
        return None
    receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq, D, n_batch, stride = inp
    h_a, h_b = encoder(receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq)

    energies, nll_terms = [], []
    for p, d in enumerate(D):
        n_a, n_b = int((ra == p).sum()), int((rb == p).sum())
        sel = torch.where(d <= select)[0]
        if sel.numel() < 8:
            energies.append(torch.full((), float('nan'), device=d.device))
            continue
        pi, sg, mu = head(h_b[rb == p], h_a[ra == p])
        nl = pair_nll(pi[sel], sg[sel], mu[sel], d[sel])
        energies.append(masked_softmin_energy(nl, sel.numel(), n_a * n_b, tau, ceiling=ceiling))
        if p % stride == 0:                    # 天然位姿：再算一次密度拟合项
            kn = torch.where(d <= contact)[0]
            if kn.numel() >= 8:
                nll_terms.append(pair_nll(pi[kn], sg[kn], mu[kn], d[kn]).mean())
    energies = torch.stack(energies).view(n_batch, stride)

    rank_terms = []
    for b in range(n_batch):
        if torch.isnan(energies[b, 0]):
            continue
        for g in range(1, stride):
            if torch.isnan(energies[b, g]):
                continue
            rank_terms.append(F.softplus(MARGIN - (energies[b, g] - energies[b, 0])))
    l_rank = torch.stack(rank_terms).mean() if rank_terms else torch.zeros((), device=device, requires_grad=True)
    l_nll = torch.stack(nll_terms).mean() if nll_terms else torch.zeros((), device=device, requires_grad=True)
    return RANK_WEIGHT * l_rank + NLL_WEIGHT * l_nll, l_rank.item(), l_nll.item()


def native_nll_loss(encoder, head, data, ids, device, contact=CONTACT):
    """天然结构上、接触对的 mean NLL。"""
    receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq = stack_poses(data, ids)
    h_a, h_b = encoder(receptor_ca.to(device), ra.to(device), receptor_seq.to(device),
                       ligand_ca.to(device), rb.to(device), ligand_seq.to(device))
    losses = []
    for k, i in enumerate(ids):
        d = data[i]['distances'].float().to(device).reshape(-1)
        keep = torch.where(d <= contact)[0]
        if keep.numel() < 8:
            continue
        pi, sg, mu = head(h_b[rb == k], h_a[ra == k])
        losses.append(pair_nll(pi[keep], sg[keep], mu[keep], d[keep]).mean())
    if not losses:
        return None
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate_validation(encoder, head, tau, data, device, bs=2, max_n=600):
    """按编号取前 max_n 个样本算验证 NLL。"""
    encoder.eval(); head.eval()
    keys = sorted(data)[:max_n]
    total, count = 0.0, 0
    for b0 in range(0, len(keys), bs):
        ids = keys[b0:b0 + bs]
        loss = native_nll_loss(encoder, head, data, ids, device)
        if loss is not None:
            total += loss.item() * len(ids)
            count += len(ids)
    return total / max(count, 1)


class BridgeRanker(torch.nn.Module):
    """编码器 + 混合密度头 + 温度 tau 的组合模块。

    tau 必须放进模块里：留在外面时，DDP 不会同步它的梯度。
    """

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.tau = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq):
        return self.encoder(receptor_ca, ra, receptor_seq, ligand_ca, rb, ligand_seq)


def init_distributed():
    """torchrun 会设 LOCAL_RANK；单卡直接跑时不初始化。"""
    if 'LOCAL_RANK' not in os.environ:
        return 0, 1, 'cuda:0' if torch.cuda.is_available() else 'cpu'
    dist.init_process_group(backend='nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    return rank, world, f'cuda:{local}'


def train(args):
    rank, world, device = init_distributed()
    main_proc = rank == 0
    log = print if main_proc else (lambda *x, **k: None)

    torch.manual_seed(43)
    encoder = BridgeEncoder(out_dim=128)
    head = PairMixtureHead(dim=128)
    model = BridgeRanker(encoder, head).to(device)
    start_ep = 0

    if args.resume and Path(args.resume).exists():
        sd = torch.load(args.resume, map_location=device)
        model.encoder.load_state_dict(sd['encoder']); model.head.load_state_dict(sd['head'])
        model.tau.data.fill_(float(sd.get('tau', 1.0)))
        start_ep = int(sd.get('epoch', 0))
        log(f'恢复 {args.resume}：epoch {start_ep}，tau={model.tau.item():.3f}')
    elif args.initialize_from and Path(args.initialize_from).exists():
        sd = torch.load(args.initialize_from, map_location=device)
        model.encoder.load_state_dict(sd['encoder']); model.head.load_state_dict(sd['head'])
        model.tau.data.fill_(float(sd.get('tau', 1.0)))
        log(f'从 {args.initialize_from} 初始化（tau={model.tau.item():.3f}）')

    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device], find_unused_parameters=True)
    raw = model.module if world > 1 else model

    encoder_p = [] if args.freeze_encoder else list(raw.encoder.parameters())
    log(f'编码器 {sum(p.numel() for p in raw.encoder.parameters()):,}'
        f'（{"冻结" if args.freeze_encoder else "训练"}）｜头 {sum(p.numel() for p in raw.head.parameters()):,}'
        f'｜阶段 {args.phase}｜{world} 卡')

    train_set, valid_set = load_pose_cache('train', args.sample_limit), load_pose_cache('valid', args.sample_limit)
    perturb_train = perturb_valid = None
    if args.phase == 'perturbed':
        perturb_train = load_perturbations('train', args.sample_limit)
        perturb_valid = load_perturbations('valid', args.sample_limit)

    # 只保留负例齐全的样本：若在循环里跳过，各 rank 的 backward 次数会不同，DDP 会卡死。
    keys = np.array(sorted(train_set))
    if args.phase == 'perturbed':
        keys = np.array([i for i in keys
                         if i in perturb_train and all(f'ligand_ca_{g}' in perturb_train[i]
                                                       for g in range(args.perturbations))])
    log(f'可用于 {args.phase} 的样本 {len(keys)}')

    opt = torch.optim.AdamW([{'params': encoder_p, 'lr': args.encoder_lr},
                             {'params': list(raw.head.parameters()) + [raw.tau], 'lr': args.head_lr}],
                            weight_decay=1e-4)
    params = encoder_p + list(raw.head.parameters()) + [raw.tau]
    best = 1e9
    for ep in range(start_ep, args.epochs):
        model.train()
        # 每个 rank 取等长的一段，保证各 rank 的 step 数完全一致
        perm = np.random.default_rng(ep).permutation(len(keys))
        per = len(perm) // world
        mine = keys[perm[rank * per:(rank + 1) * per]]
        run, rr, rn, t0, step = [], [], [], time.time(), 0
        opt.zero_grad()
        for b0 in range(0, len(mine), args.batch_size):
            ids = [int(i) for i in mine[b0:b0 + args.batch_size]]
            if args.phase == 'perturbed':
                out = perturbation_ranking_loss(raw.encoder, raw.head, raw.tau, train_set, perturb_train,
                                                ids, device, args.perturbations)
                if out is None:
                    continue
                l, lr_, ln_ = out
                rr.append(lr_); rn.append(ln_)
            else:
                l = native_nll_loss(raw.encoder, raw.head, train_set, ids, device)
                if l is None:
                    continue
            (l / args.accumulate).backward()
            run.append(l.item()); step += 1
            if step % args.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step(); opt.zero_grad()
            if step % 200 == 0:
                extra = f' | rank {np.mean(rr[-200:]):.4f} pair_nll {np.mean(rn[-200:]):.4f}' if rr else ''
                log(f'  ep{ep + 1} {b0 + len(ids)}/{len(mine)} loss {np.mean(run[-200:]):.4f}{extra} '
                    f'{(time.time() - t0) / 60:.1f} min')
        if step % args.accumulate:
            opt.step(); opt.zero_grad()
        vl = evaluate_validation(raw.encoder, raw.head, raw.tau, valid_set, device, max_n=600)
        extra = f' | rank {np.mean(rr):.4f} pair_nll {np.mean(rn):.4f}' if rr else ''
        log(f'epoch {ep + 1}: train {np.mean(run):.4f} | valid pair_nll {vl:.4f} | tau {raw.tau.item():.3f}'
            f'{extra} ({(time.time() - t0) / 60:.1f} min)')
        if main_proc:
            sd = {'encoder': raw.encoder.state_dict(), 'head': raw.head.state_dict(),
                  'tau': raw.tau.item(), 'epoch': ep + 1}
            if args.save_every and (ep + 1) % args.save_every == 0:
                torch.save(sd, f'{args.output}.ep{ep + 1}')
            if vl < best:
                best = vl
                torch.save(sd, args.output)
                log(f'  → {args.output}')
    log(f'best valid pair_nll {best:.4f}')
    if world > 1:
        dist.barrier(); dist.destroy_process_group()
