# AtomBridge

蛋白复合物位姿打分：跨链等变图编码器 + 残基对混合密度头，用 softmin 池化把逐对负对数似然
聚合成一个与位姿可比的能量。

## 仓库包含什么

| 内容 | 是否在仓库内 | 说明 |
|---|---|---|
| 代码 `atombridge/`、`scripts/`、`tests/` | ✅ | 4.3k 行，不依赖其他项目 |
| 依赖说明 `environment.md` | ✅ | 完整版本表 |
| 指标汇总 `results/RESULTS.md`、`all_scorers_*.csv`、`*_per_target.csv` | ✅ | 可直接复核 |
| 逐位姿分数 `results/scores/`、`results/*_scores.csv` | ❌ | 合计约 21 MB，按第 5 步自行生成 |
| 训练缓存 `data/{index,manifests,pose_cache,perturbation_cache}` | 📦 Release | [`train-cache-v1`](https://github.com/nan20251/AtomBridge/releases/tag/train-cache-v1)，510 MB，解压即训 |
| 评估集 `data/foldbench/` | 📦 Release | [`foldbench-data-v1`](https://github.com/nan20251/AtomBridge/releases/tag/foldbench-data-v1)，1.2 GB |
| 原始结构 `data/dips/pdbs` | ❌ | 8.7 GB，仅重建缓存时需要，来自 [Zenodo](https://zenodo.org/uploads/13881778) |
| 权重 `weights/` | ❌ | 由第 4 步训练得到，约 16 MB |
| 运行产物 `outputs/`、`logs/` | ❌ | 可再生产物 |

## 方法

给定一个复合物的两条链（A = 受体，B = 配体）：

1. **编码**：`BridgeEncoder` 在每条链内部建 8 Å 半径图，6 个 `EquivariantBlock`，
   每个块内做一次双向跨链注意力。因此表示依赖两链的相对摆放——**每个位姿都必须重新编码**，
   不能按靶标缓存。
2. **逐对分布**：`PairMixtureHead` 对每个残基对 `concat[h_ligand, h_receptor]` 输出
   6 分量高斯的 `(pi, sigma, mu)`，建模两残基的最小重原子距离。
3. **聚合**：

   ```
   E = −tau · log( mean_S exp(−clamp(NLL, ceiling) / tau) )
   ```

   残基对集合 S 取全部残基对（与位姿无关），tau 是温度：tau→∞ 退化为算术均值，
   tau→0 退化为「拟合得最好的那一对」。打分时按能量升序排名。

## 目录结构

```
AtomBridge/
├── atombridge/
│   ├── model.py          编码器、混合密度头、pair_nll / softmin_energy / masked_softmin_energy
│   ├── geometry.py       残基间最小重原子距离（KD 树）
│   ├── structure.py      PDB 解析与残基类型编码
│   ├── poses.py          姿态缓存构建
│   ├── perturb.py        刚体扰动负例
│   ├── training.py       两阶段训练、验证、DDP
│   ├── manifest.py       DIPS 索引构建
│   └── equivariant/      等变注意力块、张量积、归一化、径向基、dropout
├── scripts/
│   ├── build_dips_manifest.py    DIPS .dill → 训练/验证索引
│   ├── build_pose_cache.py       索引 → 姿态张量缓存
│   ├── make_negatives.py         姿态缓存 → 扰动负例
│   ├── train.py                  训练入口（native / perturbed）
│   ├── build_eval_manifest.py    位姿目录 + 受体目录 → 打分清单
│   ├── export_sample_list.py     训练索引 → 人读样本清单 CSV
│   ├── score_poses.py            打分
│   ├── evaluate.py               成功率（SR@N）与 Top-1 DockQ
│   ├── relocate.py               改写索引/清单里的路径前缀（迁移用）
│   └── slurm/                    Slurm 提交脚本
├── tests/
│   ├── self_check.py             数值与形状自检（不需要外部数据）
│   └── test_isolation.py         独立性自检（不依赖其他项目）
├── data/                         index / pose_cache / perturbation_cache / manifests
│   ├── dips/                     训练结构（66,962 个 PDB，8.7 GB）
│   ├── index/                    训练/验证索引（26,785 + 6,696 对，已指向项目内路径）
│   ├── pose_cache/               姿态张量缓存（24,632 / 6,150）
│   ├── perturbation_cache/       扰动负例（17,037 / 4,267）
│   ├── foldbench/                评估测试集（231 靶标 × 200 位姿，5.5 GB）
│   └── manifests/train_samples.csv   训练样本清单（33,481 行，相对路径）
├── results/                      打分器指标汇总与逐靶标结果（见 results/RESULTS.md）
├── docs/meeting_v9_v10_v11.md    v9 / v10 / v11 对比与结果（组会用）
├── weights/  outputs/  logs/
```

---

## 第 1 步：搭环境

集群上用 conda。三个注意点：Python 必须 3.9（`torch_cluster` 的 wheel 只到 3.9 前后）、
torch 必须是 1.13.1+cu117（`torch_scatter` 的 CUDA 扩展与之绑定）、所有下载走代理。

### 1.1 配置代理（按需）

仓库不记录任何内网代理地址。若所在网络需要代理才能访问 PyPI / conda-forge，
按自己的环境导出（下面是占位符）：

```bash
export HTTP_PROXY=http://<proxy-host>:<port>
export HTTPS_PROXY=http://<proxy-host>:<port>
export ALL_PROXY=http://<proxy-host>:<port>
export NO_PROXY=localhost,127.0.0.1
```

### 1.2 用 conda 新建环境

```bash
conda create -n atombridge python=3.9 -y
conda activate atombridge
```

如果机器上已有等价环境（torch 1.13.1+cu117、torch_cluster 1.6.1、torch_scatter 2.1.1、
e3nn 0.5.1、torch_geometric 2.5.2），可以跳过 1.3、1.4，直接 `conda activate` 那个环境。

### 1.3 装 PyTorch

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
    --extra-index-url https://download.pytorch.org/whl/cu117
```

### 1.4 装图计算扩展与其余依赖

`torch_scatter` / `torch_cluster` 必须与 torch 版本严格匹配，用 PyG 的预编译 wheel：

```bash
pip install torch-scatter==2.1.1 torch-cluster==1.6.1 \
    -f https://data.pyg.org/whl/torch-1.13.1+cu117.html

pip install torch-geometric==2.5.2 e3nn==0.5.1 \
    MDAnalysis==2.7.0 scipy==1.13.1 numpy==1.23.5 \
    pandas==2.2.2 joblib==1.4.2 dill
```

完整版本表见 `environment.md`。

### 1.5 验证环境

```bash
cd /path/to/AtomBridge
PYTHONPATH=. python tests/self_check.py
```

预期输出 7 行 `ok ...` 加 `all checks passed`。这一步不读任何外部数据。

---

## 第 2 步：准备数据

数据不随仓库发布（约 21 GB，见开头「仓库包含什么」）。代码与数据目录无耦合：
放哪里都行，用参数指过去。所有数据以「成对 PDB」组织：A = 受体，B = 配体。

### 2.1 训练集：DIPS-Plus

训练所需的文件如下：

```
data/dips/pdbs/<子目录>/<pair>_{A,B}.pdb   66,962 个 PDB（8.7 GB，仅重建缓存时需要）
data/index/train.pkl                       26,785 对
data/index/valid.pkl                        6,696 对
data/pose_cache/                           已建好的姿态张量（24,632 / 6,150）
data/perturbation_cache/                   已生成的扰动负例（17,037 / 4,267）
```

**最快路径：下载训练缓存 Release**（510 MB），解压即训，不用碰 Zenodo：

```bash
# https://github.com/nan20251/AtomBridge/releases/tag/train-cache-v1
tar xzf train-cache.tar.gz -C /path/to/AtomBridge
# 得到 data/index、data/manifests、data/pose_cache、data/perturbation_cache

# 校验（期望 4f14cdabb9b97114cfabfec50d97488aef2bd4252aa9be45931cfc52cf3595e1）
sha256sum train-cache.tar.gz
```

`scripts/train.py` 只读 `pose_cache` 与 `perturbation_cache`，所以这份缓存足够从第 4 步
直接开训，**第 3 步整步可以跳过**。原始结构 `data/dips/pdbs` 不在包内，只有重建缓存时才需要。

若要从原始数据重建：DIPS-Plus 的 `.dill` 复合物上游记录是

```
https://zenodo.org/uploads/13881778
```

脚本递归查找 `.dill`，布局没有要求：

```
/path/to/dips/
└── <任意子目录>/*.dill
```

注意：重新跑 `build_dips_manifest.py` 会按种子重新划分 train/valid，
得到的划分与内置索引**不同**；沿用内置数据时不要重新建索引。

### 2.2 评估集：FoldBench（ZDOCK decoy）

需要三部分，脚本对**文件命名**有要求：

| 内容 | 布局要求 | 说明 |
|---|---|---|
| 受体 A | `<receptor-dir>/<target>/<pdb>_r_b.pdb` | `<pdb>` 是靶标名第一个下划线前的部分 |
| 配体位姿 B | `<decoy-dir>/<target>/ligand.<rank>.pdb` | `rank` 为整数，按它排序 |
| DockQ 标签 | `<dockq-dir>/<target>_dockq.csv` | 两列：`rank`、`DockQ` |

decoy 自己生成也可以：先用 ZDOCK 对每个靶标跑对接，再算每个位姿的 DockQ，
只要最终满足上表的命名即可。文件夹位置随意，建清单时用参数指定。

**本工作使用的评估子集**（231 靶标 × 前 200 个 decoy，原始 5.5 GB）**不放进 git 历史**，
以压缩包形式发布在本仓库的 Release 附件里：

```bash
# 1. 从 Release 下载 foldbench.tar.gz（约 1.2 GB）
#    https://github.com/nan20251/AtomBridge/releases

# 2. 校验（期望 ebb67a29e9e38e93fee70d001703d6f2b2493a1baf9d351346cb2d69edad2676）
sha256sum foldbench.tar.gz

# 3. 解压到项目根目录，会得到 data/foldbench/{receptors,decoys,dockq}
tar xzf foldbench.tar.gz -C /path/to/AtomBridge/data
```

解压后布局如下（231 个受体、46,200 个位姿、231 个 DockQ 表）：

```
data/foldbench/
├── receptors/<target>/<pdb>_r_b.pdb        231 个受体
├── decoys/<target>/ligand.<rank>.pdb       46,200 个位姿
└── dockq/<target>_dockq.csv                231 个 DockQ 表
```

选了哪些靶标、哪些位姿，由 `data/manifests/foldbench.pkl` 决定（下文 5.1 生成）。
如果想换更大的池子（例如每靶标全部 4,010 个 decoy，279 靶标约 200 GB），
把数据放到别处、用参数指过去即可，代码不依赖这份内置副本。

### 2.3 评估集：PPI-Benchmark（可选）

布局是每靶标一对链文件，与 2.2 不同：

```
<root>/<pdbid>/decoy_<N>_chainA.pdb
<root>/<pdbid>/decoy_<N>_chainB.pdb
```

需要折成 manifest（键 `pdb_ids` / `files_a` / `files_b`），几行代码即可：

```python
import joblib
from pathlib import Path

rows = []
for d in sorted(Path('<root>').iterdir()):
    for a in sorted(d.glob('decoy_*_chainA.pdb')):
        rows.append((d.name, str(a), str(a).replace('chainA', 'chainB')))
joblib.dump({'pdb_ids': [r[0] for r in rows],
             'files_a': [r[1] for r in rows],
             'files_b': [r[2] for r in rows]}, 'ppibench.pkl')
```

### 2.4 迁移到新服务器

整个 `data/` 可以直接带走（训练结构 8.7 GB + 缓存 6.9 GB + 测试集 5.5 GB，合计约 21 GB），
带走后**不需要重跑任何构建步骤**，改一下索引里的路径前缀即可开训。

1. 拷代码与 `data/`。`weights/`、`outputs/`、`logs/` 是可再生产物，不用带。
2. 按第 1 步在新机器上建环境。
3. **索引里存的是绝对路径**，改写前缀：

   ```bash
   python scripts/relocate.py \
       --from /old/server/AtomBridge/data --to /new/server/AtomBridge/data \
       --files data/index/train.pkl data/index/valid.pkl data/manifests/foldbench.pkl
   ```

   `data/manifests/train_samples.csv` 里是相对路径，不用改；
   `data/foldbench/` 若路径变了，也可以直接重跑 5.1 重建清单。
4. 验证：

   ```bash
   python tests/self_check.py
   python tests/test_isolation.py
   python scripts/train.py --phase perturbed --epochs 1 --sample-limit 32 \
       --output /tmp/smoke.pt          # 能跑通即可
   ```

---

## 第 3 步：构建训练数据

项目已附带 `data/index/`、`data/pose_cache/`、`data/perturbation_cache/`，
**用内置数据训练时这一步不用做**，直接从第 4 步开始。只有换数据或清空了缓存才需要重跑。

所有命令都在项目根目录下执行。`AtomBridge/data/` 的产出可以随时删掉重建。

### 3.1 建索引

```bash
python scripts/build_dips_manifest.py \
    --dips-dir /path/to/dips \
    --out-dir data \
    --val-ratio 0.2 \
    --jobs 12
```

产出 `data/index/train.pkl`、`data/index/valid.pkl`，同时把成对 PDB 写到
`data/dips/pdbs/<子目录>/<pair>_{A,B}.pdb`。内部按 CB 距离过滤：最近距离 > 30 Å、
界面为空、界面残基 > 200 的复合物会被跳过。

### 3.2 导出训练样本清单

索引是 pickle，不便于查看。导出一份同样内容的人读表格：

```bash
python scripts/export_sample_list.py \
    --index-dir data/index \
    --output data/manifests/train_samples.csv
```

| 列 | 含义 |
|---|---|
| `split` | `train` 或 `valid` |
| `target` | DIPS 复合物名（如 `4e1v.pdb1_0`） |
| `receptor_a` | 受体链 PDB 的绝对路径 |
| `ligand_b` | 配体链 PDB 的绝对路径 |

当前附带的一份是 33,481 行（train 26,785 / valid 6,696），可直接对照训练用了哪些复合物。
换了数据目录后需要重新导出，否则路径是旧的。

### 3.3 建姿态缓存

```bash
python scripts/build_pose_cache.py --workers 24
```

产出 `data/pose_cache/{train,valid}/{编号}.pt`，每个文件含两链 CA/CB/序列与
天然位姿的最小重原子距离矩阵。链长超过 420 的复合物会被跳过，所以**编号不连续**，
读取时按编号索引（代码里已处理）。

### 3.4 生成扰动负例

```bash
python scripts/make_negatives.py --workers 24 --count 2 --seed 43
```

产出 `data/perturbation_cache/{train,valid}/{编号}.pt`。全量约 8 分钟（24 进程）。

规则：只扰动配体，绕配体重心旋转 2–26°、平移 0.5–5 Å，重算距离矩阵，
拒绝最近接触 < 2.0 Å 的位姿，最多重抽 25 次。界面过紧的复合物可能 25 次全失败，
这类样本不会进入 `perturbed` 阶段——所以该阶段只覆盖约 69% 的可解析样本。

可以先小规模验证流程：

```bash
python scripts/build_pose_cache.py --workers 4 --limit 12
python scripts/make_negatives.py --workers 4 --count 2 --limit 12
```

---

## 第 4 步：训练

两阶段。`native` 只用天然结构学「真实界面长什么样」，`perturbed` 加负例学排序。

### 4.1 阶段一：native

```bash
python scripts/train.py \
    --phase native \
    --epochs 20 \
    --batch-size 2 \
    --accumulate 8 \
    --output weights/native.pt \
    --save-every 1
```

损失 = 接触对（距离 ≤ 8 Å）的 mean NLL。有效 batch = 2 × 8 = 16。

### 4.2 阶段二：perturbed

从阶段一的权重初始化：

```bash
python scripts/train.py \
    --phase perturbed \
    --epochs 30 \
    --batch-size 2 \
    --accumulate 8 \
    --perturbations 2 \
    --initialize-from weights/native.pt \
    --output weights/ranking.pt \
    --save-every 1
```

损失 = `softplus(0.1 − (E_负例 − E_天然))` + `0.1 × NLL(天然)`。
`tau` 在这一阶段可学习，初值 1.0；训完通常在 0.83 左右。

### 4.3 常用参数

| 参数 | 作用 |
|---|---|
| `--sample-limit N` | 只用编号 < N 的样本（冒烟） |
| `--freeze-encoder` | 冻结编码器，只训头 |
| `--resume FILE` | 恢复权重 + tau + epoch（**不恢复优化器状态**） |
| `--encoder-lr` / `--head-lr` | 默认 1e-4 / 3e-4 |

checkpoint 顶层键为 `{encoder, head, tau, epoch}`。

---

## 第 5 步：打分

### 5.1 建评估清单

把三个路径指向自己的测试集：

```bash
python scripts/build_eval_manifest.py \
    --decoy-dir data/foldbench/decoys \
    --receptor-dir data/foldbench/receptors \
    --dockq-dir data/foldbench/dockq \
    --output data/manifests/foldbench.pkl
```

如果用自己那份数据，把三个路径换成对应目录即可。

注意：上面用的是**相对路径**，清单里存的就是相对路径，所以打分命令要在项目根目录下执行。
想从任何目录都能跑，建清单时传绝对路径。

产出 `data/manifests/foldbench.pkl`（打分用）和 `foldbench_labels.pkl`（评估用，
与前者逐行对应，无标签记 −1）。

PPI-Benchmark 直接复用现成的清单，跳过这一步。

### 5.2 打分

```bash
python scripts/score_poses.py \
    --manifest data/manifests/foldbench.pkl \
    --weights weights/ranking.pt \
    --output outputs/foldbench_scores.csv
```

输出列：

| 列 | 含义 |
|---|---|
| `target` | 靶标名 |
| `energy` | softmin 聚合能量（越小越好） |
| `energy_avg` | tau→∞ 的算术均值 |
| `near_pairs` | 距离 ≤ 8 Å 的残基对数 |
| `score` | `-energy`（越大越好） |
| `score_avg` | `-energy_avg` |

CPU 上每个位姿都要重编码，很慢；上 GPU 用 `scripts/slurm/submit_score.sh`。
快速冒烟：`--target-limit 3`。

### 5.3 算指标

```bash
python scripts/evaluate.py \
    --scores outputs/foldbench_scores.csv \
    --labels data/manifests/foldbench_labels.pkl \
    --per-target outputs/foldbench_per_target.csv
```

口径：分母固定为标签文件里的全部靶标；某靶标在打分结果里缺失或行数对不上，**记 0 分不剔除**；
同分用固定种子随机打破；DockQ 阈值默认 0.23（`--threshold` 可改）。
输出 `SR@1/5/10/50/100` 与 `Top-1 DockQ`。

---

## 第 6 步：提交到 Slurm

`scripts/slurm/` 下的脚本路径都按脚本自身位置推导项目根，只需改分区名和环境名：

```bash
cd scripts/slurm
yhbatch submit_negatives.sh        # 3.3 负例
yhbatch submit_native_full.sh      # 4.1 阶段一
yhbatch submit_perturbed_full.sh   # 4.2 阶段二
MANIFEST=/abs/path/manifests/foldbench.pkl OUT=outputs/foldbench.csv yhbatch submit_score.sh
```

脚本内部的集群相关项只有两处：分区名 `#SBATCH -p`，以及 conda 环境名
（`CONDA_ENV` 可覆盖，默认 `atombridge`；conda 路径用 `CONDA_BASE` 覆盖）。

---

## 结果

`results/` 里附带了**在这两个基准上测过的全部打分器的指标汇总**（FoldBench 17 个、
PPI-Benchmark 7 个）。逐位姿分数（`results/scores/`、`results/*_scores.csv`，约 21 MB）
不随仓库发布，按第 5 步自行生成后即可用同样的命令复核：

| 数据集 | 靶标 | 打分器 | AtomBridge SR@1 | 最佳 SR@1 |
|---|---|---|---|---|
| FoldBench | 231 | 17 | 0.7273（第 4） | 0.8485（V9 + 碰撞惩罚） |
| PPI-Benchmark | 77 | 7 | 0.7922（第 3） | 0.9351（BioScore） |

复核命令：

```bash
# 单个
python scripts/evaluate.py --scores results/foldbench_scores.csv \
    --labels data/manifests/foldbench_labels.pkl

# 全部打分器
for f in results/scores/foldbench/*.csv; do
    echo -n "$(basename "$f" .csv): "
    python scripts/evaluate.py --scores "$f" --labels data/manifests/foldbench_labels.pkl | head -1
done
```

完整表格、每个打分器的来源、以及口径细节见 [`results/RESULTS.md`](results/RESULTS.md)。
汇总表是 `results/all_scorers_foldbench.csv` 与 `all_scorers_ppibench.csv`。

---

## 已知问题

- `--resume` 只恢复权重、tau 和 epoch，不恢复优化器状态。
- `native` 阶段的 tau 在优化器里但没有梯度路径；DDP 因此需要
  `find_unused_parameters=True`。提供的提交脚本均为单卡。
- 界面过紧的复合物无法生成无碰撞扰动，`perturbed` 阶段只覆盖约 69% 的可解析样本，
  这是沿用原实现的选择偏置。
- 索引文件里存的是 PDB **绝对路径**，迁移数据目录需要重建索引或改写前缀。
- 打分与训练都在 CPU 上可跑，但只适合冒烟；全量请上 GPU。
