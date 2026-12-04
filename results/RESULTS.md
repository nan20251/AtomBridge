# 结果

本目录是**在这两个基准上测过的全部打分器**的逐位姿分数与指标，随项目附带，
可以直接用 `scripts/evaluate.py` 复核，不需要重新推理。

## 口径

- **FoldBench**：231 个靶标 × 每靶标前 200 个 ZDOCK decoy = 46,200 个位姿
  （数据在 `data/foldbench/`，清单 `data/manifests/foldbench.pkl`）。
- **PPI-Benchmark**：79 个靶标 × 100 个 decoy；2 个靶标（`1jiw`、`1lw6`）主链无法解析，
  统一排除，报 77 个靶标 = 7,700 个位姿。
- 分母固定为标签里的全部靶标；某靶标缺失、行数不符或**含任一 NaN** → 该靶标记 0，不剔除。
- SR@N：每靶标按分数降序取前 N，任一 DockQ ≥ 0.23 记 1；同分用固定种子随机打破。
- Top-1 DockQ：排第一位的 DockQ 均值。

## FoldBench（231 靶标，全部 17 个打分器）

| 排名 | 打分器 | Top-1 DockQ | SR@1 | SR@5 | SR@10 |
|---|---|---|---|---|---|
| 1 | V9 + 碰撞惩罚（折外融合） | **0.8098** | **0.8485** | 0.9091 | 0.9351 |
| 2 | ZDOCK 原始分 | 0.7861 | 0.8139 | 0.8788 | 0.9221 |
| 3 | BioScore（官方权重） | 0.7564 | 0.7965 | 0.8961 | 0.9307 |
| **4** | **AtomBridge τ-pool** | 0.6687 | **0.7273** | 0.8485 | 0.8788 |
| 5 | AtomBridge e_cap | 0.6665 | 0.7100 | 0.8355 | 0.8701 |
| 6 | AtomBridge 只用天然结构 | 0.6550 | 0.7100 | 0.8442 | 0.8788 |
| 7 | atom 头 × 原子距离 | 0.6555 | 0.7013 | 0.8268 | 0.8658 |
| 8 | atom × 原子（log_sump） | 0.6311 | 0.6753 | 0.8225 | 0.8658 |
| 9 | 接触对数（n_edge，零参数） | 0.6296 | 0.6753 | 0.8268 | 0.8571 |
| 10 | V9 头 × 原子距离 | 0.6048 | 0.6580 | 0.8225 | 0.8571 |
| 11 | V9 × Cβ（e_cap） | 0.5954 | 0.6537 | 0.8182 | 0.8658 |
| 12 | atom 头 × Cβ | 0.5946 | 0.6537 | 0.8225 | 0.8745 |
| 13 | V9 + PPI 微调 | 0.5920 | 0.6494 | 0.8225 | 0.8745 |
| 14 | 统计势（DFIRE 形式） | 0.3094 | 0.3247 | 0.5152 | 0.6104 |
| 15 | 静电势 Φ_i·Φ_j | 0.1228 | 0.1429 | 0.2814 | 0.4069 |
| 16 | 库仑（屏蔽库仑能） | 0.1127 | 0.1082 | 0.1688 | 0.2165 |
| 17 | V9 × Cβ（e_iface） | 0.0456 | 0.0346 | 0.1126 | 0.2121 |

**解读时注意三点**：

1. 这个池子是 ZDOCK 自己排序后的前 200 个 decoy，天然偏袒 ZDOCK，
   所以 ZDOCK 的 0.8139 不是可超越的绝对标尺。
2. 名义第一的 `V9 + 碰撞惩罚` 是**两个信号融合**的结果，权重折外选定；
   碰撞项单独使用只有 SR@1 0.255。
3. `e_iface`（只对近距离残基对取均值）会系统性挑出挤成一团的不良构象，不可用。

## PPI-Benchmark（77 靶标，全部 7 个打分器）

这个池子里每靶标 75–78 个 decoy 都是合理构象，比的是细粒度排序：

| 排名 | 打分器 | SR@1 | SR@3 | SR@5 | Top-1 DockQ |
|---|---|---|---|---|---|
| 1 | BioScore | **0.9351** | 0.9740 | 1.0000 | **0.8579** |
| 2 | 碰撞（−overlap，零参数） | 0.8052 | 0.9740 | 1.0000 | 0.6658 |
| 3 | **AtomBridge τ-pool** | 0.7922 | 0.8831 | 0.8831 | 0.6544 |
| 4 | v10（形状特征） | 0.7662 | 0.8831 | 0.8961 | 0.5564 |
| 5 | V9 | 0.7532 | 0.8701 | 0.8831 | 0.5692 |
| 6 | AtomBridge 只用天然结构 | 0.7273 | 0.8571 | 0.8701 | 0.5418 |
| 7 | 统计势（DFIRE 形式） | 0.4805 | 0.6104 | 0.6883 | 0.2714 |

注意：这里的 DockQ 覆盖 0–1，SR@1 不能与 FoldBench 的数字直接比；
分母是 77 靶标（排除了 2 个主链异常的靶标），与别处按 69 个共同靶标报的数不可混用。

## 文件

`✅` 随仓库发布，`❌` 不随仓库发布（合计约 21 MB，按 README 第 5 步重新打分生成，
或用任意打分器自己的实现生成；生成后可复算本目录的全部指标）。

```
results/
├── ✅ RESULTS.md
├── ✅ all_scorers_foldbench.csv        17 个打分器的指标汇总
├── ✅ all_scorers_ppibench.csv         7 个打分器的指标汇总
├── ❌ scores/foldbench/<slug>.csv      每个打分器的逐位姿分数（46,200 行）
├── ❌ scores/ppibench/<slug>.csv       每个打分器的逐位姿分数（7,700 行）
├── ❌ foldbench_scores.csv             AtomBridge 主结果（= scores/foldbench/v11.csv 带完整列）
├── ❌ foldbench_scores_native_only.csv 只用天然结构训练的对照
├── ✅ foldbench_per_target.csv         逐靶标 SR@N 与 Top-1 DockQ
├── ❌ ppibench_scores.csv              PPI-Benchmark 逐位姿分数
├── ✅ ppibench_per_target.csv          逐靶标结果
├── ✅ ppibench_labels.pkl              PPI-Benchmark 标签（已排除 2 个异常靶标）
└── ✅ comparison_foldbench.csv         早期的横向对比表（保留作存档）
```

`all_scorers_*.csv` 的列：`rank, scorer, slug, file, 靶标数, SR@1, SR@5, SR@10, SR@50, SR@100, Top-1 DockQ`。
`scorer` 是显示名，`slug` 对应 `scores/` 下的文件名。

逐位姿分数的列：`target, score`（越大越好），行顺序与标签文件一一对应；
`foldbench_scores.csv` 等主结果文件额外带 `energy / energy_avg / near_pairs / score_avg` 诊断列。

## 复核

```bash
# 单个打分器
python scripts/evaluate.py --scores results/foldbench_scores.csv \
    --labels data/manifests/foldbench_labels.pkl

# 全部 FoldBench 打分器
for f in results/scores/foldbench/*.csv; do
    echo -n "$(basename "$f" .csv): "
    python scripts/evaluate.py --scores "$f" --labels data/manifests/foldbench_labels.pkl | head -1
done
```

## 来源

除 AtomBridge 自己的三行外，其余打分器的分数来自各自原来的实现；AtomBridge 的分数由
权重 `v11_stageB`（tau = 0.844）推理得到。此处只做了列名与路径转换，数值未改动，
并用统一的 `scripts/evaluate.py` 重算过一遍，与各自原始报告一致。

AtomBridge 的网络在重构后与原实现**逐位等价**（同权重下前向输出 maxdiff = 0.0）。
要在本项目内从头复现 AtomBridge 的数字，按 README 第 4 步训练到 perturbed 阶段，
再跑第 5 步打分即可。
