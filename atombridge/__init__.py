"""AtomBridge：跨链等变图 + 混合密度头的蛋白复合物位姿打分。

包内模块：
  model       编码器、混合密度头、逐对 NLL 与 softmin 聚合
  geometry    残基间最小重原子距离
  structure   结构解析与残基类型编码
  poses       姿态缓存构建
  perturb     刚体扰动负例
  training    训练逻辑（native / perturbed 两个阶段）
  manifest    DIPS 索引构建
  equivariant 等变图注意力与张量积算子
"""
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
