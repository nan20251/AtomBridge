# 依赖环境

验证环境：conda env `BioScore`（python 3.9，torch 1.13.1+cu117）。

| 包 | 版本 |
|---|---|
| torch | 1.13.1+cu117 |
| e3nn | 0.5.1 |
| torch_cluster | 1.6.1 |
| torch_scatter | 2.1.1+pt113cu117 |
| torch_geometric | 2.5.2 |
| MDAnalysis | 2.7.0 |
| scipy | 1.13.1 |
| numpy | 1.23.5 |
| pandas | 2.2.2 |
| joblib | 1.4.2 |
| dill | 仅在重建 DIPS 索引时需要 |

安装提示：

- ``torch_cluster`` / ``torch_scatter`` 是 CUDA 扩展，必须与 torch 版本严格匹配。
- 无外网直连时先配置代理（地址按自己的网络环境填，仓库不记录内网代理）：

  ```bash
  export HTTP_PROXY=http://<proxy-host>:<port>
  export HTTPS_PROXY=http://<proxy-host>:<port>
  export ALL_PROXY=http://<proxy-host>:<port>
  export NO_PROXY=localhost,127.0.0.1
  ```
