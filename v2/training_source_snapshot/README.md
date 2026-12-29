# 远端实际训练源码快照

这 24 个文件是用 `scp` 从远端 `~/transformer_repro/v2` 原样拉回本地的源码，不是根据说明重写的版本。快照包含：

- `main/`：主实验与主测试（`corpus.py`、`network.py`、`nmt_experiment.py`、`scoring.py`、`final_eval.py`、`remote.sh`）；
- `classics/`：GRU、CNN 及其共同训练/评测逻辑；
- `paper_checks/`：11 种设置 × 3 个种子的开发集复核逻辑。

校验：

- `SHA256SUMS.txt`：拉取时逐个文件核对过远端与本地 SHA-256，全部一致；
- `fetch_info.txt`：拉取来源和 UTC 时间；
- 拉取后逐个比较过“快照文件”与工作区实际使用文件（`v2/`、`v2/classics/`、`v2/paper_checks/`），哈希全部一致。

**平时阅读请从 [`../network.py`](../network.py)、[`../nmt_experiment.py`](../nmt_experiment.py) 和 [Notebook](../../notebooks/关键代码导读.ipynb) 开始。** 这个目录只是远端字节级存档，避免以后分不清训练当时到底跑了哪一版；日常改代码请改工作区里的源文件，不要再改快照。

本快照不含权重、数据、离线依赖包或运行日志。远端训练权重与结果的回传记录见 [`../artifacts/checkpoints.csv`](../artifacts/checkpoints.csv) 和 [`../report.md`](../report.md)。
