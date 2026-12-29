# 训练、数据与核验说明

本目录是最终 v5 实验的可复现内容。**研究汇报 PPT/PDF、逐页预览和演示稿构建源代码含学校模板信息，只保留在本地，不在此仓库。** 四组实验的完整结果和分析见 [`report.md`](report.md)。

## 文件入口

| 路径 | 内容 |
|---|---|
| `data/` | ManyThings / Tatoeba 原始语料、train/val/test、词表、tokenizer、许可及审计 |
| `network.py` | 手写注意力、编码器、解码器、损失、束搜索 |
| `corpus.py`、`scoring.py` | 分组、分词、词表、字符级 BLEU |
| `nmt_experiment.py` | 主实验训练、开发集选模、保存最佳权重 |
| `final_eval.py` | 权重锁定与一次性测试 |
| `runs/` | 主实验两组权重、配置、环境、训练日志、逐句预测、测试指标 |
| `classics/` | GRU/CNN 源码、训练/评测日志和权重（`runs/GRU`、`runs/CNN`） |
| `appendix/` | 首轮三项开发集消融（A 单头、B 查询键、E 可学习位置）及各最佳权重 |
| `paper_checks/` | 11 种设置 × 种子 2026/42/7 的 33 条开发集曲线、逐种子原分、权重 |
| `syntax_probe/` | 用完整模型真实权重得到的 8 组句法/注意力探针、原始 JSON 和图 |
| `artifacts/` | 汇总指标、核对 JSON、图片、权重索引 `checkpoints.csv` |
| `checks/` | 数据审计、短测、锁定与测试记录 |
| `report.md` | 完整实验报告（含句法探针附录） |
| `deliverables/译例署名.md` | 展示译例的 Tatoeba 贡献者署名与许可 |

## 数据

原始数据在 `data/raw/`（`cmn-eng.zip`、`cmn.txt`、`_about.txt`），来源与许可见 `data/SOURCE.md`。`train.jsonl`、`val.jsonl`、`test.jsonl` 按规范化英文的 SHA-256 对 10 取余后分组；**同一英文的所有中文参考都在同一集合**。`Where is your dog?` 在划分前整组留给测试。所有 32,028 条记录、逐句 Tatoeba 署名均保留；过滤与截断均为 0。

只有在要从 raw 重新生成时运行 `python corpus.py`。它会重写 `data/audit.json`（记录校验时间），划分文件、词表与分词规则可逐字节对比。正常核验不要重跑它。

## 环境

Read-only 本地核验与 Notebook：

```powershell
# 在仓库根目录
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python audit_results.py --check
python audit_classics.py --check
python audit_paper.py --check
Get-FileHash -Algorithm SHA256 -LiteralPath 'runs/完整/best.pt','runs/去位置编码/best.pt'
```

这些脚本只读保存的预测、参考、日志和权重，不训练/解码。句法探针的离线复现（CPU，需要已提取的权重；只跑 8 组，不跑全测试集）：

```powershell
python -B syntax_probe/run_probe.py
python -B syntax_probe/plot_panels.py
```

`translate.py` 与 `compare_translations.py` 可在保存的预测里查原文：

```powershell
python translate.py "Where is your dog?" --lookup
python compare_translations.py --id 501
```

## 原始训练环境

主训练不是本地 CPU 任务。原环境见 `runs/完整/env.json`：

- 单张 **Ascend 910B3**，FP32，AMP 与 HF32 关闭；Python 3.11.4，PyTorch 2.7.1+cpu，torch_npu 2.7.1.post4，CANN 9.0.0。
- 从零训练：2 层编码器 + 2 层解码器，d_model 256，4 头，FFN 1,024，dropout 0.1，固定正弦位置编码，标签平滑 0.1，参数量 5,370,368。
- batch≤128、每轮 200 步，实际均训练 30 轮（6,000 步）；Adam β=(0.9, 0.98)、ε=1e-9、峰值学习率 0.0012、预热 600 步、梯度裁剪 1.0。
- 每轮在开发集 3,078 组上算 BLEU，按未舍入最高分选最佳轮；主实验和去位置编码分别在第 26、30 轮。**测试只在锁定后运行一次**，束宽 4、长度惩罚 0.8、最多 48 步。
- 原始训练命令可在各运行目录的 `command.txt`、`env.json` 及锁定文件 `locked.json` 查到。

在新的本地副本和空的远端 `~/transformer_repro` 上操作时，准备与上传命令为：

```powershell
python corpus.py
python prepare_transfer.py
ssh $env:NMT_HOST 'mkdir -p "$HOME/transformer_repro"'
python transfer.py upload
python transfer.py bench
python transfer.py status
python transfer.py train
python transfer.py lock
python transfer.py test
python transfer.py fetch
python audit_results.py
python validate_weights.py
```

脚本要求远端已有可用的 Python 与 torch_npu 环境；本仓库不包含远端离线 wheel，也不再连接任何外部机器。`--help` 可查看各脚本参数。

## 表 3 消融和三种子复核

- `appendix/` 是最初的开发集三项对照（种子 2026，18 轮）：等宽单头、不缩放点积、可学习位置。
- `paper_checks/` 把对照扩展到 11 种设置 × 种子 2026/42/7：新增查询键减半、前馈层减半、关闭 dropout、关闭标签平滑；按相同种子配对，取前 18 轮最佳开发 BLEU。26 组新增训练、7 条已有曲线复用，共 33 条。
- 完整逐种子原分、均值、样本标准差、最佳轮与固定第 18 轮见 [`paper_checks/results.md`](paper_checks/results.md) 和 `artifacts/paper_checks/`。这些数字**只用于开发集分析**，不重新选择正式权重、不代表新测试成绩。
- 关键口径：实验方法对应原文表 3(A–E)；**“去掉两端位置编码”和“取消点积缩放”是自设对照**，不是原文表项。前 18 轮最佳与第 18 轮固定分不同，不能混用。

## 经典架构对照

`classics/gru.py` 显式实现 2 层双向 GRU 编码和 2 层单向 GRU 解码（含注意力），`classics/cnn.py` 用 4 层门控一维卷积编码和 4 层因果卷积解码，解码端逐层交叉注意力；共同训练/评测在 `engine.py` / `evaluate.py`。共 30 轮、6,000 步、同词表/数据/束宽，按 dev 选模后同一 test 一次性评估。

正式测试：**Transformer 39.93、GRU 41.30、CNN 41.41**。CNN 比 GRU 高 0.11，95% 配对重抽样区间 [−0.67, +0.86] 跨零；每种模型只有一个正式测试种子。小规模短句上的这点优势**不能外推**成经典架构普遍强于 Transformer，也不能声称复现了原论文的 WMT 结果。

## 句法与结构对齐探针

`syntax_probe` 使用已锁定的完整模型第 26 轮权重，在 CPU 上以原推理设置取出实际束搜索路径的末层交叉注意力（4 头）以及一个编码器自注意力例子：

- 疑问 `#138`：生成“哪”时四头一致首选 **where 97.70%**；
- 否定 `#27`：生成“不”时四头一致首选 **not 60.87%**；
- 条件 `#123`：生成“如”时四头一致首选 **if 87.82%**；
- 编码器 `#70`：以 how 为查询，3/4 头首选 far；
- 反例 `#228`/`#126`：`before` 的权重可以高/低但整句先后关系仍可能漏译或错译。

这些是 8 组**定向选例**的描述性证据；没有句法树标注，不计算句法准确率，也不证明模型理解了句义。原始 `summary.json` 保留所有输入、路径、逐头权重；`report.md` 记录方法与限制。已存 8 组译文/生成编号与正式预测逐项一致。

## 复核与恢复

- 所有 33 份 `best.pt` 的总字节数为 **690,274,384**；逐份路径、字节和 SHA-256 在 `artifacts/checkpoints.csv`。普通 Git 保存权重，不依赖 LFS。
- 训练前/后锁定、测试开始/结束、预测与条件的数据哈希在 `locked.json`、`checks/`、`classics/locked.json`；各运行的 `train.log`、`train.jsonl`、`dev_history.json` 提供逐轮记录。
- 数据许可为 CC-BY 2.0 (France)，保留 Tatoeba 逐句署名；代码和报告的自定义许可见仓库根 `LICENSE`（保留署名，禁止 Anthropic 使用；非标准 CC-BY）。
