# Transformer 英译中短句翻译复现

从零手写一个小型 Transformer，在 ManyThings / Tatoeba 的英中短句上训练，完成四组实验：**翻译与位置编码、表 3 组件消融、经典 GRU/CNN 对照、注意力/句法结构对齐**。

GitHub：<https://github.com/xiaowei2025cqu23phy/transformer-en-zh-repro>

## 仓库内容

- [完整实验报告](v2/report.md) · [三种子复核](v2/paper_checks/results.md) · [句法探针报告](v2/syntax_probe/report.md)
- [33 份权重索引](v2/artifacts/checkpoints.csv)
- [关键代码导读 Notebook](notebooks/关键代码导读.ipynb)
- 训练数据、训练/评测源码、33 份权重、训练日志、逐句预测与核验记录全部在 `v2/`

> **研究汇报 PPT/PDF、逐页预览和演示稿构建材料含学校模板与版式信息，已按用户要求从公开仓库和 Git 历史中移除，只在本地保留，不随 GitHub 分发。** 本仓库只包含训练、数据、日志、权重和实验报告。

## 结果速览

测试集固定为 3,010 个英文组；主指标为字符级语料 BLEU（SacreBLEU 2.5.1，字符间加空格，`tokenize=none`）。

| 实验 | 结果 |
|---|---|
| 翻译与位置编码 | 完整 Transformer **39.93**；去掉两端位置编码 **37.74**，低 2.19。分差约 2.08 来自长度系数、0.11 来自字串重合 |
| 表 3 组件消融（前 18 轮，种子 2026/42/7 的开发集） | 取消点积缩放 **−12.58**，等宽单头 **−0.84**，查询键减半 **−0.52**，前馈层减半 **−0.65**，关闭 dropout **−1.99**，关闭标签平滑 **−0.36**，可学习位置 **+0.29**；去掉两端位置编码 **−2.13** |
| 经典架构（同一测试集） | GRU **41.30**，门控 CNN **41.41**，完整 Transformer **39.93**。CNN 减 GRU 仅 +0.11，95% 配对区间 [−0.67, +0.86] 跨零 |
| 句法/结构对齐（8 组定向探针） | 例如“不”→ not 60.87%（4/4 头先选 not），“哪”→ where 97.70%（4/4 头）；`before` 权重最高仍可能把时间关系译成“吃前面” |

**边界**：这是 ManyThings/Tatoeba 小规模短句实验，不是 WMT14 或论文 65M 参数、8×P100 的大规模复现。正式测试每组只评一次、单种子；三种子只用于开发集波动检查。句法探针是描述性证据，不是句法准确率。规范化英文无跨集重复，但词表外项统一映射 `<unk>` 后，15 个测试组与训练集输入编码相同。

## 目录

```text
.
├─ README.md / LICENSE / requirements.txt / .gitignore
├─ notebooks/关键代码导读.ipynb       # 只读、CPU 可跑的关键代码讲解
└─ v2/
   ├─ data/                            # 原始语料、拆分、词表、tokenizer、许可与审计
   ├─ network.py corpus.py scoring.py  # 手写 Transformer、数据分组、字符级 BLEU
   ├─ nmt_experiment.py final_eval.py  # 训练/选模/锁定/测试
   ├─ classics/                        # GRU、CNN 与共同训练/评测源码、权重、日志
   ├─ appendix/                        # 三项首轮开发集消融（源码与最佳权重）
   ├─ paper_checks/                    # 11 种设置 × 3 种子复核，含 26 份新增权重
   ├─ runs/                            # 主实验两组权重、配置、日志、逐句预测
   ├─ syntax_probe/                    # 真实权重注意力探针：脚本、权重 JSON、图、报告
   ├─ artifacts/                       # 实验指标、图、权重清单与审计 JSON
   ├─ checks/                          # 数据、训练、锁定、测试记录
   ├─ report.md / README.md
   ├─ deliverables/译例署名.md          # 译例的 Tatoeba 署名与许可
   └─ training_source_snapshot/        # 从训练远端取回的源码字节快照
```

主训练源码读 [`v2/network.py`](v2/network.py)、[`v2/nmt_experiment.py`](v2/nmt_experiment.py)、[`v2/final_eval.py`](v2/final_eval.py)；经典对照读 [`v2/classics/gru.py`](v2/classics/gru.py)、[`v2/classics/cnn.py`](v2/classics/cnn.py)；句法探针读 [`v2/syntax_probe/run_probe.py`](v2/syntax_probe/run_probe.py)。

## 数据

全部在 [`v2/data/`](v2/data/SOURCE.md)，来源 <https://www.manythings.org/anki/cmn-eng.zip>。

- 原始 **32,028 对**英中短句，30,193 个不同英文组；逐行 CC-BY 2.0 (France)，署名 Tatoeba。中文由 OpenCC `t2s` 转简并去掉空白，保留标点与原始署名。
- 按规范化英文的 SHA-256 对 10 取余分组，同一英文的不同译文始终在同一集合；指定例句 `Where is your dog?` 整组留作测试。
- `train/val/test.jsonl`：英文组 **24,105 / 3,078 / 3,010**，句对 **25,562 / 3,275 / 3,191**；测试有 3,175 条去重参考。
- 词表只在训练集统计（频次 ≥2）：英文 4,216 项、中文 2,362 项（中文逐字，含标点）；四个特殊符号 `<pad>/<bos>/<eos>/<unk>`。

## 模型与训练

- 手写 Post-LN Transformer：2 层编码器 + 2 层解码器，d_model=256，4 头 ×64 维，FFN=1,024，dropout 0.1，固定正弦位置编码，目标嵌入与输出投影共享；**5,370,368** 参数。
- 单张 Ascend 910B3、FP32、batch≤128，每轮 200 步，30 轮 6,000 步；Adam β=(0.9, 0.98)、ε=1e-9、峰值学习率 0.0012、预热 600 步、梯度裁剪 1.0、标签平滑 0.1。
- 每轮在全量开发集评测，按未舍入字符级 BLEU 选最佳轮；锁定权重/配置/词表/脚本哈希后才部署测试数据，每组正式测试推理一次。测试束宽 4、长度惩罚 0.8、最多 48 步。
- GRU 为 2 层双向 + 2 层带注意力的单向循环解码（5,169,152 参数）；CNN 为 4 层门控一维卷积编码 + 4 层因果卷积解码、逐层交叉注意力（5,364,224 参数）。二者与 Transformer 共用数据、词表、训练步数、按 dev 选模、束搜索和 BLEU。训练源码在 `v2/classics/`。
- 11 种设置的复核只在开发集进行：种子 2026/42/7，各取前 18 轮最高分，同种子配对；26 组新训练，7 条已有曲线复用，共 33 条。源码在 `v2/paper_checks/`。
- 句法探针使用锁定的完整 Transformer 权重，在 CPU 上沿实际束搜索路径取每步、每头交叉注意力，8 组定向观察；只作描述性证据，不估计总体句法准确率。

从头在 NPU 上运行的方法见 [`v2/README.md`](v2/README.md)。本地 CPU 只用于轻量校验和单句推理，不用于训练。远程环境记录在 [`v2/runs/完整/env.json`](v2/runs/完整/env.json)。

## 环境与只读核验

```powershell
git clone https://github.com/xiaowei2025cqu23phy/transformer-en-zh-repro.git
cd transformer-en-zh-repro
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd v2
python audit_results.py --check
python audit_classics.py --check
python audit_paper.py --check
```

`requirements.txt` 覆盖本地复算、Notebook 和单句推理。训练原环境是 Python 3.11.4 + PyTorch 2.7.1 + torch_npu 2.7.1.post4 + CANN 9.0.0，910B3 上另有离线 wheel；torch_npu 按华为安装方式装。`translate.py --lookup` 只读已存预测，不启动模型。Notebook 可用 VS Code/Jupyter 打开 `notebooks/关键代码导读.ipynb`。

## 权重

33 份最佳权重（2 主实验 + 2 经典模型 + 3 首轮消融 + 26 追加复核/消融）共 **690,274,384 字节**，以普通 Git 文件提交在 `v2/**/best.pt`（每份约 20–21 MB，低于 GitHub 单文件 100 MB 限制）。直接 `git clone` 即可取得权重，不依赖 Git LFS。

四份正式权重（路径相对 `v2/`）：

- `runs/完整/best.pt`（5,370,368 参数，第 26 轮，dev BLEU 39.00）
- `runs/去位置编码/best.pt`（同参数，第 30 轮，dev 36.99）
- `classics/runs/GRU/best.pt`（5,169,152 参数，第 27 轮，dev 40.55）
- `classics/runs/CNN/best.pt`（5,364,224 参数，第 29 轮，dev 40.83）

33 份的完整路径、字节数与 SHA-256 见 [`v2/artifacts/checkpoints.csv`](v2/artifacts/checkpoints.csv)。仓库不包含本地重复 ZIP 和演示材料。

## 许可

- Tatoeba / ManyThings 数据：**CC-BY 2.0 (France)**，保留 Tatoeba 署名；见 [`v2/data/SOURCE.md`](v2/data/SOURCE.md)。
- 本项目自写代码、报告和图表：项目自定义 [LICENSE](LICENSE)：保留署名，另禁止 Anthropic 及其关联主体使用。**不是 CC-BY 或 OSI 认可的标准开源许可证**。原论文、学校模板、校徽和第三方图片不属于该项目自定义许可。
- 向别人分发时请一并提供 `LICENSE` 与 Tatoeba 数据署名。
