# 一句英文，怎样译成中文？

> **英文**　Where is your dog?  
> **完整模型**　你的狗在哪？  
> **人工参考**　你的狗在哪儿？　或　你的狗在哪里？

少了一个“儿”或“里”，意思仍然清楚。换一句就未必了。模型把 *Wooden furniture is heavy.* 译成了“木质房子很重。”，把家具说成了房子。

在 **3,010 句**未参与训练和选模的英文上，完整模型得到 **39.93 BLEU**，去掉位置编码后是 **37.74**，相差 **2.19 分**。两组都能译对一些短句。去掉位置编码后，模型写得更短，因长度不足丢了更多分。

[九句译文对照图](artifacts/translations.png) · [运行与核验命令](REPRODUCE.md)

## 一、模型看到了哪些英文？

数据来自 [ManyThings 整理的 Tatoeba 英中短句](https://www.manythings.org/anki/cmn-eng.zip)。对照原包逐行核验后，保留全部 **32,028 对**，对应 **30,193 句**不同的英文。没有删除或截断句子。

| 用途 | 句对 | 不同英文 | 有多种简体参考的英文 | 平均英文词数 | 平均中文字符数 |
| --- | --- | --- | --- | --- | --- |
| [训练](data/train.jsonl) | 25,562 | 24,105 | 1,182 | 6.44 | 9.71 |
| [开发](data/val.jsonl) | 3,275 | 3,078 | 160 | 6.39 | 9.64 |
| [测试](data/test.jsonl) | 3,191 | 3,010 | 143 | 6.45 | 9.79 |

长度按句对平均，英文不计标点，中文含标点。同一英文可以有几种译法。训练保留全部句对。每次评测时，同一英文只生成一条译文，与组内所有简体参考对照，重复的参考只算一次。测试计分共用 3,175 条参考。

- **分组**　英文做 NFKC 规范化、转小写、统一弯单引号，按 `\w+|[^\w\s]` 分出词和标点，用单个空格拼成分组键。将键的 UTF-8 字节做 SHA-256，按大端整数对 10 取余。0 到 7 训练，8 开发，9 测试。
- **指定例句**　开场问句原本落入训练桶 1。训练前将两条记录整组留给测试，避免模型背过它。各集合按哈希升序排列，组内按原始行号排序。[独立核查](artifacts/corpus_check.json)确认任意两组的英文交集均为零。
- **词表**　中文先做 NFC，用 OpenCC 0.1.7 的 t2s 转为简体，移除空白，按字符生成，保留标点。原中文和署名另存。只统计训练集，频次至少 2，英文 4,216 项、中文 2,362 项，均含 `<pad>`、`<bos>`、`<eos>`、`<unk>`。[分词规则](data/tokenizer.json) · [词表](data/vocab.json)

## 二、模型怎样写出“你的狗在哪？”

编码器先把 `where is your dog ?` 连起来读。解码器写出“你”，再结合英文和已经写好的中文预测“的”，如此继续，直到写完问号并停下。训练时遮住未来的中文字，也忽略补齐长度的空位。

[手写模型](network.py)从随机权重开始，用独立的英文词表和中文字符表。编码器和解码器各 2 层，宽度 256，注意力 4 头，每头 64 维。前馈层宽 1024，用 ReLU，残差相加后归一化（Post-LN），dropout 为 0.1。中文嵌入和输出投影共用权重。注意力、交叉注意力、因果遮罩和逐步解码均自行实现。

两个模型各有 **5,370,368 个可训练参数**。词嵌入 1,683,968，编码器 1,579,520，解码器 2,106,880。[本地权重检查](artifacts/weight_checks.json)与远端计数一致。

**只改一处。** 完整模型给英文词和中文字都加上固定的正弦位置编码。对照组同时关掉两端的位置编码。同样的英文词换个顺序，后者就难以区分，中文端仍能看到已经写出的前缀。两组随机种子均为 2026，初始参数哈希相同，30 轮批次顺序逐轮一致。

## 三、用开发集选哪一轮？

在远端单张 Ascend 910B3 上用 FP32 训练，关闭 AMP 与 HF32。[先短测 30 步](checks/bench.json)，舍去前 5 步后每步平均 76.2 毫秒。正式训练从头初始化，每轮 200 步，每批最多 128 对，保留最后一批。每轮都翻译开发集的 3,078 句英文。以未舍入的开发集 BLEU 选最高分，同分选较早一轮。

![两种模型在开发集上的逐轮 BLEU](artifacts/dev_curve.png)

完整模型训练前的开发集 BLEU 为 0.000511，到第 26 轮达到 39.00。对照组的最高分出现在最后一轮。两组都执行了预设的 30 轮上限。

**测试只做一次。** 训练包[不含测试文件](artifacts/upload_manifest.json)。北京时间 2026 年 12 月 28 日 02:56:37，先核对开发集分数、配置、词表、脚本和权重并写入 [locked.json](locked.json)，之后才上传测试句。02:57:25 [开始测试](checks/test_started.json)，02:57:33 [结束](checks/test_done.json)。每个模型只翻译这批测试句一次。其后只对保存的字符串复算分数。

## 四、哪些译对了，哪些译错了？

| 模型 | 测试 BLEU | 最佳开发 BLEU | 最佳轮 / 总轮数 | 纯训练秒数 |
| --- | --- | --- | --- | --- |
| 完整模型 | [**39.93**](runs/完整/test_metrics.json) | 39.00 | 26 / 30 | 535.79 |
| 去掉位置编码 | [**37.74**](runs/去位置编码/test_metrics.json) | 36.99 | 30 / 30 | 530.96 |

这里用 **字符级语料 BLEU**。它比较译文与参考中连续 1 至 4 个字符的重合，译文整体过短还会扣分。分数越高通常表示写法越接近参考。39.93 分不能解释成 39.93% 的句子译对了。

下表第一行是事先指定的开场问句。其余八句从哈希排序后的测试集第 1 句开始，编号每次加 125。[锁定时已记录编号](locked.json)，表中模型输出逐字保留。末列是对这几句话的简评。

| 编号 | 英文输入 | 参考中文 | 完整模型 | 去掉位置编码 | 读译文 |
| --- | --- | --- | --- | --- | --- |
| 409 | Where is your dog? | 你的狗在哪儿？ / 你的狗在哪里？ | 你的狗在哪？ | 你的狗在哪里？ | 意思对，省了“儿”或“里”。 |
| 1 | I don't remember much about that woman. | 我对那位女士印象不深。 | 我不记得那个女人。 | 我不记得那个女人。 | 把“印象不深”说成了“不记得”。 |
| 126 | Did you eat at home before you came here? | 你来之前在家里吃饭了吗？ | 你在这里吃前面吗？ | 你在这里吃饭前面吗？ | 漏了“在家”，也没译出先后关系。 |
| 251 | I am here on business. | 我在这里出差。 | 我在这里出差。 | 我在这里出差。 | 两组都译对了“出差”。 |
| 376 | Do you know how to use this camera? | 你会用这台相机吗？ | 你知道如何使用这台相机吗？ | 你知道如何使用这台相机吗？ | 意思对，措辞不同。 |
| 501 | Wooden furniture is heavy. | 木质家具沉甸甸的。 | 木质房子很重。 | 木头很重。 | 一组错译“家具”，另一组漏掉它。 |
| 626 | Please come. | 请来吧。 / 欢迎光临。 | 请来。 | 请来。 | 意思对，语气稍硬。 |
| 751 | We're worried. | 我们很担心。 | 我们担心。 | 我们担心。 | 意思基本对，中文略生硬。 |
| 876 | How much does this fountain pen cost? | 这支钢笔多少钱？ | 这支钢笔多少钱？ | 这支钢笔要多少钱？ | 两种问价方式都自然。 |

[完整模型全部译文](runs/完整/test_predictions.jsonl) · [去掉位置编码全部译文](runs/去位置编码/test_predictions.jsonl) · [示例原句与逐条署名](deliverables/译例署名.md)

## 五、少掉的 2.19 分从哪里来？

![只关闭两端位置编码后的测试 BLEU](artifacts/bleu_comparison.png)

对照组平均每句少写 0.42 个字符。两组的字串重合分接近，乘上长度系数后才拉开差距。开场问句恰好是对照组与参考逐字相同，单看这一句会错过整体差异。

| 模型 | 译文总字符 | 平均每句 | 字串重合分 | 长度系数 | BLEU |
| --- | --- | --- | --- | --- | --- |
| 完整模型 | 26,864 | 8.92 | 44.31 | 0.9012 | 39.93 |
| 去掉位置编码 | 25,613 | 8.51 | 44.19 | 0.8541 | 37.74 |

字串重合分是四阶匹配精度的几何平均乘以 100。按两组平均系数拆分乘积差，长度系数一项约占 2.08 分，字串重合一项约占 0.11 分。这是[计分公式的拆分](artifacts/score_factors.json)。它不能说明每处错误都由词序造成，也不能证明较短的译文必然漏译。

### 写“狗”时，模型更关注哪个英文词？

![真实生成过程中的英文词与中文字交叉注意力](artifacts/attention.png)

生成“狗”时，**dog 占 95.2%**。轮到“哪”时，**where 占 97.6%**。图中每行对应最终选中译文的一步，取解码器最后一层四个头的平均，保留英文首尾标记。[原始权重](artifacts/attention.json)能显示模型把注意力分给了哪里，单凭这张图无法证明它理解了句义。

## 六、这些结论能用到哪里？

只测了 Tatoeba 的英语到中文短句。训练语料规模有限，测试中有 452 句含英文词表外的输入项。第 501 句的 furniture 在训练中出现过 11 次，模型依然译错。罕见词、长句和长文需要另外验证。

主实验每组只用一个种子。对照组在第 30 轮仍刷新开发集最高分，更长预算下的差距未知。BLEU 只反映与现有参考的重合。本实验复现小型 Transformer 的翻译机制，不能与 WMT 的大规模成绩直接比较。

---

## 复核资料

### 训练与解码

- Adam，β₁ 为 0.9，β₂ 为 0.98，ε 为 10⁻⁹。第 t 步的学习率为 `0.0012 × min(t / 600, √(600 / t))`，预热 600 步。标签平滑 0.1，按全局梯度范数 1.0 裁剪。按长度分桶并洗牌。至少训练 18 轮，连续 6 轮未刷新最佳分数时停止，最多 30 轮。
- 每批解码 256 句，束宽 4，长度惩罚指数 0.8，最多 48 步。禁止生成填充、起始和未知标记。两组正式测试均无触及长度上限的句子。
- SacreBLEU 2.5.1，先用空格隔开字符，中文标点计入，参考条数可变，使用最接近候选长度的参考，等距取短。签名为 `nrefs:var|case:mixed|eff:no|tok:none|smooth:exp|version:2.5.1`。[计分脚本](scoring.py) · [双重复算](artifacts/bleu_check.json)

| 模型 | 最佳步 | 该步学习率 | 纯训练 | 逐轮验证 | 合计用时 | 测试推理 | 测试计分 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [完整模型](runs/完整/train.jsonl) | 5,200 | 0.000407620 | 535.79 | 90.57 | 629.53 | 3.60 | 0.27 |
| [去掉位置编码](runs/去位置编码/train.jsonl) | 6,000 | 0.000379473 | 530.96 | 112.18 | 646.46 | 2.83 | 0.28 |

用时单位均为秒。合计含正式训练、每轮开发集解码与计分、保存和日志开销，不含训练前基线和程序启动。测试推理含输入整理和解码。完整模型额外跟踪注意力，两者耗时不能直接当作推理速度对比。

### 已回传的最佳权重

| 本地文件 | 字节 | SHA-256 |
| --- | --- | --- |
| [runs/完整/best.pt](runs/完整/best.pt) | 21,508,705 | `038dd58222466d0a0fd153f87417b331d05f564a5781c02722c3effeec335f2e` |
| [runs/去位置编码/best.pt](runs/去位置编码/best.pt) | 21,508,705 | `b6326e91e0900bbbaba820ab6cb7aae6d664956232c080e991c0abe036adeae1` |

[本地与远端逐文件核验](artifacts/transfer.json) · [远端哈希清单](checks/remote.sha256) · [脚本快照](checks/remote_source/network.py) · [完整模型环境](runs/完整/env.json) · [对照环境](runs/去位置编码/env.json)

每个模型的 `runs/` 子目录都含 `config.json`、`tokenizer.json`、`vocab.json`、`train.log`、`train.jsonl`、`dev_history.json`、`timing.json` 及开发、测试的逐句输出和指标。训练明细见[完整日志](runs/完整/train.log)和[对照日志](runs/去位置编码/train.log)。远端使用 CANN 9.0.0、Python 3.11.4、PyTorch 2.7.1 和 torch_npu 2.7.1.post4。设备与数据类型在程序内强制核验。

### 语料来源与校验

ManyThings 原包生成于 2026 年 2 月 13 日，下载文件在本机的创建与写入时间为北京时间 2026 年 12 月 28 日 01:46:24 至 01:46:25。以用户提供的 ZIP 文件元数据为准。每条原始记录都注明 [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/)，附 Tatoeba 贡献者与句子编号。分享例句时请保留来源、作者、许可链接与改动说明。详见[原包说明](data/raw/_about.txt)、[原始署名](data/raw/cmn.txt)和[处理记录](data/SOURCE.md)。

| 文件 | SHA-256 |
| --- | --- |
| [data/raw/cmn-eng.zip](data/raw/cmn-eng.zip) | `d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106` |
| [data/raw/cmn.txt](data/raw/cmn.txt) | `d766002332a8f21099afd7427138d44f06bed7486a18f7f0f26f217092667d73` |
| [data/train.jsonl](data/train.jsonl) | `6b230269841558a273b3d82b01eda8f395ff2aa9cabaeebf5955159e683293b3` |
| [data/val.jsonl](data/val.jsonl) | `753b455e86ae02de88ab0a9992f951254a85319cc85b7e2e5d39a562e7b9ab09` |
| [data/test.jsonl](data/test.jsonl) | `74ec676457cfbe89a89c3ab5c50dd2a0835273669f6c15f08e5f5f2c3a994f81` |
| [data/vocab.json](data/vocab.json) | `d157b6693d1ba0c631f30122da7519435839b70cbed79a8ccfcb65e70247d78d` |
| [data/tokenizer.json](data/tokenizer.json) | `826f9cb51c63d0b97f13cf57d2c32917e77a9d8605a84cb27d543df40174da2b` |
| [locked.json](locked.json) | `f1ec4e37892df22a56dca6a0fac12927602c59761515b11ec479c34cb45e60cc` |

### 运行命令

在新副本配好 SSH 别名和远端环境，再按[复现说明](REPRODUCE.md)逐阶段执行。每个后台阶段必须结束后才进入下一步。

```powershell
python corpus.py
python prepare_transfer.py
python transfer.py upload
python transfer.py bench
python transfer.py status
# 短测结束后
python transfer.py train
python transfer.py status
# 两组训练均结束后
python transfer.py lock
python transfer.py backup
python transfer.py test
python transfer.py status
# 测试完成后
python transfer.py fetch
python audit_results.py
python validate_weights.py
python explain_results.py
python figures.py
```

本次在每组训练结束时先用 `early_backup.py` 回传。随后用 `merge_transfer.py` 合并测试增量，对照远端最终清单逐一验证 69 份文件。中途断开的完整归档也已续传，[整包 SHA-256 复核](artifacts/bundle_check.json)通过。只查本次结果可用 `python audit_results.py --check`。用 `python translate.py "Where is your dog?" --lookup` 可查开场例句，两者都不会重新生成测试译文。

## 附录 A　改一处，翻译得分变多少？

**取消点积缩放影响最大，平均少 12.58 分。** 去掉位置编码，三次都降分，平均少 2.13 分。保留位置信息，改用可学习的位置编码，三次都略高，平均多 0.29 分。

[预先登记](paper_checks/plan.md)的种子为 2026、42、7。每次在同一批 3,078 句开发集英文上取前 18 轮最高分，再算三次均值和样本标准差。分差先减去同种子下完整模型的分数，再求平均。表内数字在计算后才四舍五入。

| 设置 | 对应 | 开发集 BLEU 均值 ± 标准差 | 平均分差 |
| --- | --- | --- | --- |
| 完整 Transformer | 基准 | 37.18 ± 0.61 | — |
| 四头改为等宽单头 | 表 3(A) | 36.34 ± 0.51 | −0.84 |
| 查询和键的维度减半 | 表 3(B) | 36.66 ± 0.26 | −0.52 |
| 前馈层宽度减半 | 表 3(C) | 36.53 ± 0.66 | −0.65 |
| 关闭随机失活（dropout） | 表 3(D) | 35.19 ± 0.14 | −1.99 |
| 关闭标签平滑 | 表 3(D) | 36.82 ± 0.11 | −0.36 |
| 位置编码改为可学习 | 表 3(E) | 37.47 ± 0.52 | +0.29 |
| 取消点积缩放 | 自设 | 24.60 ± 1.24 | −12.58 |
| 去掉两端的位置编码 | 自设 | 35.05 ± 0.61 | −2.13 |
| GRU（循环网络） | 表 2 | 39.14 ± 0.25 | +1.96 |
| CNN（卷积网络） | 表 2 | 39.07 ± 0.33 | +1.89 |

四头改成等宽单头，三次都降分，平均少 0.84 分。查询和键减半、前馈层减半、关闭标签平滑，这三项有升有降。统一取第 18 轮时，取消点积缩放仍平均少 12.54 分，去掉位置编码平均少 2.11 分。

表号对应[原论文](https://arxiv.org/abs/1706.03762)第 8–9 页。表 3 每次改一项，两项自设对照另列。最后两行比较整套架构，正式测试见附录 B。

**这是三个随机种子的开发集探索，不用于重选主权重，不声称总体显著。** 本次新训练 26 组，复用 7 条曲线，未追加测试。

[三次分差与固定第 18 轮结果](paper_checks/results.md) · [分差图](artifacts/paper_checks/paired_dev.png) · [原始分数与权重路径](artifacts/paper_checks/aligned_scores.csv) · [复核步骤](REPRODUCE.md)

## 附录 B　和经典 RNN、CNN 的对照

**CNN 与 GRU 只差 0.11 分。** 三种模型用同一批英文、同一词表和同一字符级 BLEU。每组实际训练 30 轮，共 6,000 步。用时只算训练，不含开发集评测。

| 模型 | 参数量 | 最佳轮 | 开发 BLEU | 测试 BLEU | 纯训练秒数 |
|---|---:|---:|---:|---:|---:|
| [完整 Transformer](runs/完整/dev_history.json) | 5,370,368 | 26 | 39.00 | [39.93](runs/完整/test_metrics.json) | 535.79 |
| [带注意力的 GRU（RNN）](classics/runs/GRU/dev_history.json) | 5,169,152 | 27 | 40.55 | [41.30](classics/runs/GRU/test_metrics.json) | 849.95 |
| [门控卷积（CNN）](classics/runs/CNN/dev_history.json) | 5,364,224 | 29 | 40.83 | [41.41](classics/runs/CNN/test_metrics.json) | 384.11 |

[三条开发曲线](artifacts/classics/dev_curves.png) · [测试分数图](artifacts/classics/test_bleu.png) · [同一组九句译文](artifacts/classics/examples.md) · [原始精度数据表](artifacts/classics/architecture_comparison.csv)

[原论文](https://arxiv.org/abs/1706.03762)第 8 页表 2 将 GNMT + RL、ConvS2S 和 Transformer 放在一起比较。这里只借用架构比较思路，比较小型英中短句模型，不复现 WMT 成绩。架构、参数量和随机初始化都可能影响结果，不能把分差归因于某一个组件。

- **GRU** 逐词读入英文，双向编码和单向解码各两层，隐藏状态 256 维。每个中文字生成前，解码器用当前状态给源词分配权重。910B3 的融合算子不接受本实验的 FP32 权重，因此直接实现标准 GRU 门控，并核对输出和梯度。
- **CNN** 每端四层宽度为 3 的一维卷积。编码器看左右邻词，解码器只看当前位置和左侧两项。各层用门控和残差，解码器逐层关注英文。相较于 ConvS2S，这里用固定正弦位置、层归一化和简化输出层。两种模型的交叉注意力都用 `softmax(QKᵀ / 16 + mask) V`。

**选模和测试。** 新模型种子都为 42，原 Transformer 保留 2026。两个新模型每轮的样本顺序相同。三者沿用同一优化器、预热、束宽与评分规则。新模型按开发集最高分[共同锁定](classics/locked.json)，之后才在子目录放入同一测试文件，各推理一次。原 Transformer 直接引用主实验结果。

从已保存的 3,010 组译文中配对重抽样 2,000 次。CNN 减 GRU 的 BLEU 分差为 +0.11，95% 百分位区间为 [-0.67, +0.86]。区间跨过零，换一批句子可能会换名次。 三个种子的[前 18 轮开发集复核](paper_checks/results.md)中，两种架构都曾领先。 [抽样方案](artifacts/classics/sampling_plan.json) · [全部差值](artifacts/classics/paired_bootstrap.json)

| 最佳权重 | 字节数 | 当轮末学习率 | 测试推理秒数 | 本地与远端共同 SHA-256 |
|---|---:|---:|---:|---|
| [GRU](classics/runs/GRU/best.pt) | 20,688,317 | 0.00040000 | 2.40 | `0bfd77ea9528928b17a277d4b757db2d763c1114ecbf843e0838eacd4dedb8ec` |
| [CNN](classics/runs/CNN/best.pt) | 21,473,485 | 0.00038596 | 2.11 | `010b2156ffe2b979f94feae0a26ffcea7a0b02af81b0e56452cbfd9da4846090` |

[训练前登记](classics/classics_plan.md) · [GRU 日志](classics/runs/GRU/train.log) · [CNN 日志](classics/runs/CNN/train.log) · [测试日志](classics/checks/test.log) · [逐文件核验](artifacts/classics/transfer.json) · [两种计分实现](artifacts/classics/bleu_check.json) · [命令](REPRODUCE.md)

## 附录 C　句法与结构对齐的注意力探针

**对齐到 before，仍可能译错事件顺序。** 第 126 组生成“前”时，before 的平均权重最高，模型随后却写出“吃前面”。第 228 组的 before 只排第二，译文保留了先看后签的顺序。两句中的权重排序与时间关系是否译对并不同步。

### 观察方法

沿用 [Vaswani 等原文](https://arxiv.org/abs/1706.03762)图 3–5 逐例、逐头查看编码器自注意力的方法，另查解码器交叉注意力。使用[完整模型第 26 轮权重](runs/完整/best.pt)。已知正式译文后定向选定 8 个测试组，查看探针权重后未删例。人工参考只用于核对译义。

编码器与解码器均取第 2 层，即各自的末层。解码器按束宽 4 的最终候选回溯每步父路径，读取生成当字时的注意力。对每个英文位置的四个头取算术平均，按未舍入均值排序。标点、起止符和重复词的位置全部保留。“一致头数”统计单头首位与均值首位相同的头数。所有百分数均指分给某个位置的注意力权重。

### 时间关系的两种结果

| 测试组与英文原句 | 人工参考 | 完整模型实际输出 | 生成“前”时的四头均值 |
|---|---|---|---|
| 228 · You must look over the contract before you sign it. | 你在签字前必须仔细看合同。 | 你必须在签约前看。 | over 25.56% 居首，before 22.54% 第二。仅 1 个头首选 before。 |
| 126 · Did you eat at home before you came here? | 你来之前在家里吃饭了吗？ | 你在这里吃前面吗？ | before 36.49% 居首，2 个头首选 before。 |

第 228 组漏译“仔细”和“合同”。第 126 组在下一步生成“面”时，四个头均首选 eat，均值 41.93%，before 降至 3.13%。两例都需要结合完整输出判断，不能从局部权重推断事件关系或因果机制。

![两句含 before 的时间关系对照](syntax_probe/attention_before.png)

### 词间联系与跨语言对应

第 70 组输入 *How far away are we?*。以 how 为查询，编码器四个头中有三个首选 far，另一个首选 we，far 的平均权重为 44.85%。生成“多”和“远”时，解码器首位分别为 how（45.53%，2/4）和 far（60.37%，4/4）。模型写出“我们走了多远？”，比原句多出“走了”。两种注意力对应不同的查询，不能把它们连接成一条因果路径。

![how 的编码器自注意力和生成“多远”的交叉注意力](syntax_probe/encoder_how.png)

| 测试组 | 完整模型输出 | 目标字及步号 | 首位英文词 | 四头均值 | 一致头数 |
|---|---|---|---|---:|---:|
| 138 · 地点疑问 | 电梯在哪里？ | 哪，第 4 步 | where | 97.70% | 4/4 |
| 27 · 否定 | 我一点也不累。 | 不，第 5 步 | not | 60.87% | 4/4 |
| 123 · 条件 | 如果饿了，你为什么不吃？ | 如，第 1 步 | if | 87.82% | 4/4 |

![疑问、否定、条件及相邻生成字的交叉注意力](syntax_probe/attention_panels.png)

相邻字的权重也会变化。生成“里”和“果”时，各只有两个头保留上一字的首选位置。第 2753 组中，because 在生成“因”时占 84.13%，生成“为”时占 11.40%，排第六。第 409 组复核得到“狗”对 dog 95.20%、“哪”对 where 97.59%。

**观察边界。** 8 组均为定向选例，没有独立句法树或作用域标注。局部对应不能证明完整句义已被保留，不能认定某个头专门承担一种语法功能，也不能估计全测试集的句法表现。这里没有增加正式测试、改变分数或重新选择权重。

**复核材料。** [8 组完整译文与方法](syntax_probe/report.md) · [74 步路径与逐头权重](syntax_probe/summary.json) · [13 个重点生成步骤](syntax_probe/focus.csv) · [原始交叉注意力](runs/完整/cross_attention.npz) · [Tatoeba 署名](deliverables/译例署名.md)
