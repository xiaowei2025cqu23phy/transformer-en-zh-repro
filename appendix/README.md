# 只在开发集上做的三个补充实验

[计划](plan.json)记录了测试前确定的三种改变和输入脚本哈希。这里只比较同一训练预算内的开发集最高分。基准取完整模型已有记录的前 18 轮。其余三组独立从零训练 18 轮，保持同一语料、批次顺序、模型宽度、优化器、解码和评价方法。没有测试命令。

| 名称 | 唯一改动 |
|---|---|
| 等宽单头 | 总宽 256 不变，4 个 64 维的头改为 1 个 256 维的头，按实际维度缩放 |
| 不缩放点积 | 4 个头不变，点积直接送入 softmax，省去除以 8 |
| 可学习位置 | 仍由正弦表初始化，两端共享，将 128 × 256 的固定表改为可更新参数 |

## 独立重做

在[主实验复现说明](../REPRODUCE.md)的新副本中，先完成语料准备和远端依赖安装。下列命令在本地副本顶层执行。`prepare_appendix.py` 应在锁定主实验前运行，复制训练和开发数据，生成独立的网络与训练脚本。它不改变主实验的源代码和选择规则。

```powershell
python prepare_appendix.py
ssh $env:NMT_HOST 'mkdir -p ~/transformer_repro/appendix'
scp .build/dev_only_input.tar.gz "${env:NMT_HOST}:transformer_repro/appendix/"
ssh $env:NMT_HOST 'cd ~/transformer_repro/appendix && tar xzf dev_only_input.tar.gz && sha256sum -c input.sha256'
```

主实验结束后再运行以下命令，避免与主实验共用计算时间。控制台输出最后一行是压缩包的 SHA-256。核验脚本既比较归档和各文件哈希，也核对开发集预测与计分。

```powershell
ssh $env:NMT_HOST 'cd ~/transformer_repro/appendix && bash dev_only.sh'
$line = ssh $env:NMT_HOST 'cd ~/transformer_repro/appendix && sha256sum dev_only.tar.gz'
$hash = ($line -split ' ')[0]
scp "${env:NMT_HOST}:transformer_repro/appendix/dev_only.tar.gz" .build/dev_only.tar.gz
python verify_appendix.py --archive-sha256 $hash
python validate_weights.py --appendix
```

已回传的版本可以直接用 `python verify_appendix.py` 复核。各模型的 `runs/名称/` 子目录保留最佳权重、词表、配置、逐步训练日志及开发集预测。
