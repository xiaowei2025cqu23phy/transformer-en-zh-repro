# 英中短句来源与署名

本实验使用 [ManyThings 的 cmn-eng.zip](https://www.manythings.org/anki/cmn-eng.zip)。[ManyThings](https://www.manythings.org/anki/) 从 [Tatoeba](https://tatoeba.org/) 的句库整理了这些配对。压缩包内的 [原说明](raw/_about.txt) 标注生成日期为 2026 年 2 月 13 日，并提示语料可能有误。

本机收到的 ZIP 创建于 2026 年 12 月 28 日 01:46:24，最后写入于 01:46:25（北京时间）。时间取自用户提供的原下载文件元数据，不能据此推断服务器发布时间。ZIP 中的两个文件与 `raw/` 下的原件逐字节一致。

| 文件 | SHA-256 |
|---|---|
| [cmn-eng.zip](raw/cmn-eng.zip) | `d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106` |
| [cmn.txt](raw/cmn.txt) | `d766002332a8f21099afd7427138d44f06bed7486a18f7f0f26f217092667d73` |
| [_about.txt](raw/_about.txt) | `262eaba34251ebb2e7c5d514c5a2b856fe6eec058cee957d22a6c6129947a228` |

## 使用与署名

每行第三列均标明 [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/)，并附英文与中文的 Tatoeba 句子编号和贡献者。原包说明另附 [CC BY 2.0 通用版链接](https://creativecommons.org/licenses/by/2.0/) 和 [Tatoeba 使用条款](https://tatoeba.org/eng/terms_of_use)。引用或分享这些语句时，保留 ManyThings、Tatoeba、相应贡献者、句子编号和许可链接，说明做过的更改。原句及其逐条署名保留在 `raw/cmn.txt`。拆分后的 `line` 是从 1 开始的原文件行号，`attribution` 是未经改写的第三列。

## 处理与分组

1. 逐行检查 UTF-8、三列、非空和署名，共 32,028 对。保留原英文和原中文。中文统一做 NFC，再用 opencc-python-reimplemented 0.1.7 的 t2s 转简体并移除空白，标点保留。共 14,659 行的中文有变化，包括空白变化。
2. 英文做 NFKC、小写和弯单引号归一，再用 `\w+|[^\w\s]` 切分，按一个空格拼回作为分组键。同一句的多种译法始终在同一组。
3. 事先指定的 `Where is your dog?` 原本落在训练桶，整组两行单独留作测试，防止课堂例句被模型背过。其余组用分组键 UTF-8 的 SHA-256 按大端整数对 10 取余。0 至 7 训练，8 开发，9 测试。各组按哈希升序排列，组内按原始行号排列。
4. 训练保留全部成对记录。评测对每个不同的英文只生成一份译文，去除组内转简后重复的参考译文，其余均作为参考。不按候选或参考的好坏筛句。

| 用途 | 句对 | 不同英文 | 有多种参考的英文 | 平均英文词数 | 平均中文字符数 |
|---|---:|---:|---:|---:|---:|
| 训练 | 25,562 | 24,105 | 1,182 | 6.44 | 9.71 |
| 开发 | 3,275 | 3,078 | 160 | 6.39 | 9.64 |
| 测试 | 3,191 | 3,010 | 143 | 6.45 | 9.79 |

三组分组键的两两交集都是 0。平均长度按句对计算，英文不计标点，中文含标点。未过滤、未截断。仅用训练集统计频率，出现至少两次才入表，英文 4,216 项、中文 2,362 项，均包含四个特殊符号。见 [核验记录](audit.json)、[处理规则](tokenizer.json) 与 [词表](vocab.json)。

指定例句的英文由 regisb 贡献（[#461908](https://tatoeba.org/en/sentences/show/461908)）。中文参考由 fucongcong（[#462030](https://tatoeba.org/en/sentences/show/462030)）和 suitchic（[#3627962](https://tatoeba.org/en/sentences/show/3627962)）贡献，对应原文件第 3778、3779 行。
