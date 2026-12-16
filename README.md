# 酒店评论文本分析：词典匹配 + 描述性统计

对 ChnSentiCorp 酒店评论数据集（7766 条，自带好评/差评标签）做情感分析，复刻课程所讲的文本分析方法。

## 分析流程

数据清洗 → jieba 中文分词 → 去停用词 → 情感词典匹配打分 → 描述性统计与可视化

- 情感打分以 BosonNLP 带权词典为主，台大 NTUSD 简体词典、清华褒贬词典为辅
- 处理了程度副词（如"非常"放大）和否定词（如"不好"反转）
- 综合情感词权重与正/负面词数量判定最终情感

## 主要结果

| 指标 | 数值 |
|---|---|
| 评论总数 | 7766 条（好评 5322 / 差评 2444） |
| 情感判定分布 | 正面 69.6% / 中性 4.3% / 负面 26.1% |
| 与数据集标签一致率 | 77.27% |
| 好评组情感得分均值 | 0.473 |
| 差评组情感得分均值 | -0.047 |

一致率不是 100%，主要因为词典法对转折句、反讽句（如"房间不错但隔音差"）容易误判，这是词典匹配法的固有局限，属正常水平。

## 目录结构

```
.
├── 酒店评论文本分析结果.xlsx   Excel 结果（5 个工作表）
├── 图1_情感分布.png
├── 图2_情感得分对比.png
├── 图3_高频情感词.png
├── 图4_高频词词云.png
├── data/
│   └── ChnSentiCorp_htl_all.csv   原始评论数据
├── 情感词典/
│   ├── BosonNLP_sentiment_score.txt
│   ├── NTUSD_positive_simplified.txt
│   ├── NTUSD_negative_simplified.txt
│   ├── praise.txt
│   └── stopwords_hit.txt          停用词表
└── scripts/
    ├── htl_sentiment_analysis.py  分析主脚本
    └── htl_sentiment_charts.py    绘图脚本
```

Excel 的 5 个工作表：逐条情感分析（7766 条）、描述性统计、高频情感词、高频词 TOP100、方法说明。

## 如何复现

需要 Python 3.8+，依赖：`jieba`、`pandas`、`openpyxl`、`matplotlib`、`wordcloud`。

```
pip install jieba pandas openpyxl matplotlib wordcloud -i https://pypi.tuna.tsinghua.edu.cn/simple
```

在本仓库根目录下运行（脚本使用相对路径，无需修改）：

```
python scripts/htl_sentiment_analysis.py
python scripts/htl_sentiment_charts.py
```

运行后会重新生成 Excel 和 4 张图到仓库根目录。中文图表字体：脚本会依次查找仓库内 `fonts/`、Windows 微软雅黑/黑体、macOS 苹方；都不存在时退回系统默认（可能导致中文显示为方块，不影响数据）。

## 数据来源与引用

- **评论数据**：ChnSentiCorp_htl_all（酒店评论基准数据集），来自 [SophonPlus/ChineseNlpCorpus](https://github.com/SophonPlus/ChineseNlpCorpus)
- **情感词典**：BosonNLP、台湾大学 NTUSD 简体版、清华大学李军褒贬义词典，整理自 [Shimon-Guo/chinese_sentiment_dictionary](https://github.com/Shimon-Guo/chinese_sentiment_dictionary)；NTUSD 原始仓库 [ntunlplab/NTUSD](https://github.com/ntunlplab/NTUSD)
- **停用词表**：哈工大停用词表

方法思路参照课堂所讲的词频统计与情感分析流程，改用 Python 实现，数据采用公开基准数据集。
