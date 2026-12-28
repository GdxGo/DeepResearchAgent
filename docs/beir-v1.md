# 第十六阶段 · BEIR 跨数据集检索评测

[首页](../README.md) · [固定方案](../data/benchmarks/beir-v1.json) · [评测代码](../src/deep_research_agent/beir.py) · [逐题记录](beir-v1-results.json) · [独立核验](../scripts/audit_beir.py)

上一阶段在 12 道合成题中观察到，检索范围会影响研究员能否发现冲突。这里先单独验证更基础的问题：在两套外部语料中，把关键词和语义排序合并，能否让相关文档排得更靠前？

## 实验结果

**在两套语料上，RRF 融合的平均 nDCG@10 都高于 BM25，但不一定能找到更多证据。** SciFact 上 E5 单路召回率为 0.8066，高于融合的 0.7857。若研究员只读取排名最前的几篇，需要同时衡量前排质量和关键材料掉出候选集的风险。

对比 E5 单路时，SciFact 的差值区间包含 0。NFCorpus 的区间下限仅为 0.000002，接近 0，对重采样扰动可能敏感。现有结果不足以说明融合在不同任务中都优于 E5。

![公开检索评测](beir-v1.png)

每个分数均为各自测试集的查询均值。指标截断位置均为 10。两套测试集的标注密度不同，分别报告。

| 数据集 | 策略 | nDCG@10 | Recall@10 | MRR@10 | Hit@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | BM25 | 0.6487 | 0.7712 | 0.6141 | 0.7900 |
| SciFact | E5 | 0.6770 | 0.8066 | 0.6451 | 0.8200 |
| SciFact | RRF | 0.6839 | 0.7857 | 0.6581 | 0.8033 |
| NFCorpus | BM25 | 0.2985 | 0.1428 | 0.5100 | 0.6811 |
| NFCorpus | E5 | 0.3111 | 0.1505 | 0.5089 | 0.6904 |
| NFCorpus | RRF | 0.3282 | 0.1590 | 0.5393 | 0.7059 |

### 排序差值

下表按查询成对计算 nDCG@10 差值，正数表示前者更好。每个数据集独立按查询有放回重采样 10,000 次，固定种子 1601，取 2.5% 和 97.5% 分位点。胜、平、负按逐题分差统计，保留 12 位小数再比较。区间未做多重比较校正。

| 数据集 | 对照 | 平均差值 | 95% 配对区间 | 胜 / 平 / 负 |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | RRF − BM25 | +0.035210 | [0.011616, 0.057387] | 64 / 209 / 27 |
| SciFact | RRF − E5 | +0.006918 | [-0.022874, 0.037201] | 64 / 183 / 53 |
| SciFact | E5 − BM25 | +0.028292 | [-0.012790, 0.067759] | 78 / 160 / 62 |
| NFCorpus | RRF − BM25 | +0.029649 | [0.017695, 0.041887] | 127 / 136 / 60 |
| NFCorpus | RRF − E5 | +0.017093 | [0.000002, 0.033867] | 116 / 128 / 79 |
| NFCorpus | E5 − BM25 | +0.012556 | [-0.009876, 0.035549] | 114 / 104 / 105 |

### 回放两类差异

在看板按查询 ID 筛选可复查前十名。下面的十名以外位置由同一组候选完整融合后复核，仅作事后诊断。

- **两路都召回时**，SciFact 查询 `440` 的唯一正标注文档在 BM25 排第 8，E5 排第 1，融合后排第 1。NFCorpus 查询 `PLAIN-307` 的三篇高相关文档在 BM25 排第 2、19、15，在 E5 排第 2、1、8，融合后排第 1、3、5。
- **只有一路召回时**，SciFact 查询 `1221` 的唯一正标注文档在 E5 排第 1，却没有进入 BM25 前 100，融合后降到第 21。查询 `1363` 则相反，BM25 首位结果未进入 E5 前 100，融合后排第 20。两题融合后的前十名均由两路共同召回。按当前公式，单路首位只得 1/61，双路都排第 40 的候选能得 2/100，足以超过它。可在独立开发集验证为单路高排名文档保留席位的策略。

## 评测约定

1. 在 [ad1fc0c](https://github.com/GdxGo/DeepResearchAgent/commit/ad1fc0c) 固定数据包 SHA-256、测试划分、三种排序、候选深度和统计口径。未用测试集调参或训练。未核实预训练语料是否包含测试样本。
2. SciFact 有 300 条查询、5,183 篇文档和 339 对正标注。NFCorpus 有 323 条查询、3,633 篇文档和 12,334 对正标注。只选取各自 `qrels/test.tsv` 中的查询，在各自全部文档上排序。预先校验标注覆盖与 ID，排序函数仅接收文本、向量和检索参数。没有使用答案片段或标注筛选候选文档。
3. 以完整文档为检索单位，标题加换行加正文。复用项目 `BM25Index`、本地 `multilingual-e5-small` 和 `knowledge.fusion.fuse`。BM25 保留全文，E5 按 query / passage 前缀输入，CPU 批量编码，按模型窗口截断到 512 tokens。精确余弦排序，不使用近似索引。两路同分时按文档 ID 字符串升序。RRF 对两路各自前 100 名累加 1/(60 + 排名)，缺席不加分，同分先比较 BM25 名次，再比较向量名次。
4. nDCG 使用线性相关度和对数折扣，理想排序由全部正标注构造。Recall 按命中的正标注占全部正标注的比例计算。MRR 取首个相关文档名次的倒数。Hit 记录是否至少命中一次。无命中时均记 0。未标注文档按 0 分处理，不能据此断定文档无关。NFCorpus 的部分查询有超过 10 篇相关文档，前十名全命中时 Recall 也可能远低于 1。
5. 这轮只测研究员获取证据的检索组件。使用完整文档、内存精确向量检索，不含生产分块、模型写作、任务调度、裁判或付费搜索。分数不能直接解释为多智能体问答准确率，也不能与上一阶段整题通过率直接比较。

## 复现与核验

**离线查看**　安装基础依赖后，从已发布的相关性记录重算六组汇总、配对区间和胜平负。无需模型和数据包。CI 执行这条路径并在 Chrome 中测试交互，不会重新生成向量。

```powershell
uv run --frozen python -m examples.beir_bench --baseline
Start-Process .\data\evaluations\beir-v1\index.html
```

**从原始材料重跑**　前两条命令分别准备数据包和固定版本的 E5，已有缓存可复用。第三条只访问本地数据。不同硬件和依赖版本的浮点舍入可能影响极接近的排序。

```powershell
uv run --frozen python -m examples.beir_bench --download
uv run --frozen --extra embedding deep-research-kb download
uv run --frozen --extra embedding python -m examples.beir_bench --run
uv run --no-project --python 3.12 --with pytrec-eval-terrier==0.5.11 python scripts/audit_beir.py
```

本次使用 pytrec-eval-terrier 0.5.11 从原始标注和本地排名独立计算 nDCG、Recall、倒数排名，并以倒数排名是否大于零推导 Hit。共 1,869 组排名、7,476 个逐题数值均在绝对误差 1e-12 内一致。 原始排名、向量、压缩包和本地分数保存在 `data/evaluations/beir-v1/`。发布文件只记录方案、统计、查询 ID、正标注数量和前十名对应的相关性等级。用这一文件可以复算评分，检索本身需通过原始材料重跑。

## 数据出处

- Thakur 等，2021，[BEIR](https://github.com/beir-cellar/beir)，提供统一的检索格式和下载清单。
- Wadden 等，2020，[Fact or Fiction: Verifying Scientific Claims](https://github.com/allenai/scifact)。使用 [BEIR SciFact](https://huggingface.co/datasets/BeIR/scifact) 的检索标注，未评测立场判断。
- Boteva、Gholipour、Sokolov 和 Riezler，2016，[A Full-Text Learning to Rank Dataset for Medical Information Retrieval](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)。使用 [BEIR NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) 的分级检索标注。

两个 BEIR 数据卡均标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。本项目将标注转换为排名相关性记录，随结果发布的衍生标注按同一许可提供。项目代码的 MIT 许可不覆盖第三方语料，使用原始材料请核对各自条款。
