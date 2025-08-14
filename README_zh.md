# SG-Filter
[English](README.md) | 中文

《SG-Filter: Enhancing Similar Text Retrieval via HierarchicalSummarized-Semantic Index and Adaptive Filtering》论文开源代码

## 介绍

本项目为论文《SG-Filter: Enhancing Similar Text Retrieval via HierarchicalSummarized-Semantic Index and Adaptive Filtering》的开源实现。

在检索增强生成（RAG）应用中，尤其是在金融、医疗、法律等专业领域，相似文本的检索是一个巨大的挑战。传统的向量检索方法在处理这些领域的文本时，往往因为无法充分理解文本的深层语义而导致检索结果不佳。

本项目提出了一种名为**SG-Filter**的新方法，通过以下步骤提高专业领域相似文本的检索精度：

1.  **实体词抽取**: 从文本中识别和抽取出关键的实体词。
2.  **图谱构建**: 基于抽取的实体词构建知识图谱，捕捉实体之间的关系。
3.  **候选文本过滤**: 利用构建的图谱对向量检索的候选文本进行过滤，筛选出与查询最相关的文本。
4.  **向量检索**: 结合向量相似度计算，最终得到高精度的检索结果。

通过这种方式，SG-Filter能够有效提升RAG的端到端效果。

## 环境安装

本项目使用Conda进行环境管理，请按照以下步骤安装依赖：

```bash
conda env create -f environment.yaml
conda activate gfilter
```

## 使用方法

### 1. 配置

首先，需要根据您的环境配置`run/config/example.ini`文件。该文件包含了数据路径、模型参数等重要配置。

### 2. 构建索引

运行以下脚本来预处理数据、抽取实体并构建图谱索引：

```bash
sh run/build_index.sh
```

### 3. 文本检索

配置好`retrieval.sh`中的`query`等参数后，运行以下脚本进行文本检索：

```bash
sh run/retrieval.sh
```

### 4. 性能评估

运行以下脚本来评估检索方法的性能：

```bash
sh run/evaluate_performance.sh
```

## 项目结构

```
.
├── gfilter/                # 核心代码
│   ├── data_preprocessing.py # 数据预处理
│   ├── entity_extraction.py  # 实体抽取
│   ├── index.py              # 索引构建
│   ├── retrieval.py          # 文本检索
│   └── vectorization.py      # 向量化
├── run/                    # 运行脚本和配置文件
│   ├── build_index.sh
│   ├── retrieval.sh
│   ├── evaluate_performance.sh
│   └── config/
│       └── example.ini
└── utils/                  # 工具类
    ├── evaluation.py       # 性能评估
    └── log.py              # 日志
```

## 引用

如果您在研究中使用了本项目，请引用我们的论文。

## License

本开源项目采用 [Apache License 2.0](LICENSE) 许可协议。
