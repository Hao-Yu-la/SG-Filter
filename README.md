# SG-Filter
English | [中文](./README_zh.md)

Open source code for the paper "SG-Filter: Enhancing Similar Text Retrieval via HierarchicalSummarized-Semantic Index and Adaptive Filtering"

## Introduction

This project is the open-source implementation of the paper "SG-Filter: Enhancing Similar Text Retrieval via HierarchicalSummarized-Semantic Index and Adaptive Filtering".

In Retrieval-Augmented Generation (RAG) applications, especially in specialized domains such as finance, medicine, and law, retrieving similar texts is a significant challenge. Traditional vector retrieval methods often fail to produce satisfactory results in these domains because they cannot fully grasp the deep semantics of the text.

This project proposes a new method called **SG-Filter** to improve the accuracy of similar text retrieval in specialized domains through the following steps:

1.  **Entity Extraction**: Identify and extract key entities from the text.
2.  **Graph Construction**: Construct a knowledge graph based on the extracted entities to capture the relationships between them.
3.  **Candidate Filtering**: Use the constructed graph to filter the candidate texts from vector retrieval, selecting the most relevant texts to the query.
4.  **Vector Retrieval**: Combine with vector similarity calculation to obtain high-precision retrieval results.

In this way, SG-Filter can effectively improve the end-to-end performance of RAG.

## Environment Installation

This project uses Conda for environment management. Please follow the steps below to install the dependencies:

```bash
conda env create -f environment.yaml
conda activate gfilter
```

## Usage

### 1. Configuration

First, you need to configure the `run/config/example.ini` file according to your environment. This file contains important configurations such as data paths and model parameters.

### 2. Build Index

Run the following script to preprocess the data, extract entities, and build the graph index:

```bash
sh run/build_index.sh
```

### 3. Text Retrieval

After configuring the `query` and other parameters in `retrieval.sh`, run the following script to perform text retrieval:

```bash
sh run/retrieval.sh
```

### 4. Performance Evaluation

Run the following script to evaluate the performance of the retrieval method:

```bash
sh run/evaluate_performance.sh
```

## Project Structure

```
.
├── gfilter/                # Core code
│   ├── data_preprocessing.py # Data preprocessing
│   ├── entity_extraction.py  # Entity extraction
│   ├── index.py              # Index construction
│   ├── retrieval.py          # Text retrieval
│   └── vectorization.py      # Vectorization
├── run/                    # Scripts and configuration files
│   ├── build_index.sh
│   ├── retrieval.sh
│   ├── evaluate_performance.sh
│   └── config/
│       └── example.ini
└── utils/                  # Utility classes
    ├── evaluation.py       # Performance evaluation
    └── log.py              # Logging
```

## Citation

If you use this project in your research, please cite our paper.

## License

This open-source project is licensed under the [Apache License 2.0](LICENSE).