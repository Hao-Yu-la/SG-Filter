# Copyright 2021 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import csv

logger = logging.getLogger('my_logger')

class QasperDatasetLoader:
  '''
  QasperDatasetLoader is a class that loads the Qasper dataset from the JSON file.
  Qasper dataset is a paper dataset about natural language processing.
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    with open(self.dataset_path, 'r') as f:
      self.dataset = json.load(f)
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()
  
  def load_collections(self):
    for id, item in self.dataset.items():
      title = item['title']
      # collection_prefix = "In the paper " + title + ": "
      collection_prefix = ""
      abstract = item["abstract"]
      metadata = {"title": title, "section_name": "abstract"}
      self.collections.append({"content": collection_prefix + abstract, "metadata": metadata})
      for section in item["full_text"]:
        section_name = section["section_name"]
        metadata = {"title": title, "section_name": section_name}
        for paragraph in section["paragraphs"]:
          self.collections.append({"content": collection_prefix + paragraph, "metadata": metadata})
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for id, item in self.dataset.items():
      title = item['title']
      metadata = {"title": title}
      question_prefix = "In the paper " + title + ", "
      for qa in item["qas"]:
        question = qa["question"]
        answer_0 = qa["answers"][0]["answer"]
        answer = ", ".join(answer_0["extractive_spans"]) + answer_0["free_form_answer"] + (str(answer_0["yes_no"]) if answer_0["yes_no"] != None else "")
        highlight_evidence = answer_0["highlighted_evidence"]
        evidence = answer_0["evidence"]
        self.qas.append({"question": question_prefix + question, "answer": answer, "evidence": evidence, "highlight_evidence": highlight_evidence, "metadata": metadata})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class FinancialDatasetLoader:
  '''
  FinancialDatasetLoader is a class that loads the financial-qa dataset from the parquet file.
  Financial-qa dataset is a dataset about financial.
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    import pyarrow.parquet as pq
    self.dataset = pq.read_table(self.dataset_path).to_pylist()
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset:
      self.collections.append({"content": item["context"], "metadata": {"title": item["ticker"]}})
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset:
      self.qas.append({"question": "About " + item["ticker"] + ": " + item["question"], "answer": item["answer"], "evidence": [item["context"]], "metadata": {"title": item["ticker"]}})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class MedicalDatasetLoader:
  '''
  MedicalDatasetLoader is a class that loads the medical-qa dataset from the jsonl file.
  Medical-qa dataset is a dataset about medical.
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    self.dataset_default = []
    with open(dataset_path + 'default.jsonl', 'r') as f:
      for line in f:
        self.dataset_default.append(json.loads(line))
    self.dataset_corpus = []
    self.dataset_corpus_ids = {}
    with open(dataset_path + 'corpus.jsonl', 'r') as f:
      for line in f:
        self.dataset_corpus.append(json.loads(line))
    self.dataset_queries = []
    with open(dataset_path + 'queries.jsonl', 'r') as f:
      for line in f:
        self.dataset_queries.append(json.loads(line))
    with open(dataset_path + 'title_chunk_ids.json', 'r') as f:
      self.title_chunk_ids = json.load(f)
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset_corpus:
      self.collections.append({"content": item["text"]})
      self.dataset_corpus_ids[item["_id"]] = len(self.collections) - 1
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset_queries:
      evidence_id = []
      for qa in self.dataset_default:
        if qa["query-id"] == item["_id"]:
          evidence_id.append(self.dataset_corpus_ids[qa["corpus-id"]])
      self.qas.append({"question": item["text"], "evidence": [self.collections[evidence_id_one]["content"] for evidence_id_one in evidence_id], "evidence_id": evidence_id})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))
    self.qas = self.qas[::4]

class QuoraDatasetLoader:
  '''
  QuoraDatasetLoader is a class that loads the quora dataset from the json file.
  Quora dataset is about wide domain and diverse topics. It consists of pairs of questions and marks whether the semantics of the two questions are the same.
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    self.dataset_corpus = []
    self.dataset_corpus_ids = {}
    self.dataset_queries = []
    self.dataset_queries_ids = {}
    self.dataset_qrels = []
    with open(self.dataset_path + "/corpus.jsonl", 'r') as f:
      for line in f:
        self.dataset_corpus.append(json.loads(line))
    with open(self.dataset_path + "/queries.jsonl", 'r') as f:
      for line in f:
        self.dataset_queries.append(json.loads(line))
    with open(self.dataset_path + "/qrels/test.tsv", 'r') as f:
      reader = csv.DictReader(f, delimiter='\t')
      for row in reader:
        self.dataset_qrels.append(row)
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset_corpus:
      self.collections.append({"content": item["text"]})
      self.dataset_corpus_ids[item["_id"]] = len(self.collections) - 1
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset_queries[5000:]: # from the 5001th question is test dataset
      evidence_id = []
      for qa in self.dataset_qrels:
        if qa["query-id"] == item["_id"]:
          evidence_id.append(self.dataset_corpus_ids[qa["corpus-id"]])
      self.qas.append({"question": item["text"], "evidence": [self.collections[evidence_id_one]["content"] for evidence_id_one in evidence_id], "evidence_id": evidence_id})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class HotpotqaDatasetLoader:
  '''
  HotpotqaDatasetLoader is a class that loads the hotpotqa dataset from the json file.
  Hotpotqa dataset is multi-hop question answering dataset, and it covers a wide range of fields. 
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    self.dataset_corpus = []
    self.dataset_corpus_ids = {}
    self.dataset_queries = []
    self.dataset_queries_ids = {}
    self.dataset_qrels = []
    with open(self.dataset_path + "/corpus.jsonl", 'r') as f:
      for line in f:
        self.dataset_corpus.append(json.loads(line))
    with open(self.dataset_path + "/queries.jsonl", 'r') as f:
      for line in f:
        self.dataset_queries.append(json.loads(line))
    with open(self.dataset_path + "/qrels/test.tsv", 'r') as f:
      reader = csv.DictReader(f, delimiter='\t')
      for row in reader:
        self.dataset_qrels.append(row)
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset_corpus:
      self.collections.append({"content": item["text"], "metadata": {"title": item["title"]}})
      self.dataset_corpus_ids[item["_id"]] = len(self.collections) - 1
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset_queries[90447:]: # from the 90448th question is test dataset
      evidence_id = []
      for qa in self.dataset_qrels:
        if qa["query-id"] == item["_id"]:
          evidence_id.append(self.dataset_corpus_ids[qa["corpus-id"]])
      self.qas.append({"question": item["text"], "evidence": [self.collections[evidence_id_one]["content"] for evidence_id_one in evidence_id], "evidence_id": evidence_id})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class ScifactDatasetLoader:
  '''
  ScifactDatasetLoader is a class that loads the scifact dataset from the json file.
  Scifact dataset is a dataset about scientific articles.
  '''
  def __init__(self, dataset_path, dataset_name):
    self.dataset_path = dataset_path
    self.dataset_name = dataset_name
    self.dataset_corpus = []
    self.dataset_corpus_ids = {}
    self.dataset_queries = []
    self.dataset_queries_ids = {}
    self.dataset_qrels = []
    with open(self.dataset_path + "/corpus.jsonl", 'r') as f:
      for line in f:
        self.dataset_corpus.append(json.loads(line))
    with open(self.dataset_path + "/queries.jsonl", 'r') as f:
      for line in f:
        self.dataset_queries.append(json.loads(line))
    with open(self.dataset_path + "/qrels/test.tsv", 'r') as f:
      reader = csv.DictReader(f, delimiter='\t')
      for row in reader:
        self.dataset_qrels.append(row)
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset_corpus:
      self.collections.append({"content": item["title"] + " " + item["text"], "metadata": {"title": item["title"]}})
      self.dataset_corpus_ids[item["_id"]] = len(self.collections) - 1
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset_queries[809:]: # from the 810th question is test dataset
      evidence_id = []
      for qa in self.dataset_qrels:
        if qa["query-id"] == item["_id"]:
          evidence_id.append(self.dataset_corpus_ids[qa["corpus-id"]])
      self.qas.append({"question": item["text"], "evidence": [self.collections[evidence_id_one]["content"] for evidence_id_one in evidence_id], "evidence_id": evidence_id})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class DatasetLoader:
  def __init__(self, dataset_path, dataset_name):
    if dataset_name == "qasper":
      self.dataset = QasperDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "financial":
      self.dataset = FinancialDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "medical":
      self.dataset = MedicalDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "quora":
      self.dataset = QuoraDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "hotpotqa":
      self.dataset = HotpotqaDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "scifact":
      self.dataset = ScifactDatasetLoader(dataset_path, dataset_name)
    else:
      raise ValueError("Dataset {} not supported".format(dataset_name))

if __name__ == "__main__":
  dataset_path = "../dataset/quora"
  dataset_name = "quora"
  dataset_loader = DatasetLoader(dataset_path, dataset_name)
  print(dataset_loader.dataset.collections[0])
  print(dataset_loader.dataset.qas[0])