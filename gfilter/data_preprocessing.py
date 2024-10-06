import json
import logging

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
      collection_prefix = "In the paper " + title + ": "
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
    self.collection = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset:
      self.collection.append({"content": "Here is some information about " + item["ticker: "] + item["context"], "metadata": {"title": item["ticker"]}})
    logger.info("Loaded {} collections from {}".format(len(self.collection), self.dataset_name))

  def load_qas(self):
    for item in self.dataset:
      self.qas.append({"question": "Here is a question about " + item["ticker: "] + item["question"], "answer": item["answer"], "evidence": [item["context"]], "metadata": {"title": item["ticker"]}})
    logger.info("Loaded {} QAs from {}".format(len(self.qas), self.dataset_name))

class DatasetLoader:
  def __init__(self, dataset_path, dataset_name):
    if dataset_name == "qasper":
      self.dataset = QasperDatasetLoader(dataset_path, dataset_name)
    else:
      raise ValueError("Dataset {} not supported".format(dataset_name))

if __name__ == "__main__":
  import configparser
  config = configparser.ConfigParser()
  config.read('../config.ini')
  dataset_path = config.get('dataset', 'dataset_path')
  dataset_name = config.get('dataset', 'dataset_name')
  dataset = QasperDatasetLoader("../" + dataset_path, dataset_name)
  print(dataset.collections[0])
  print(dataset.qas[0])