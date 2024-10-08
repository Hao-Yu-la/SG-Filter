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
    self.collections = []
    self.load_collections()
    self.qas = []
    self.load_qas()

  def load_collections(self):
    for item in self.dataset:
      self.collections.append({"content": "Here is some information about " + item["ticker"] + ": " + item["context"], "metadata": {"title": item["ticker"]}})
    logger.info("Loaded {} collections from {}".format(len(self.collections), self.dataset_name))

  def load_qas(self):
    for item in self.dataset:
      self.qas.append({"question": "Here is a question about " + item["ticker"] + ": " + item["question"], "answer": item["answer"], "evidence": [item["context"]], "metadata": {"title": item["ticker"]}})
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

class DatasetLoader:
  def __init__(self, dataset_path, dataset_name):
    if dataset_name == "qasper":
      self.dataset = QasperDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "financial":
      self.dataset = FinancialDatasetLoader(dataset_path, dataset_name)
    elif dataset_name == "medical":
      self.dataset = MedicalDatasetLoader(dataset_path, dataset_name)
    else:
      raise ValueError("Dataset {} not supported".format(dataset_name))

if __name__ == "__main__":
  dataset_path = "../dataset/financial/train-00000-of-00001.parquet"
  dataset_name = "financial"
  # dataset_path = "../dataset/medical/"
  # dataset_name = "medical"
  dataset_loader = DatasetLoader(dataset_path, dataset_name)
  print(dataset_loader.dataset.collections[0])
  print(dataset_loader.dataset.qas[0])