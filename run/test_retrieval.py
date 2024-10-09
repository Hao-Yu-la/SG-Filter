import sys
sys.path.append("..")
import utils
import gfilter
import logging
import configparser
import os
import json
from tqdm import tqdm

# Load config
config_file = sys.argv[1]
config = configparser.ConfigParser()
config.read(config_file)
utils.log.init_logging(config['log']['log_path'])
logger = logging.getLogger('my_logger')

# Load dataset
dataset_path = config.get('dataset', 'dataset_path')
dataset_name = config.get('dataset', 'dataset_name')
logger.info(f"Loading dataset {dataset_name} from {dataset_path}")
dataset_loader = gfilter.data_preprocessing.DatasetLoader(dataset_path, dataset_name)
logger.info(f"Loaded dataset {dataset_name} collections from {dataset_name}")

# Init retrieval and vectorizer
logger.info("Initializing retrieval and vectorizer")
dim = int(config.get('embed_model', 'dim'))
entity_fields = config.get('entity_extractor', 'entity_types').split(",") + ["title"]
retrieval = gfilter.retrieval.Retrieval(config.get('index', 'entity_graph_path'), config.get('index', 'entity_index_path'), config.get('index', 'collection_index_path'), dim, entity_fields)
embed_model_name = config.get('embed_model', 'embed_model_name')
dim = int(config.get('embed_model', 'dim'))
if embed_model_name == "bge-m3":
  embedding_model = gfilter.vectorization.Bgem3Embedding(config.get('embed_model', 'embed_model_path'))
else:
  raise ValueError("Embedding model {} not supported".format(embed_model_name))
logger.info("Initialized retrieval and vectorizer {}".format(embed_model_name))

def retrieval_and_evaluation(question_num, use_query_rewrite=False, rewrite_query_path=""):
  # Perform retrieval and evaluation
  logger.info(f"Performing retrieval and evaluation {dataset_name}, {question_num} questions")
  k = int(config.get('retrieval', 'k'))
  rates = config.get('retrieval', 'rates').split(",")
  rates = [float(rate) for rate in rates]
  entity_ks = config.get('retrieval', 'entity_ks').split(",")
  entity_ks = [int(entity_k) for entity_k in entity_ks]
  entity_fields_thresholds = json.loads(config.get('retrieval', 'entity_fields_thresholds')) #[{"title": 4, "SUMMARY": 5}, {"APPROACHES": 3}]
  collection_ks = config.get('retrieval', 'collection_ks').split(",")
  collection_ks = [int(collection_k) for collection_k in collection_ks]
  retrieval_result_path = config.get('retrieval', 'retrieval_result_path')
  if not os.path.exists(os.path.dirname(retrieval_result_path)):
    os.makedirs(os.path.dirname(retrieval_result_path))
  logger.info(f"Parameter k: {k}, rates: {rates}, entity_ks: {entity_ks}, entity_fields_thresholds: {entity_fields_thresholds}, collection_ks: {collection_ks}, retrieval_result_path: {retrieval_result_path}")
  if use_query_rewrite:
    with open(rewrite_query_path, 'r') as f:
      rewrite_queries = json.load(f)
      logger.info("Using rewrite queries")
      logger.info(f"Loaded {len(rewrite_queries)} rewrite queries from {rewrite_query_path}")

  recall = 0
  precision = 0
  f1 = 0
  recall_filter = {rate: 0 for rate in rates}
  invalid_question_num = 0
  question_i = 0
  for question in dataset_loader.dataset.qas[:question_num]:
    # Vectorize question
    question_text = question["question"]
    if use_query_rewrite:
      question_text = rewrite_queries[question_i]
    question_vector = embedding_model.get_embedding_dense([question_text])[0]
    # Retrieval
    collection_ids, collection_scores, filter_results = retrieval.retrieve(question_vector, k, rates, entity_ks, entity_fields_thresholds, collection_ks)
    collection_ids = [int(collection_id) for collection_id in collection_ids]
    collection_scores = [float(collection_score) for collection_score in collection_scores]
    question_i += 1
    # Save retrieval result
    with open(retrieval_result_path, 'a') as f:
      json.dump({"question": question_text, "collection_ids": collection_ids, "collection_scores": collection_scores, "collection_content": [dataset_loader.dataset.collections[collection_id]["content"] for collection_id in collection_ids]}, f, ensure_ascii=False)
      f.write("\n")
    # Evaluation
    # compute recall and precision
    hit = 0 #The number of positive samples included in the recall results
    correct_set = set() #The result set that contains positive samples in the recall results
    hit_filter = {rate: 0 for rate in rates} #The number of positive samples included in the filter results
    if dataset_name in ["qasper", "financial", "medical"]:
      if dataset_name == "qasper":
        evidences = question["highlight_evidence"]
      else:
        evidences = question["evidence"]
      for evidence in evidences:
        for collection_id in collection_ids:
          if evidence in dataset_loader.dataset.collections[collection_id]["content"]:
            hit += 1
            correct_set.add(collection_id)
            break
        for rate in rates:
          if rate == 1:
            hit_filter[rate] += 1
          else:
            for collection_id in filter_results[rate]:
              if evidence in dataset_loader.dataset.collections[collection_id]["content"]:
                hit_filter[rate] += 1
                break
      if len(evidences) == 0:
        invalid_question_num += 1
      else:
        recall_one = hit / len(evidences)
        precision_one = len(correct_set) / len(collection_ids)
        recall += recall_one
        precision += precision_one
        for rate in rates:
          recall_filter[rate] += hit_filter[rate] / len(evidences)
        # compute f1
        if hit > 0 :
          f1_one = 2 * recall_one * precision_one / (recall_one + precision_one)
          f1 += f1_one
        else:
          f1_one = 0
        logger.info(f"Question: {question_text}, Hit: {hit}, Recall: {recall_one}, Precision: {precision_one}, F1: {f1_one}, Hit filter: {hit_filter}")
    else:
      raise ValueError("Dataset {} not supported".format(dataset_name))
  logger.info("Retrieval and evaluation done")
  recall /= (question_num - invalid_question_num)
  precision /= (question_num - invalid_question_num)
  f1 /= (question_num - invalid_question_num)
  for rate in rates:
    recall_filter[rate] /= (question_num - invalid_question_num)
  logger.info(f"Invalid question num: {invalid_question_num}, valid question num: {question_num - invalid_question_num}")
  logger.info("Recall: {}, Precision: {}, F1: {}, Recall_filter: {}".format(recall, precision, f1, recall_filter))
  return recall, precision, f1, recall_filter

if __name__ == "__main__":
  question_num = int(config.getint('retrieval', 'question_num'))
  if len(sys.argv) > 2:
    use_query_rewrite = True
    rewrite_query_path = sys.argv[2]
    retrieval_and_evaluation(question_num, use_query_rewrite, rewrite_query_path)
  else:
    retrieval_and_evaluation(question_num)
