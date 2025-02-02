import sys
sys.path.append("..")
import utils
import gfilter
import logging
import configparser
import os
import json
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', type=str, help='config file')
parser.add_argument('--log_file', type=str, help='log file', default="../output/log/result.log")
parser.add_argument('--k', type=int, help='recall num')
parser.add_argument('--rates', type=str, help='rates')
parser.add_argument('--entity_ks', type=str, help='entity num')
parser.add_argument('--entity_fields_thresholds', type=str, help='entity fields thresholds')
parser.add_argument('--collection_ks', type=str, help='collection num')
parser.add_argument('--max_hop', type=int, help='max hop')
parser.add_argument('--no_entity_start_node_scores_refine', action='store_true', help='entity start node scores refine')
parser.add_argument('--retrieval_result_path', type=str, help='retrieval result path')
parser.add_argument('--use_query_rewrite', action='store_true', help='use query rewrite')
parser.add_argument('--filter_method', type=str, help='filter method')
parser.add_argument('--use_hnsw', action='store_true', help='use hnsw')
parser.add_argument('--ef', type=int, help='ef')
parser.add_argument('--disable_log', action='store_true', help='disable log')
args = parser.parse_args()

# Load config
config_file = args.config_file
config = configparser.ConfigParser()
config.read(config_file)
if not args.disable_log:
  utils.log.init_logging(config['log']['log_path'])
logger = logging.getLogger('my_logger')
log_result_file = logging.FileHandler(args.log_file)
log_result_file.setLevel(logging.WARNING)
logger.addHandler(log_result_file)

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
retrieval = gfilter.retrieval.Retrieval(dim, 
                                        entity_graph_path=config.get('index', 'entity_graph_path'), 
                                        entity_index_path=config.get('index', 'entity_index_path'), 
                                        collection_index_path=config.get('index', 'collection_index_path'), 
                                        collection_index_hnsw_path=config.get('index', 'collection_index_hnsw_path'),
                                        entity_fields=entity_fields)
embed_model_name = config.get('embed_model', 'embed_model_name')
dim = int(config.get('embed_model', 'dim'))
if embed_model_name == "bge-m3":
  embedding_model = gfilter.vectorization.Bgem3Embedding(config.get('embed_model', 'embed_model_path'))
elif embed_model_name == "m3e":
  embedding_model = gfilter.vectorization.M3eEmbedding(config.get('embed_model', 'embed_model_path'))
else:
  raise ValueError("Embedding model {} not supported".format(embed_model_name))
logger.info("Initialized retrieval and vectorizer {}".format(embed_model_name))

def retrieval_and_evaluation(question_num):
  # Perform retrieval and evaluation
  logger.info(f"Performing retrieval and evaluation {dataset_name}, {question_num} questions")
  k = int(config.get('retrieval', 'k'))
  if args.k:
    k = args.k
  rates = config.get('retrieval', 'rates').split(",")
  rates = [float(rate) for rate in rates]
  if args.rates:
    rates = args.rates.split(",")
    rates = [float(rate) for rate in rates]
  entity_ks = config.get('retrieval', 'entity_ks').split(",")
  entity_ks = [int(entity_k) for entity_k in entity_ks]
  if args.entity_ks:
    entity_ks = args.entity_ks.split(",")
    entity_ks = [int(entity_k) for entity_k in entity_ks]
  entity_fields_thresholds = json.loads(config.get('retrieval', 'entity_fields_thresholds')) #[{"title": 4, "SUMMARY": 5}, {"APPROACHES": 3}]
  if args.entity_fields_thresholds:
    entity_fields_thresholds = json.loads(args.entity_fields_thresholds)
  collection_ks = config.get('retrieval', 'collection_ks').split(",")
  collection_ks = [int(collection_k) for collection_k in collection_ks]
  if args.collection_ks:
    collection_ks = args.collection_ks.split(",")
    collection_ks = [int(collection_k) for collection_k in collection_ks]
  if 'max_hop' in config['retrieval']:
    max_hop = config.getint('retrieval', 'max_hop')
  else:
    max_hop = 99
  if args.max_hop:
    max_hop = args.max_hop
  entity_start_node_scores_refine = True
  if args.no_entity_start_node_scores_refine:
    entity_start_node_scores_refine = False
  retrieval_result_path = config.get('retrieval', 'retrieval_result_path')
  if args.retrieval_result_path:
    retrieval_result_path = args.retrieval_result_path
  if not os.path.exists(os.path.dirname(retrieval_result_path)):
    os.makedirs(os.path.dirname(retrieval_result_path))
  use_query_rewrite = args.use_query_rewrite
  if use_query_rewrite:
    rewrite_query_path = config.get('retrieval', 'rewrite_query_path')
  filter_method = "search_after_filter"
  if 'filter_method' in config['retrieval']:
    filter_method = config.get('retrieval', 'filter_method')
  if args.filter_method:
    filter_method = args.filter_method
  use_hnsw = args.use_hnsw
  ef = 100
  if 'ef' in config['retrieval']:
    ef = config.getint('retrieval', 'ef')
  if args.ef:
    ef = args.ef
  logger.warning(f"Dataset: {dataset_name}, Parameter k: {k}, rates: {rates}, entity_ks: {entity_ks}, entity_fields_thresholds: {entity_fields_thresholds}, collection_ks: {collection_ks}, retrieval_result_path: {retrieval_result_path}")
  logger.warning(f"filter_method: {filter_method}, use_hnsw: {use_hnsw}, ef: {ef}, entity_start_node_scores_refine: {entity_start_node_scores_refine}")
  if use_query_rewrite:
    with open(rewrite_query_path, 'r') as f:
      rewrite_queries = json.load(f)
      logger.warning("Using rewrite queries")
      logger.info(f"Loaded {len(rewrite_queries)} rewrite queries from {rewrite_query_path}")

  recall = 0
  precision = 0
  f1 = 0
  recall_filter = {rate: 0 for rate in rates}
  retrieval_time = 0.0
  retrieval_time_list = []
  invalid_question_num = 0
  question_i = 0
  for question in dataset_loader.dataset.qas[:question_num]:
    # Vectorize question
    question_text = question["question"]
    if use_query_rewrite:
      question_text = rewrite_queries[question_i]
    question_vector = embedding_model.get_embedding_dense([question_text])[0]
    # Retrieval
    try:
      collection_ids, collection_scores, filter_results, retrieval_time_one = retrieval.retrieve(question_vector, k, rates, entity_ks, 
        entity_fields_thresholds, collection_ks, max_hop, entity_start_node_scores_refine, filter_method, use_hnsw, ef)
    except Exception as e:
      logger.error(f"Retrieval error: {e}")
      break
    collection_ids = [int(collection_id) for collection_id in collection_ids]
    collection_scores = [float(collection_score) for collection_score in collection_scores]
    question_i += 1
    retrieval_time += retrieval_time_one
    retrieval_time_list.append(retrieval_time_one)
    # Save retrieval result
    with open(retrieval_result_path, 'a') as f:
      json.dump({"question": question_text, "collection_ids": collection_ids, "collection_scores": collection_scores, "collection_content": [dataset_loader.dataset.collections[collection_id]["content"] for collection_id in collection_ids]}, f, ensure_ascii=False)
      f.write("\n")
    # Evaluation
    # compute recall and precision
    hit = 0 #The number of positive samples included in the recall results
    correct_set = set() #The result set that contains positive samples in the recall results
    hit_filter = {rate: 0 for rate in rates} #The number of positive samples included in the filter results
    if dataset_name in ["qasper", "financial", "medical", "quora", "scifact"]:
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
        if len(collection_ids) == 0:
          precision_one = 0
        else:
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
        logger.debug(f"Question: {question_text}, Hit: {hit}, Recall: {recall_one}, Precision: {precision_one}, F1: {f1_one}, Hit filter: {hit_filter}, retrieval time: {retrieval_time_one}")
    else:
      raise ValueError("Dataset {} not supported".format(dataset_name))
  logger.info("Retrieval and evaluation done")
  recall /= (question_num - invalid_question_num)
  precision /= (question_num - invalid_question_num)
  f1 /= (question_num - invalid_question_num)
  retrieval_time /= question_num
  for rate in rates:
    recall_filter[rate] /= (question_num - invalid_question_num)
  logger.info(f"Invalid question num: {invalid_question_num}, valid question num: {question_num - invalid_question_num}")
  logger.info(f"Retrieval time list:\n{retrieval_time_list}")
  logger.warning("Recall, Precision, F1, Recall_filter, Retrieval_time_avg are:\n{}\n{}\n{}\n{}\n{}".format(recall, precision, f1, recall_filter, retrieval_time))
  return recall, precision, f1, recall_filter

if __name__ == "__main__":
  question_num = int(config.getint('retrieval', 'question_num'))
  retrieval_and_evaluation(question_num)
  logger.warning("------------------------- Done -------------------------")
