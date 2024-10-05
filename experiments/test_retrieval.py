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
logger.info("Initialized retrieval and vectorizer")

# Perform retrieval and evaluation
logger.info("Performing retrieval and evaluation")
k = int(config.get('retrieval', 'k'))
rates = config.get('retrieval', 'rates').split(",")
rates = [float(rate) for rate in rates]
entity_ks = config.get('retrieval', 'entity_ks').split(",")
entity_ks = [int(entity_k) for entity_k in entity_ks]
entity_fields_thresholds = json.loads(config.get('retrieval', 'entity_fields_thresholds')) #[{"title": 4, "SUMMARY": 5}, {"APPROACHES": 3}]
collection_ks = config.get('retrieval', 'collection_ks').split(",")
collection_ks = [int(collection_k) for collection_k in collection_ks]
retrieval_result_path = config.get('retrieval', 'retrieval_result_path')

for question in tqdm(dataset_loader.dataset.qas):
  # Vectorize question
  question_text = question["question"]
  question_vector = embedding_model.get_embedding_dense([question_text])[0]
  # Retrieval
  collection_ids, collection_scores = retrieval.retrieve(question_vector, k, rates, entity_ks, entity_fields_thresholds, collection_ks)
  # Evaluation
  

