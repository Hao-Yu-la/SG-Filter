import sys
sys.path.append("..")
import utils
import gfilter
import logging
import configparser
import os
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', type=str, help='config file')
parser.add_argument('--func', type=str, help='function')
args = parser.parse_args()

# Load config
config_file = args.config_file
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

# Init embedding model
logger.info("Init embedding model")
embed_model_name = config.get('embed_model', 'embed_model_name')
dim = int(config.get('embed_model', 'dim'))
if embed_model_name == "bge-m3":
  embedding_model = gfilter.vectorization.Bgem3Embedding(config.get('embed_model', 'embed_model_path'))
elif embed_model_name == "m3e":
  embedding_model = gfilter.vectorization.M3eEmbedding(config.get('embed_model', 'embed_model_path'))
else:
  raise ValueError("Embedding model {} not supported".format(embed_model_name))

def build_entity_graph():
  # Extract entitys from collections
  logger.info("Extracting entitys from collections")
  entity_extractor = gfilter.entity_extraction.EntityExtractor(
    config.get('entity_extractor', 'model_name'), 
    config.get('entity_extractor', 'api_key'), 
    config.get('entity_extractor', 'api_base'), 
    config.get('entity_extractor', 'api_version'), 
    config.get('entity_extractor', 'entity_types'), 
    output_filename=config.get('entity_extractor', 'entity_path'))
  title_entity_names = {} # title -> entity names. A title corresponds to a text node.
  title_entity_fields = {} # title -> entity fields
  title_chunk_ids = {} # title -> chunk ids
  if dataset_name == "qasper":
    # Extract entitys from abstract, Introduction, Conclusion, Conclusions
    # Think of a paper as a text node
    for collection_id in tqdm(range(len(dataset_loader.dataset.collections)), desc="Extracting entitys from collections"):
      if title_chunk_ids.get(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], None) is None:
        title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
      title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].append(collection_id)
      if dataset_loader.dataset.collections[collection_id]["metadata"]["section_name"] in ["abstract", "Introduction", "Conclusion", "Conclusions"]:
        entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(dataset_loader.dataset.collections[collection_id]["content"])
        if title_entity_names.get(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], None) is None:
          title_entity_names[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
          title_entity_fields[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
        title_entity_names[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].extend(entity_names)
        title_entity_fields[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].extend(entity_fields)
  elif dataset_name == "financial":
    # Extract entitys from content
    # Think of chunks belonging to the same ticker as a text node
    batch_size = 5 # Concatenate multiple chunks for entity extraction
    batch_str = []
    for collection_id in tqdm(range(len(dataset_loader.dataset.collections)), desc="Extracting entitys from collections"):
      if title_chunk_ids.get(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], None) is None:
        title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
      title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].append(collection_id)
      if len(batch_str) == 0 or dataset_loader.dataset.collections[collection_id]["metadata"]["title"] == batch_str[-1][0]:
        batch_str.append((dataset_loader.dataset.collections[collection_id]["metadata"]["title"], dataset_loader.dataset.collections[collection_id]["content"]))
        if len(batch_str) >= batch_size:
          entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(" ".join([item[1] for item in batch_str]))
          if title_entity_names.get(batch_str[0][0], None) is None:
            title_entity_names[batch_str[0][0]] = []
            title_entity_fields[batch_str[0][0]] = []
          title_entity_names[batch_str[0][0]].extend(entity_names)
          title_entity_fields[batch_str[0][0]].extend(entity_fields)
          batch_str = []
      else:
        entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(" ".join([item[1] for item in batch_str]))
        if title_entity_names.get(batch_str[0][0], None) is None:
          title_entity_names[batch_str[0][0]] = []
          title_entity_fields[batch_str[0][0]] = []
        title_entity_names[batch_str[0][0]].extend(entity_names)
        title_entity_fields[batch_str[0][0]].extend(entity_fields)
        batch_str = [(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], dataset_loader.dataset.collections[collection_id]["content"])]
    if len(batch_str) > 0:
      entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(" ".join([item[1] for item in batch_str]))
      if title_entity_names.get(batch_str[0][0], None) is None:
        title_entity_names[batch_str[0][0]] = []
        title_entity_fields[batch_str[0][0]] = []
      title_entity_names[batch_str[0][0]].extend(entity_names)
      title_entity_fields[batch_str[0][0]].extend(entity_fields)
  elif dataset_name == "medical":
    # Extract entitys from content
    # Think of chunks ralated to the same disease as a text node
    title_chunk_ids = dataset_loader.dataset.title_chunk_ids
    for collection_id in tqdm(range(len(dataset_loader.dataset.collections)), desc="Extracting entitys from collections"):
      entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(dataset_loader.dataset.collections[collection_id]["content"])
      for key, value in title_chunk_ids.items():
        if collection_id in value:
          if title_entity_names.get(key, None) is None:
            title_entity_names[key] = []
            title_entity_fields[key] = []
          title_entity_names[key].extend(entity_names)
          title_entity_fields[key].extend(entity_fields)
          break
  elif dataset_name == "scifact":
    # Extract entitys from content
    # Think of each chunk as a text node.
    for collection_id in tqdm(range(len(dataset_loader.dataset.collections)), desc="Extracting entitys from collections"):
      if title_chunk_ids.get(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], None) is None:
        title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
      title_chunk_ids[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].append(collection_id)
      entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(dataset_loader.dataset.collections[collection_id]["content"])
      if title_entity_names.get(dataset_loader.dataset.collections[collection_id]["metadata"]["title"], None) is None:
        title_entity_names[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
        title_entity_fields[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]] = []
      title_entity_names[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].extend(entity_names)
      title_entity_fields[dataset_loader.dataset.collections[collection_id]["metadata"]["title"]].extend(entity_fields)
  else:
    raise ValueError("Dataset {} not supported".format(dataset_name))
  logger.info("Extracted entitys from collections")

  # Build entity graph
  logger.info("Building entity graph")
  entity_graph = gfilter.index.EntityGraph()
  for title in tqdm(title_entity_names.keys(), desc="Building entity graph"):
    entity_graph.add_entity_and_text(title_entity_names[title], title_chunk_ids[title][0], title, fields_list=title_entity_fields[title], chunks_ids=title_chunk_ids[title])
  logger.info("Built entity graph")
  entity_graph_path = config.get('index', 'entity_graph_path')
  if not os.path.exists(entity_graph_path):
    os.makedirs(entity_graph_path)
  entity_graph.save_graph(entity_graph_path + "entity_graph.pkl", entity_graph_path + "entity_map.json")
  logger.info("Saved entity graph to {}".format(entity_graph_path))
  logger.info("Entity graph contains {} nodes and {} edges, and have {} title entities.".format(entity_graph.graph.number_of_nodes(), entity_graph.graph.number_of_edges(), len(title_entity_names.keys())))

def build_entity_index():
  # Vectorize entities
  entity_graph = gfilter.index.EntityGraph()
  entity_graph.load_graph(config.get('index', 'entity_graph_path') + "entity_graph.pkl", config.get('index', 'entity_graph_path') + "entity_map.json")
  logger.info("Vectorizing entities")
  nodes = list(entity_graph.graph.nodes(data=True))
  entity_embeddings = embedding_model.get_embedding_dense([node[1]['name'] for node in nodes])
  logger.info("Vectorized {} entities.".format(len(entity_embeddings)))

  # Build entity index
  logger.info("Building entity index")
  entity_index = gfilter.index.EntityVectorIndex(dim, config.get('entity_extractor', 'entity_types').split(",") + ["title"])
  entity_index.add_vectors(entity_embeddings, [node[1]['fields'] for node in nodes], [node[0] for node in nodes])
  logger.info("Built entity index")
  entity_index_path = config.get('index', 'entity_index_path')
  if not os.path.exists(entity_index_path):
    os.makedirs(entity_index_path)
  entity_index.save_index(entity_index_path + "entity_index")
  logger.info("Saved entity index to {}".format(entity_index_path))

def build_collection_index():
  # Vectorize collections
  logger.info("Vectorizing collections")
  collections = [collection["content"] for collection in dataset_loader.dataset.collections]
  collection_vectors = embedding_model.get_embedding_dense(collections)
  logger.info("Vectorized collections")

  # Build collection index
  logger.info("Building collection index")
  collection_index = gfilter.index.VectorIndex(dim)
  collection_index.add_vectors(collection_vectors)
  logger.info("Built collection index")
  collection_index_path = config.get('index', 'collection_index_path')
  if not os.path.exists(os.path.dirname(collection_index_path)):
    os.makedirs(os.path.dirname(collection_index_path))
  collection_index.save_index(collection_index_path)
  logger.info("Saved collection index to {}".format(collection_index_path))

def build_hnsw_index_from_collection_index():
  # Build hnsw index from collection index
  logger.info("Building hnsw index from collection index")
  collection_index = gfilter.index.VectorIndex(dim)
  collection_index.load_index(config.get('index', 'collection_index_path'))
  collection_index.build_and_save_hnsw_index(config.get('index', 'collection_index_path'), config.get('index', 'collection_index_hnsw_path'))
  logger.info("Built hnsw index from collection index")

if __name__ == "__main__":
  if args.func == "build_entity_graph":
    build_entity_graph()
  elif args.func == "build_entity_index":
    build_entity_index()
  elif args.func == "build_collection_index":
    build_collection_index()
  elif args.func == "build_hnsw_index_from_collection_index":
    build_hnsw_index_from_collection_index()
  else:
    build_entity_graph()
    build_entity_index()
    build_collection_index()