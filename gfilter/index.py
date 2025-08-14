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

import logging
import networkx as nx
import faiss
import pickle
import json
import numpy as np
import os

logger = logging.getLogger('my_logger')

class EntityGraph:
  '''
  EntityGraph is a class that builds a graph of entity nodes and text nodes.
  It uses the networkx library to build the graph.
  '''
  def __init__(self, entity_id_start=1000000):
    '''
    Initializes the EntityGraph class. The entity_id_start parameter is used to set the starting ID for entity nodes in the graph. The text node IDs are less than entity_id_start.
    '''
    self.graph = nx.Graph()
    self.entity_map = {}
    self.entity_id_start = entity_id_start

  def add_entity_node(self, entity_id, entity_name, fields=None):
    '''
    Adds an entity node to the graph. The entity_id parameter is used to identify the node. The entity_name parameter is used to set the entity content. The fields parameter is used to set the entity's fields.
    '''
    self.entity_map[entity_name] = entity_id
    self.graph.add_node(entity_id, name=entity_name, type="entity", fields=fields)
  
  def add_text_node(self, text_id, text_content, chunks_ids=None):
    '''
    Adds an text node to the graph. The text_id parameter is used to identify the node. The text_content parameter is used to set the text content (usually title). The chunks_ids parameter represents the list of chunk ids that belong to the text segment.
    '''
    self.graph.add_node(text_id, name=text_content, type="text", fields="title", chunks_ids=chunks_ids)

  def add_entity_and_text(self, entity_name_list: list, text_id: int, text_content: str, fields_list: list =None, chunks_ids: list =None):
    '''
    Adds entities and text nodes to the graph. The entity_name_list parameter is a list of entity names. The text_id parameter is used to identify the text node. The text_content parameter is used to set the text content (usually title). The fields_list parameter is a list of fields for the entity nodes. The chunks_ids parameter represents the list of chunk ids that belong to the text segment.
    '''
    try:
      self.add_text_node(text_id, text_content, chunks_ids=chunks_ids)
      if fields_list is None:
        fields_list = [None] * len(entity_name_list)
      else:
        if len(fields_list) != len(entity_name_list):
          raise ValueError("The length of fields_list must be equal to the length of entity_name_list")
      for entity_name in entity_name_list:
        if entity_name not in self.entity_map:
          self.add_entity_node(self.entity_id_start + len(self.entity_map), entity_name, fields=fields_list[entity_name_list.index(entity_name)])
        self.graph.add_edge(self.entity_map[entity_name], text_id)
    except Exception as e:
      logger.error(f"Error when adding entity and text: {e}, entity_name_list: {entity_name_list}, text_id: {text_id}, text_content: {text_content}, fields_list: {fields_list}, chunks_ids: {chunks_ids}")
      return
    
  def search_entity_graph(self, strart_node_ids: list, start_node_scores: list, target_num, max_hops: int =99, start_node_scores_refine=True):
    '''
    This function searches on the entity graph and finally gets a list of chunks related to the entity as a filtering result for subsequent retrieval. The strart_node_ids parameter is a list of start entity nodes ids. The target_num parameter sets the num of the final search results (i.e. chunks list). The max_hops parameter is used to set the maximum number of hops, and is not used by default.
    '''
    results = []
    visited_nodes = set()
    candidate_nodes = []
    hops = max_hops

    if start_node_scores_refine:
      # Recalculated nodes scores according to the connected edges on the graph
      for i in range(len(strart_node_ids)):
        if not self.graph.has_node(strart_node_ids[i]):
          raise ValueError(f"Invalid node id: {strart_node_ids[i]}")
        if self.graph.nodes[strart_node_ids[i]]['type'] != 'text':
          start_node_scores[i] /= self.graph.degree(strart_node_ids[i])
      start_node_scores_bak = start_node_scores[:]
      start_node_ids_dct = {val: idx for idx, val in enumerate(strart_node_ids)}
      for i in range(len(strart_node_ids)):
        for j_id in self.graph.neighbors(strart_node_ids[i]):
          if start_node_ids_dct.get(j_id, -1) != -1:
            start_node_scores[start_node_ids_dct[j_id]] += start_node_scores_bak[i] / self.graph.degree(strart_node_ids[i])
    visited_nodes.update(strart_node_ids)
    candidate_nodes = list(zip(strart_node_ids, start_node_scores))
    candidate_nodes.sort(key=lambda x: x[1], reverse=True)
    # Adds the text chunks corresponding to the start entity to the result queue.
    # If the threshold is reached, the search stops.
    for node in candidate_nodes:
      if self.graph.nodes[node[0]]['type'] == 'text':
        results.extend(self.graph.nodes[node[0]]['chunks_ids'])
        if len(results) >= target_num:
          return results[:target_num]
      
    # When the result num is less than the target num, it continues to search.
    while len(results) < target_num and hops > 0:
      #Gets the neighbors of the candidate_nodes.
      neighbors_score = {}
      for node in candidate_nodes:
        for neighbor in self.graph.neighbors(node[0]):
          if neighbor not in visited_nodes:
            neighbors_score[neighbor] = neighbors_score.get(neighbor, 0) + node[1] / self.graph.degree(node[0])
      candidate_nodes = [(neighbor, neighbors_score[neighbor]) for neighbor in neighbors_score.keys()]
      candidate_nodes.sort(key=lambda x: x[1], reverse=True)
      visited_nodes.update(neighbor for neighbor, _ in candidate_nodes)
      hops -= 1
      # Adds the text chunks corresponding to the neighbors to the result queue.
      # If the threshold is reached, the search stops.
      for node in candidate_nodes:
        if self.graph.nodes[node[0]]['type'] == 'text':
          results.extend(self.graph.nodes[node[0]]['chunks_ids'])
          if len(results) >= target_num:
            return results[:target_num]
    
    return results[:target_num]
  
  def save_graph(self, graph_file_path, entity_map_file_path):
    '''
    Saves the graph to a file. The graph_file_path parameter is used to specify the graph path. The entity_map_file_path parameter is used to specify the entity map path.
    '''
    with open(graph_file_path, 'wb') as f:
      pickle.dump(self.graph, f)
    with open(entity_map_file_path, 'w') as f:
      json.dump(self.entity_map, f)

  def load_graph(self, graph_file_path, entity_map_file_path):
    '''
    Loads the graph from a file. The graph_file_path parameter is used to specify the graph path. The entity_map_file_path parameter is used to specify the entity map path.
    '''
    with open(graph_file_path, 'rb') as f:
      self.graph = pickle.load(f)
    with open(entity_map_file_path, 'r') as f:
      self.entity_map = json.load(f)

class VectorIndex:
  '''
  VectorIndex is a class that builds the index for embedding vectors.
  It uses the Faiss library to build the index.
  '''
  def __init__(self, dim):
    '''
    Initializes the VectorIndex class. The dim parameter is used to set the dimension of the vectors.
    '''
    self.dim = dim
    self.index = faiss.IndexFlatIP(self.dim)
    self.index_hnsw = faiss.IndexHNSWFlat(self.dim, 32)

  def add_vectors(self, vectors):
    '''
    Adds vectors to the index. The vectors parameter is a list of vectors.
    '''
    self.index.add(np.array(vectors, dtype=np.float32))

  def search_vectors(self, query, k, use_hnsw=False, ef=100):
    '''
    Searches vectors in the index. The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search.
    '''
    if k > self.index.ntotal:
      k = self.index.ntotal
    if use_hnsw:
      self.index_hnsw.hnsw.efSearch = ef
      distance, index = self.index_hnsw.search(np.array([query], dtype=np.float32), k)
    else:
      distance, index = self.index.search(np.array([query], dtype=np.float32), k)
    return distance[0], index[0]

  def search_after_filter(self, query, k, filter_ids: list):
    '''
    Searches vectors in the index after filtering. The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search. The filter_ids parameter is a id list of filter results.
    '''
    k = min(k, len(filter_ids))
    
    bitmap = np.zeros(self.index.ntotal, dtype=bool)
    bitmap[filter_ids] = True
    bitmap = np.packbits(bitmap, bitorder='little')
    id_selector = faiss.IDSelectorBitmap(len(bitmap), faiss.swig_ptr(bitmap))
    params = faiss.SearchParameters()
    params.sel = id_selector
    distance, index = self.index.search(np.array([query], dtype=np.float32), k, params=params)
    
    # n_vectors = self.index.reconstruct_n(0, self.index.ntotal)
    # filtered_vectors = n_vectors[filter_ids]
    # filtered_vectors = np.empty((len(filter_ids), self.dim), dtype=np.float32)
    # for i, idx in enumerate(filter_ids):
    #   self.index.reconstruct(idx, filtered_vectors[i])
    # distance, index = faiss.knn(np.array([query], dtype=np.float32), filtered_vectors, k)
    # index = np.array(filter_ids)[index]
    
    return distance[0], index[0]
  
  def search_before_filter(self, query, k, filter_ids: list, rate, use_hnsw=False, ef=100):
    '''
    Searches vectors in the index before filtering. The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search. The filter_ids parameter is a id list of filter results.
    '''
    k = min(k, len(filter_ids))
    # filter_ids_set = set(filter_ids)
    retrieval_k = int(k * 10)
    while(True):
      retrieval_k = min(retrieval_k, self.index.ntotal)
      if use_hnsw:
        self.index_hnsw.hnsw.efSearch = ef
        distance, index = self.index_hnsw.search(np.array([query], dtype=np.float32), retrieval_k)
      else:
        distance, index = self.index.search(np.array([query], dtype=np.float32), retrieval_k)
      distance = distance[0]
      index = index[0]
      condition = np.isin(index, filter_ids)
      # condition = [i in filter_ids_set for i in index]
      index = index[condition]
      distance = distance[condition]
      if len(index) >= k:
        break
      if retrieval_k >= self.index.ntotal:
        break
      retrieval_k = int(retrieval_k * 2)
    return distance[:k], index[:k]

  def search_while_filter(self, query, k, filter_ids: list, ef=100):
    '''
    Searches vectors in the index while filtering (only hnsw index is supported). The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search. The filter_ids parameter is a id list of filter results.
    '''
    k = min(k, len(filter_ids))
    bitmap = np.zeros(self.index.ntotal, dtype=bool)
    bitmap[filter_ids] = True
    bitmap = np.packbits(bitmap, bitorder='little')
    id_selector = faiss.IDSelectorBitmap(len(bitmap), faiss.swig_ptr(bitmap))
    params = faiss.SearchParametersHNSW()
    params.sel = id_selector
    self.index_hnsw.hnsw.efSearch = ef
    distance, index = self.index_hnsw.search(np.array([query], dtype=np.float32), k, params=params)
    return distance[0], index[0]

  def save_index(self, index_file_path):
    '''
    Saves the index to a file. The index_file_path parameter is used to specify the index path.
    '''
    faiss.write_index(self.index, index_file_path)

  def load_index(self, index_file_path):
    '''
    Loads the index from a file. The index_file_path parameter is used to specify the index path.
    '''
    self.index = faiss.read_index(index_file_path)

  def build_and_save_hnsw_index(self, index_file_path, index_hnsw_file_path):
    '''
    Builds the hnsw index.
    '''
    if self.index.ntotal == 0:
      self.load_index(index_file_path)
    self.index_hnsw = faiss.IndexHNSWFlat(self.dim, 32)
    self.index_hnsw.hnsw.efConstruction = 100
    self.index_hnsw.add(np.array(self.index.reconstruct_n(0, self.index.ntotal), dtype=np.float32))
    faiss.write_index(self.index_hnsw, index_hnsw_file_path)

  def load_hnsw_index(self, index_hnsw_file_path):
    '''
    Loads the hnsw index from a file.
    '''
    self.index_hnsw = faiss.read_index(index_hnsw_file_path)


class EntityVectorIndex:
  '''
  EntityVectorIndex is a class that builds the index for embedding vectors of entities. The index is divided into sub-indexes based on entity fields.
  It uses the VectorIndex class to build the index.
  '''
  def __init__(self, dim, entity_fields: list):
    '''
    Initializes the EntityVectorIndex class. The dim parameter is used to set the dimension of the vectors. The entity_fields parameter is a list of entity fields.
    '''
    self.entity_fields = entity_fields
    self.entity_field_index = {field: VectorIndex(dim) for field in entity_fields}
    self.id_map = {field: {} for field in entity_fields}

  def add_vectors(self, vectors, entity_fields, entity_ids):
    '''
    Adds vectors to the index. The vectors parameter is a list of vectors. The entity_fields parameter is a list of entity fields.
    '''
    try:
      if len(vectors) != len(entity_fields):
        raise ValueError("The number of vectors must be equal to the number of entity fields")
      for i in range(len(entity_fields)):
        field_i = entity_fields[i]
        if field_i in self.entity_field_index:
          self.entity_field_index[field_i].add_vectors([vectors[i]])
          self.id_map[field_i][self.entity_field_index[field_i].index.ntotal - 1] = entity_ids[i]
        else:
          # raise ValueError(f"Invalid entity field: {field_i}")
          logger.error(f"Invalid entity field: {field_i}")
          continue
    except Exception as e:
      logger.error(f"Error when adding vectors: {e}, vectors: {vectors}, entity_fields: {entity_fields}, entity_ids: {entity_ids}")
      
  def search_vectors(self, query, k, fields_thresholds: dict):
    '''
    Searches vectors in the index. The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search. The fields_thresholds parameter is a dictionary of entity fields and thresholds, it controls the maximum number of recalled entities in each fields.
    '''
    results = []
    for field, threshold in fields_thresholds.items():
      if field in self.entity_field_index:
        if threshold > self.entity_field_index[field].index.ntotal:
          threshold = self.entity_field_index[field].index.ntotal
        distances, indices = self.entity_field_index[field].search_vectors(query, threshold)
        results.extend([(self.id_map[field][str(index)], distance) for index, distance in zip(indices, distances)])
      else:
        raise ValueError(f"Invalid entity field: {field}")
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:k]
  
  def save_index(self, index_file_path):
    '''
    Saves the index to a file. The index_file_path parameter is used to specify the index path.
    '''
    for field, index in self.entity_field_index.items():
      index.save_index(index_file_path + f"_{field}")
    with open(index_file_path + "_id_map.json", 'w') as f:
      json.dump(self.id_map, f)

  def load_index(self, index_file_path):
    '''
    Loads the index from a file. The index_file_path parameter is used to specify the index path.
    '''
    for field in self.entity_fields:
      self.entity_field_index[field].load_index(index_file_path + f"_{field}")
    with open(index_file_path + "_id_map.json", 'r') as f:
      self.id_map = json.load(f)    
    

if __name__ == "__main__":
  import configparser
  import vectorization
  import entity_extraction
  config = configparser.ConfigParser()
  config.read('../config.ini')
  model_name = config.get('entity_extractor', 'model_name')
  api_key = config.get('entity_extractor', 'api_key')
  api_base = config.get('entity_extractor', 'api_base')
  api_version = config.get('entity_extractor', 'api_version')
  entity_types = config.get('entity_extractor', 'entity_types')
  entity_extraction_path = "../output/test/index/entity_extraction.json"
  entity_extractor = entity_extraction.EntityExtractor(model_name, api_key, api_base, api_version, entity_types, output_filename=entity_extraction_path)
  model_path = config.get('embed_model', 'embed_model_path')
  embedding = vectorization.Bgem3Embedding("../" + model_path)
  dim = int(config.get('embed_model', 'dim'))
  
  collections = [
    "Transfer learning between different language pairs has shown its effectiveness for Neural Machine Translation (NMT) in low-resource scenario. However, existing transfer methods involving a common target language are far from success in the extreme scenario of zero-shot translation, due to the language space mismatch problem between transferor (the parent model) and transferee (the child model) on the source side. To address this challenge, we propose an effective transfer learning approach based on cross-lingual pre-training. Our key idea is to make all source languages share the same feature space and thus enable a smooth transition for zero-shot translation. To this end, we introduce one monolingual pre-training method and two bilingual pre-training methods to obtain a universal encoder for different languages. Once the universal encoder is constructed, the parent model built on such encoder is trained with large-scale annotated data and then directly applied in zero-shot translation scenario. Experiments on two public datasets show that our approach significantly outperforms strong pivot-based baseline and various multilingual NMT approaches.",
    "Although Neural Machine Translation (NMT) has dominated recent research on translation tasks BIBREF0, BIBREF1, BIBREF2, NMT heavily relies on large-scale parallel data, resulting in poor performance on low-resource or zero-resource language pairs BIBREF3. Translation between these low-resource languages (e.g., Arabic$\\rightarrow $Spanish) is usually accomplished with pivoting through a rich-resource language (such as English), i.e., Arabic (source) sentence is translated to English (pivot) first which is later translated to Spanish (target) BIBREF4, BIBREF5. However, the pivot-based method requires doubled decoding time and suffers from the propagation of translation errors.",
    "One common alternative to avoid pivoting in NMT is transfer learning BIBREF6, BIBREF7, BIBREF8, BIBREF9 which leverages a high-resource pivot$\\rightarrow $target model (parent) to initialize a low-resource source$\\rightarrow $target model (child) that is further optimized with a small amount of available parallel data. Although this approach has achieved success in some low-resource language pairs, it still performs very poorly in extremely low-resource or zero-resource translation scenario. Specifically, BIBREF8 reports that without any child model training data, the performance of the parent model on the child test set is miserable."
  ]
  query = "What is the effect of pivoting in NMT?"
  
  # Extract entities from collections and add them to the graph
  entity_graph = EntityGraph()
  for i in range(len(collections)):
    entity_names, entity_fields, source_entities, target_entities, relationship_descriptions, relationship_strengths = entity_extractor.extract_entities(collections[i])
    # Build graph
    entity_graph.add_entity_and_text(entity_names, i, collections[i], entity_fields, [i])
  entity_graph_path = "../output/test/index/entity_graph/"
  if not os.path.exists(entity_graph_path):
    os.makedirs(entity_graph_path)
  entity_graph.save_graph(entity_graph_path + "entity_graph.pkl", entity_graph_path + "entity_map.json")
  # Vectorize entities
  nodes = list(entity_graph.graph.nodes())
  for node in nodes:
    print(node, entity_graph.graph.nodes[node]["name"], entity_graph.graph.nodes[node]["fields"], entity_graph.graph.neighbors(node))
  entity_vectors = embedding.get_embedding_dense([entity_graph.graph.nodes[node]["name"] for node in nodes])
  # Build entity index
  entity_index = EntityVectorIndex(dim, entity_types.split(",") + ["title"])
  entity_index.add_vectors(entity_vectors, [entity_graph.graph.nodes[node]["fields"] for node in nodes], nodes)
  entity_index_path = "../output/test/index/entity_index/"
  if not os.path.exists(entity_index_path):
    os.makedirs(entity_index_path)
  entity_index.save_index(entity_index_path + "entity_index")
  # Vectorize collections
  collection_vectors = embedding.get_embedding_dense(collections)
  # Build collection index
  collection_index = VectorIndex(dim)
  collection_index.add_vectors(collection_vectors)
  collection_index_path = "../output/test/index/collection_index/"
  if not os.path.exists(collection_index_path):
    os.makedirs(collection_index_path)
  collection_index.save_index(collection_index_path + "collection_index")
  
  # Vectorize query
  query_vector = embedding.get_embedding_dense([query])[0]
  # Search entities
  entity_result = entity_index.search_vectors(query_vector, 3, {"SUMMARY": 2, "APPROACHES": 2, "BASELINE": 2, "title": 2})
  # Entity graph search
  filter_result = entity_graph.search_entity_graph([entity_id for entity_id, _ in entity_result], [entity_score for _, entity_score in entity_result], 2)
  # Search collections
  collection_scores, collection_ids = collection_index.search_after_filter(query_vector, 1, filter_result)
  print("Entity results:")
  for entity_id, entity_score in entity_result:
    print(f"{entity_graph.graph.nodes[entity_id]['name']} ({entity_graph.graph.nodes[entity_id]['fields']}): {entity_score}")
  print(f"Filter results: {filter_result}")
  print("Collection results:")
  for collection_score, collection_id in zip(collection_scores[0], collection_ids[0]):
    print(f"{collections[collection_id]}: {collection_score}")

  
  
  