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
import time
from . import index

logger = logging.getLogger('my_logger')

class Retrieval:
  '''
  Retrieval is a class that retrieves the relevant collections for a given question. The method of multiple recall is adopted.
  '''
  def __init__(self, dim, entity_graph_path="", entity_index_path="", collection_index_path="", collection_index_hnsw_path="", entity_fields=[]):
    # Load entity graph and index
    if entity_graph_path != "":
      self.entity_graph = index.EntityGraph()
      self.entity_graph.load_graph(entity_graph_path + "entity_graph.pkl", entity_graph_path + "entity_map.json")
    if entity_index_path != "":
      self.entity_index = index.EntityVectorIndex(dim, entity_fields)
      self.entity_index.load_index(entity_index_path + "entity_index")
    if collection_index_path == "":
      raise ValueError("collection_index_path is not specified")
    if collection_index_path != "":
      self.collection_index = index.VectorIndex(dim)
      self.collection_index.load_index(collection_index_path)
      self.collection_num = self.collection_index.index.ntotal
    if collection_index_hnsw_path != "":
      self.collection_index.load_hnsw_index(collection_index_hnsw_path)
    
  def retrieve(self, query_vector, k, rates=[1], entity_ks=[10], entity_fields_thresholds=[{}], collection_ks=[10], max_hop=99, entity_start_node_scores_refine=True, 
               filter_method="search_after_filter", use_hnsw=False, ef=100):
    '''
    Retrieves the relevant collections for a given question using multiple recall. 
    The query_vector parameter is used to specify the query vector. 
    The k is the number of total recall results. 
    The rates parameter is used to set the filtering ratio for each recall path. 
    The entity_ks parameter is used to set the number of recall entities for each recall path. 
    The entity_fields_thresholds is used to set the entity fields thresholds for entity search in each recall path. 
    The collection_ks parameter is used to set the number of recall collections for each recall path. 
    k = sum(collection_ks).
    '''
    # Check the parameters
    if len(rates) != len(entity_ks) or len(rates) != len(entity_fields_thresholds) or len(rates) != len(collection_ks):
      raise ValueError("The number of rates, entity_ks, entity_fields_thresholds, and collection_ks must be the same")
    # Multi recall path
    collection_ids_all = []
    collection_scores_all = []
    filter_result_all = {}
    time_start = time.time()
    for rate, entity_k, entity_fields_threshold, collection_k in zip(rates, entity_ks, entity_fields_thresholds, collection_ks):
      if rate == 1: #no entity search, directly search collections
        # Search collections
        collection_scores, collection_ids = self.collection_index.search_vectors(query_vector, k, use_hnsw, ef)
        # Append the results
        append_num = 0
        for collection_score, collection_id in zip(collection_scores, collection_ids):
          if append_num >= collection_k:
            break
          if collection_id not in collection_ids_all:
            collection_ids_all.append(collection_id)
            collection_scores_all.append(collection_score)
            append_num += 1
        # if append_num < collection_k:
        #   raise ValueError(f"The number of collections retrieved when rate={rate} is less than the collection_k: {collection_k}")
        logger.debug(f"Rate={rate}: collection result {collection_ids_all[-collection_k:]}")
        filter_result_all[rate] = []
      else:
        # Search entities
        entity_result = self.entity_index.search_vectors(query_vector, entity_k, entity_fields_threshold)
        logger.debug(f"Rate={rate}: entity result: {entity_result}")
        # Entity graph search
        filter_result = self.entity_graph.search_entity_graph([entity_id for entity_id, _ in entity_result], [entity_score for _, entity_score in entity_result], int(rate * self.collection_num), max_hop, entity_start_node_scores_refine)
        logger.debug(f"Rate={rate}: filter result: {filter_result}")
        # Search collections
        if filter_method == "search_after_filter":
          collection_scores, collection_ids = self.collection_index.search_after_filter(query_vector, k, filter_result) # filter first, then search
        elif filter_method == "search_before_filter": 
          collection_scores, collection_ids = self.collection_index.search_before_filter(query_vector, k, filter_result, rate, use_hnsw, ef) # search first, then filter
        elif filter_method == "search_while_filter":
          collection_scores, collection_ids = self.collection_index.search_while_filter(query_vector, k, filter_result, ef) # search and filter at the same time
        else:
          raise ValueError(f"Invalid filter_method: {filter_method}")
        # Append the results
        append_num = 0
        for collection_score, collection_id in zip(collection_scores, collection_ids):
          if append_num >= collection_k:
            break
          if collection_id not in collection_ids_all:
            collection_ids_all.append(collection_id)
            collection_scores_all.append(collection_score)
            append_num += 1
        # if append_num < collection_k:
        #   raise ValueError(f"The number of collections retrieved when rate={rate} is less than the collection_k: {collection_k}")
        logger.debug(f"Rate={rate}: collection result {collection_ids_all[-collection_k:]}")
        filter_result_all[rate] = filter_result
    time_end = time.time()
    retrieval_time = time_end - time_start
    if len(collection_ids_all) > k:
      collection_ids_all = collection_ids_all[:k]
      collection_scores_all = collection_scores_all[:k]
    # if len(collection_ids_all) < k:
    #   raise ValueError(f"The number of collections retrieved is less than the k: {k}")
    return collection_ids_all, collection_scores_all, filter_result_all, retrieval_time
