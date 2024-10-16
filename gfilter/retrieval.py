import logging
from . import index

logger = logging.getLogger('my_logger')

class Retrieval:
  '''
  Retrieval is a class that retrieves the relevant collections for a given question. The method of multiple recall is adopted.
  '''
  def __init__(self, entity_graph_path, entity_index_path, collection_index_path, dim, entity_fields):
    # Load entity graph and index
    self.entity_graph = index.EntityGraph()
    self.entity_graph.load_graph(entity_graph_path + "entity_graph.pkl", entity_graph_path + "entity_map.json")
    self.entity_index = index.EntityVectorIndex(dim, entity_fields)
    self.entity_index.load_index(entity_index_path + "entity_index")
    self.collection_index = index.VectorIndex(dim)
    self.collection_index.load_index(collection_index_path)
    self.collection_num = self.collection_index.index.ntotal
    
  def retrieve(self, query_vector, k, rates=[1], entity_ks=[10], entity_fields_thresholds=[{}], collection_ks=[10], max_hop=99, entity_start_node_scores_refine=True):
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
    for rate, entity_k, entity_fields_threshold, collection_k in zip(rates, entity_ks, entity_fields_thresholds, collection_ks):
      if rate == 1: #no entity search, directly search collections
        # Search collections
        collection_scores, collection_ids = self.collection_index.search_vectors(query_vector, k)
        # Append the results
        append_num = 0
        for collection_score, collection_id in zip(collection_scores[0], collection_ids[0]):
          if collection_id not in collection_ids_all:
            collection_ids_all.append(collection_id)
            collection_scores_all.append(collection_score)
            append_num += 1
            if append_num >= collection_k:
              break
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
        collection_scores, collection_ids = self.collection_index.search_after_filter(query_vector, k, filter_result)
        # Append the results
        append_num = 0
        for collection_score, collection_id in zip(collection_scores[0], collection_ids[0]):
          if collection_id not in collection_ids_all:
            collection_ids_all.append(collection_id)
            collection_scores_all.append(collection_score)
            append_num += 1
            if append_num >= collection_k:
              break
        # if append_num < collection_k:
        #   raise ValueError(f"The number of collections retrieved when rate={rate} is less than the collection_k: {collection_k}")
        logger.debug(f"Rate={rate}: collection result {collection_ids_all[-collection_k:]}")
        filter_result_all[rate] = filter_result
    
    # if len(collection_ids_all) < k:
    #   raise ValueError(f"The number of collections retrieved is less than the k: {k}")
    return collection_ids_all, collection_scores_all, filter_result_all
