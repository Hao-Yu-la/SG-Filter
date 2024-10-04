import logging
import networkx as nx
import faiss
import pickle
import json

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
      logging.error(f"Error when adding entity and text: {e}, entity_name_list: {entity_name_list}, text_id: {text_id}, text_content: {text_content}, fields_list: {fields_list}, chunks_ids: {chunks_ids}")
      return
    
  def search_entity_graph(self, strart_node_ids: list, start_node_scores: list, target_num, max_hops: int = 99):
    '''
    This function searches on the entity graph and finally gets a list of chunks related to the entity as a filtering result for subsequent retrieval. The strart_node_ids parameter is a list of start entity nodes ids. The target_num parameter sets the num of the final search results (i.e. chunks list). The max_hops parameter is used to set the maximum number of hops, and is not used by default.
    '''
    results = []
    visited_nodes = set()
    candidate_nodes = []
    hops = max_hops

    #Recalculated nodes scores according to the connected edges on the graph
    for i in range(len(strart_node_ids)):
      if not self.graph.has_node(strart_node_ids[i]):
        raise ValueError(f"Invalid node id: {strart_node_ids[i]}")
      for j in range(i + 1, len(strart_node_ids)):
        if self.graph.has_edge(strart_node_ids[i], strart_node_ids[j]):
          start_node_scores[i] += start_node_scores[j] / self.graph.degree(strart_node_ids[j])
          start_node_scores[j] += start_node_scores[i] / self.graph.degree(strart_node_ids[i])
    visited_nodes.update(strart_node_ids)
    candidate_nodes = list(zip(strart_node_ids, start_node_scores))
    candidate_nodes.sort(key=lambda x: x[1], reverse=True)
    #Adds the text chunks corresponding to the start entity to the result queue.
    #If the threshold is reached, the search stops.
    for node in candidate_nodes:
      if self.graph.nodes[node[0]]['type'] == 'text':
        results.extend(self.graph.nodes[node[0]]['chunks_ids'])
        if len(results) >= target_num:
          return results
      
    #When the result num is less than the target num, it continues to search.
    while len(results) < target_num and hops != 0:
      #Gets the neighbors of the candidate_nodes.
      neighbors_score = {}
      for node in candidate_nodes:
        for neighbor in self.graph.neighbors(node[0]):
          if neighbor not in visited_nodes:
            neighbors_score[neighbor] = neighbors_score.get(neighbor, 0) + node[1] / self.graph.degree(node[0])
      candidate_nodes = [(neighbor, neighbors_score[neighbor] for neighbor in neighbors_score.keys())]
      candidate_nodes.sort(key=lambda x: x[1], reverse=True)
      visited_nodes.update(neighbor for neighbor, _ in candidate_nodes)
      hops -= 1
      #Adds the text chunks corresponding to the neighbors to the result queue.
      #If the threshold is reached, the search stops.
      for node in candidate_nodes:
        if self.graph.nodes[node[0]]['type'] == 'text':
          results.extend(self.graph.nodes[node[0]]['chunks_ids'])
          if len(results) >= target_num:
            return results
    
    return results

  
  def save_graph(self, graph_file_path, entity_map_file_path):
    '''
    Saves the graph to a file. The graph_file_path parameter is used to specify the graph path. The entity_map_file_path parameter is used to specify the entity map path.
    '''
    with open(graph_file_path, 'wb') as f:
      pickle.dump(self.graph, f)
    with open(entity_map_file_path, 'wb') as f:
      json.dump(self.entity_map, f)

  def load_graph(self, graph_file_path, entity_map_file_path):
    '''
    Loads the graph from a file. The graph_file_path parameter is used to specify the graph path. The entity_map_file_path parameter is used to specify the entity map path.
    '''
    with open(graph_file_path, 'rb') as f:
      self.graph = pickle.load(f)
    with open(entity_map_file_path, 'rb') as f:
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
    self.index = None
    self.dim = dim

  def add_vectors(self, vectors):
    '''
    Adds vectors to the index. The vectors parameter is a list of vectors.
    '''
    if self.index is None:
      self.index = faiss.IndexFlatIP(self.dim)
    self.index.add(vectors)

  def search_vectors(self, query, k):
    '''
    Searches vectors in the index. The query parameter is a query vector. The k parameter is used to set the number of nearest neighbors to search.
    '''
    if self.index is None:
      raise ValueError("Index is not initialized")
    return self.index.search(query, k)
  
  def save_index(self, index_file_path):
    '''
    Saves the index to a file. The index_file_path parameter is used to specify the index path.
    '''
    if self.index is None:
      raise ValueError("Index is not initialized")
    faiss.write_index(self.index, index_file_path)

  def load_index(self, index_file_path):
    '''
    Loads the index from a file. The index_file_path parameter is used to specify the index path.
    '''
    self.index = faiss.read_index(index_file_path)

class EntityVectorIndex:
  '''
  EntityVectorIndex is a class that builds the index for embedding vectors of entities. The index is divided into sub-indexes based on entity fields.
  It uses the VectorIndex class to build the index.
  '''
  def __init__(self, dim, entity_fields):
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
    if len(vectors) != len(entity_fields):
      raise ValueError("The number of vectors must be equal to the number of entity fields")
    for i in range(len(entity_fields)):
      field_i = entity_fields[i]
      if field_i in self.entity_field_index:
        self.entity_field_index[field_i].add_vectors(vectors[i])
        self.id_map[field_i][self.entity_field_index[field_i].index.ntotal - 1] = entity_ids[i]
      else:
        raise ValueError(f"Invalid entity field: {field_i}")
      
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
        results.extend([(self.id_map[field][index], distance) for index, distance in zip(indices[0], distances[0])])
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
    