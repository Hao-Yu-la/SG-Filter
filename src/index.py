import logging
import networkx as nx
import pickle

class EntityGraph:
  '''
  EntityGraph is a class that builds a graph of entities.
  It uses the networkx library to build the graph.
  '''
  def __init__(self):
    self.graph = nx.Graph()
    self.entity_map = {}

  def add_entity(self):
    return
