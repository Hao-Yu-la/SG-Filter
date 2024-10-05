import logging
from FlagEmbedding import BGEM3FlagModel

logger = logging.getLogger('my_logger')

class Bgem3Embedding:
  '''
  Bgem3Embedding is a class that loads the BGE-M3 embedding model from the model path.
  '''
  def __init__(self, model_path):
    self.model = BGEM3FlagModel(model_path, use_fp16=True)

  def get_embedding_dense(self, texts):
    return self.model.encode(
      texts, 
      batch_size=12,
      max_length=8192,
      return_dense=True,
      return_sparse=False,
      return_colbert_vecs=False
    )["dense_vecs"]
    
if __name__ == "__main__":
  import configparser
  config = configparser.ConfigParser()
  config.read('../config.ini')
  model_path = config.get('embed_model', 'embed_model_path')
  embedding = Bgem3Embedding("../" + model_path)
  texts = ["常见的十字花科植物有哪些？"]
  print(embedding.get_embedding_dense(texts))

