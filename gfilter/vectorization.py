import logging
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import SentenceTransformer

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
  
class M3eEmbedding:
  '''
  M3eEmbedding is a class that loads the m3e-base embedding model from the model path.
  '''
  def __init__(self, model_path):
    self.model = SentenceTransformer(model_path)

  def get_embedding_dense(self, texts):
    return self.model.encode(texts)


if __name__ == "__main__":
  embedding_model = Bgem3Embedding("../embed_models/bge-m3")
  # embedding_model = M3eEmbedding("../embed_models/m3e")
  texts = ["常见的十字花科植物有哪些？"]
  embedding = embedding_model.get_embedding_dense(texts)
  print(embedding)
  print(type(embedding))
  print(len(embedding[0]))

