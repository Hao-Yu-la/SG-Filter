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

